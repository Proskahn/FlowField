"""P007/P012 native constraints with synthetic evaluations only; no CFD runs."""

import contextlib
import copy
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from flowfield import P003Problem, P007Problem, P012Problem
from flowfield.benchmarking.planning import plan_benchmark
from flowfield.optimization import main, optimize
from flowfield.optimization.registry import create_sampler, resolve_optimizer
from flowfield.optimization.runner import _FailurePolicy, _experiment
from flowfield.optimization.state import ResumeError, validate_experiment
from flowfield.runtime import SimulationError


PROBLEMS = (P007Problem, P012Problem)
METHODS = ('alcmaes', 'furbo', 'qnei', 'scbo', 'sres')
AL_AVAILABLE = importlib.util.find_spec('cma') is not None
BO_AVAILABLE = all(importlib.util.find_spec(name) for name in ('numpy', 'scipy', 'torch', 'botorch', 'gpytorch'))


def small_problem(cls):
    return cls(config=cls.config_type(design_nx=2, design_ny=2))


def manifest(problem, method):
    return _experiment(problem, problem.initial_design(), method, budget=9, seed=2,
        population=4, sigma=.1, with_ioh=False, failure_penalty=None, max_seconds=None,
        bo_initial_points=5, bo_candidates=16, turbo_initial_points=5, turbo_candidates=16)


def observation(problem, x):
    baseline = x == problem.initial_design()
    violation = -.1 if baseline else .1
    raw = 0. if baseline else -sum(x)
    return dict(status='ok', objective=raw+100*max(violation, 0.),
                unpenalized_objective=raw, constraints={'fluid_volume': violation},
                feasible=violation <= 0., metadata={'valid_cfd': True, 'synthetic_test_only': True})


class TopologyConstraintPlanningTests(unittest.TestCase):
    def test_all_ten_native_plans_declare_raw_objective_without_cfd(self):
        with tempfile.TemporaryDirectory() as tmp:
            for cls in PROBLEMS:
                with patch.object(cls, 'preflight', side_effect=AssertionError('No preflight')), \
                        patch.object(cls, 'evaluate_raw', side_effect=AssertionError('No CFD')):
                    for method in METHODS:
                        with self.subTest(problem=cls.__name__, method=method):
                            problem = cls()
                            self.assertEqual(resolve_optimizer(problem, method), method)
                            stream = io.StringIO()
                            with contextlib.redirect_stdout(stream):
                                self.assertEqual(main(['--problem', problem.name, '--optimizer', method,
                                    '--budget', '9', '--output', tmp+'/plan', '--dry-run']), 0)
                            entry = json.loads(stream.getvalue())['problems'][0]
                            self.assertEqual(entry['optimization_mode'], 'constrained')
                            self.assertEqual(entry['constraint_names'], ['fluid_volume'])
                            self.assertEqual(entry['constrained_objective_field'], 'unpenalized_objective')
                            self.assertIsNone(entry['candidate_repair'])
                            experiment = manifest(problem, method)
                            self.assertEqual(experiment['constrained_objective_field'], 'unpenalized_objective')
                            self.assertEqual(experiment['candidate_repair_policy'], 'none')
                            self.assertFalse(experiment['constraint_handling_required'])
            self.assertEqual(list(Path(tmp).iterdir()), [])
        plan = plan_benchmark(problems=['P007', 'P012'], optimizers=METHODS, seeds=[42], budget=9)
        self.assertEqual(plan['run_count'], 10)
        for entry in plan['instances']:
            self.assertEqual(entry['constrained_objective_field'], 'unpenalized_objective')
            self.assertEqual(entry['constraint_names'], ['fluid_volume'])
            self.assertEqual(entry['native_constrained_optimizers'], list(METHODS))

    def test_legacy_and_p003_manifests_do_not_gain_the_opt_in_policy(self):
        for cls in PROBLEMS:
            problem = cls()
            self.assertEqual(resolve_optimizer(problem, 'auto'), 'cmaes')
            self.assertNotIn('constrained_objective_field', manifest(problem, 'cmaes'))
        self.assertNotIn('constrained_objective_field', manifest(P003Problem(), 'sres'))

    def test_resume_rejects_changed_or_removed_objective_selection(self):
        for cls in PROBLEMS:
            saved = manifest(cls(), 'sres')
            for replacement in ('objective', None):
                current = copy.deepcopy(saved)
                if replacement is None:
                    current.pop('constrained_objective_field')
                else:
                    current['constrained_objective_field'] = replacement
                with self.subTest(problem=cls.__name__, replacement=replacement):
                    with self.assertRaisesRegex(ResumeError, 'constrained_objective_field'):
                        validate_experiment(saved, current)


class TopologyConstraintObjectiveTests(unittest.TestCase):
    def test_mapping_preserves_legacy_objective_and_replays_idempotently(self):
        for cls in PROBLEMS:
            problem = small_problem(cls)
            x = [.7]*problem.dimension
            original = observation(problem, x)
            with self.subTest(problem=problem.name), patch.object(problem, 'evaluate_raw', return_value=original) as evaluate:
                self.assertEqual(problem(x), original['objective'])
                legacy = _FailurePolicy(problem, None)
                self.assertEqual(legacy(x), original['objective'])
                constrained = _FailurePolicy(problem, None, require_constraints=True)
                self.assertEqual(constrained(x), original['unpenalized_objective'])
                mapped = constrained.last_result
                self.assertIs(problem.last_result, original)
                self.assertNotIn('penalized_objective', original)
                self.assertEqual(mapped['penalized_objective'], original['objective'])
                self.assertEqual(mapped['constraints'], original['constraints'])
                self.assertFalse(mapped['feasible'])
                self.assertEqual(evaluate.call_count, 3)
                constrained.replay_result = mapped
                self.assertEqual(constrained(x), original['unpenalized_objective'])
                self.assertEqual(constrained.last_result, mapped)
                self.assertEqual(evaluate.call_count, 3)

    def test_missing_and_nonfinite_unpenalized_objectives_fail_closed(self):
        for cls in PROBLEMS:
            problem = small_problem(cls)
            x = problem.initial_design()
            for invalid in (None, float('nan'), float('inf'), True, '1.0'):
                result = observation(problem, x)
                if invalid is None:
                    result.pop('unpenalized_objective')
                else:
                    result['unpenalized_objective'] = invalid
                with self.subTest(problem=problem.name, invalid=invalid), patch.object(problem, 'evaluate_raw', return_value=result):
                    with self.assertRaisesRegex(ValueError, 'finite scalar unpenalized_objective'):
                        _FailurePolicy(problem, None, require_constraints=True)(x)

    def test_failures_keep_their_penalty_without_a_raw_objective(self):
        for cls in PROBLEMS:
            problem = small_problem(cls)
            x = problem.initial_design()
            constrained = _FailurePolicy(problem, 1e6, require_constraints=True)
            with patch.object(problem, 'evaluate_raw', side_effect=SimulationError('synthetic failure')):
                self.assertEqual(constrained(x), 1e6)
                self.assertEqual(constrained.last_result['status'], 'penalized')
            for status, valid in (('failed', False), ('penalized', False), ('ok', False)):
                failure = dict(status=status, objective=1e6, constraints={}, metadata={'valid_cfd': valid})
                with patch.object(problem, 'evaluate_raw', return_value=failure):
                    self.assertEqual(constrained(x), 1e6)
                    self.assertEqual(constrained.last_result, failure)

    def test_p003_keeps_its_existing_scalar_contract(self):
        problem = P003Problem()
        result = dict(status='ok', objective=3., unpenalized_objective=-9.,
                      constraints={'channel_volume': -.1}, metadata={'valid_cfd': True})
        with patch.object(problem, 'evaluate_raw', return_value=result):
            wrapped = _FailurePolicy(problem, None, require_constraints=True)
            self.assertEqual(wrapped(problem.initial_design()), 3.)
            self.assertIs(wrapped.last_result, result)


class TopologyConstraintExecutionTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def run_synthetic(self, problem, name, method, **options):
        calls = []
        def evaluate(x):
            calls.append(list(x))
            return observation(problem, x)
        with patch.object(problem, 'evaluate_raw', side_effect=evaluate), patch.object(problem, 'preflight'), \
                patch.object(problem, 'decode', side_effect=problem.validate_design), \
                patch.object(problem, 'repair_candidates', side_effect=AssertionError('Native constraints must not repair')):
            summary = optimize(problem, optimizer=method, output=self.root/name,
                **(dict(budget=5, seed=2, population=4, sigma=.1, with_ioh=False,
                        cbo_initial_points=10, cbo_candidates=16, cbo_batch_size=2, cbo_mc_samples=16) | options))
        rows = [json.loads(line) for line in (self.root/name/'evaluations.jsonl').read_text().splitlines()]
        return summary, rows, calls

    def test_native_samplers_receive_unpenalized_infeasible_feedback(self):
        methods = ['sres']
        if AL_AVAILABLE:
            methods.append('alcmaes')
        if BO_AVAILABLE:
            methods.extend(('furbo', 'qnei', 'scbo'))
        for cls in PROBLEMS:
            for method in methods:
                received = []
                def recording_sampler(*args, **kwargs):
                    sampler = create_sampler(*args, **kwargs)
                    initialize, tell = sampler.initialize, sampler.tell
                    def initialize_record(x, result):
                        received.append(copy.deepcopy(result))
                        return initialize(x, result)
                    def tell_record(designs, results):
                        received.extend(copy.deepcopy(results))
                        return tell(designs, results)
                    sampler.initialize, sampler.tell = initialize_record, tell_record
                    return sampler
                problem = small_problem(cls)
                with self.subTest(problem=problem.name, method=method), \
                        patch('flowfield.optimization.runner.create_sampler', side_effect=recording_sampler):
                    summary, rows, calls = self.run_synthetic(problem, problem.name+'-'+method, method)
                    self.assertEqual(len(calls), 5)
                    self.assertTrue(any(r['constraints']['fluid_volume'] > 0 for r in received))
                    for result in received:
                        self.assertEqual(result['objective'], result['unpenalized_objective'])
                        expected = result['objective']+100*max(result['constraints']['fluid_volume'], 0.)
                        self.assertAlmostEqual(result['penalized_objective'], expected)
                    self.assertEqual(summary['best_objective'], 0.)
                    self.assertEqual(summary['best_design'], problem.initial_design())
                    self.assertEqual(summary['infeasible_evaluations'], 4)
                    self.assertTrue(all(row['objective'] < 0 and not row['feasible'] for row in rows[1:]))

    def test_resume_extends_identical_sres_trajectory_without_repeating_cfd(self):
        for cls in PROBLEMS:
            with self.subTest(problem=cls.__name__):
                name = cls.__name__
                expected, expected_rows, expected_calls = self.run_synthetic(small_problem(cls), name+'-reference', 'sres', budget=9)
                _, first_rows, before = self.run_synthetic(small_problem(cls), name+'-resume', 'sres', budget=2)
                prefix = (self.root/(name+'-resume')/'evaluations.jsonl').read_bytes()
                summary, rows, after = self.run_synthetic(small_problem(cls), name+'-resume', 'sres', budget=2,
                                                         resume=True, extend_budget=9)
                self.assertEqual(before+after, expected_calls)
                self.assertEqual(summary['new_attempts'], 7)
                self.assertEqual(summary['best_objective'], expected['best_objective'])
                self.assertEqual(rows[:2], first_rows)
                self.assertTrue((self.root/(name+'-resume')/'evaluations.jsonl').read_bytes().startswith(prefix))
                for actual, reference in zip(rows, expected_rows):
                    self.assertEqual(actual['x'], reference['x'])
                    self.assertEqual(actual['result'], reference['result'])


if __name__ == '__main__':
    unittest.main()
