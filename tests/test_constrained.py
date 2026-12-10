"""Real constrained GP acquisitions, feasibility semantics and journal replay.

All objective evaluations in this file are synthetic; no CFD is launched.
"""
import contextlib
import copy
import importlib.util
import io
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from flowfield.optimization import Sampler, main, optimize, register_optimizer
from flowfield.optimization.scbo import SCBOSampler, SCBOState, scbo_settings
from flowfield.optimization.qnei import QNoisyConstrainedEISampler, qnei_settings
from flowfield.optimization.constrained import constrained_settings
from flowfield.optimization.registry import list_optimizers, optimizer_definition, resolve_optimizer, resolve_regime
from flowfield.optimization.state import ResumeError, validate_experiment
from flowfield.problem import FlowFieldProblem
from flowfield.runtime import SimulationError


METHODS = (('scbo', SCBOSampler), ('qnei', QNoisyConstrainedEISampler))
AVAILABLE = all(importlib.util.find_spec(name) for name in ('numpy', 'scipy', 'torch', 'botorch', 'gpytorch'))
SMALL = dict(cbo_initial_points=3, cbo_candidates=16, cbo_batch_size=2, cbo_mc_samples=16)


class ConstrainedQuadratic(FlowFieldProblem):
    requires_constraint_handling = True
    constraint_names = ('limit', 'floor')
    constrained_objective = 'unpenalized synthetic squared distance'

    def __init__(self, *, failures=(), all_infeasible=False, named_scale=1.):
        super().__init__('ConstrainedBOTest', 2, [-2., 1.], [4., 5.])
        self.calls = []
        self.failures, self.all_infeasible, self.named_scale = failures, all_infeasible, named_scale

    def initial_design(self):
        return [2.8, 3.]

    def decode(self, x):
        return self.validate_design(x)

    def evaluate_raw(self, x):
        self.calls.append(list(x))
        if len(self.calls) in self.failures:
            raise SimulationError('Synthetic failed CFD attempt')
        a, b = (x[0]+2)/6, (x[1]-1)/4
        objective = (a-.2)**2+(b-.3)**2
        return dict(status='ok', objective=objective,
                    objectives={'irrelevant_raw_metric': self.named_scale*objective},
                    constraints={'limit': a+.1 if self.all_infeasible else a-.6, 'floor': .1-b},
                    metadata={'valid_cfd': True, 'synthetic_test_only': True})


class ConstrainedPlanningTests(unittest.TestCase):
    def test_canonical_packages_match_registry_and_legacy_import_aliases(self):
        import flowfield.optimization as public
        import flowfield.optimization.constrained as legacy
        from flowfield.optimization.scbo.sampler import SCBOSampler as ScboImplementation
        from flowfield.optimization.scbo.state import SCBOState as ScboStateImplementation
        from flowfield.optimization.scbo.settings import scbo_settings as scbo_implementation_settings
        from flowfield.optimization.qnei.sampler import QNoisyConstrainedEISampler as QneiImplementation
        from flowfield.optimization.qnei.settings import qnei_settings as qnei_implementation_settings
        star_imports = {}
        exec('from flowfield.optimization.constrained import *', star_imports)
        for cls, implementation, method, revision in (
                (SCBOSampler, ScboImplementation, 'scbo', '1-botorch-constrained-ts'),
                (QNoisyConstrainedEISampler, QneiImplementation, 'qnei', '1-botorch-constrained-qlognei')):
            with self.subTest(method=method):
                self.assertIs(cls, implementation)
                self.assertEqual(cls.__module__, f'flowfield.optimization.{method}.sampler')
                self.assertIs(getattr(public, cls.__name__), cls)
                self.assertIs(getattr(legacy, cls.__name__), cls)
                self.assertIs(star_imports[cls.__name__], cls)
                definition = optimizer_definition(method)
                self.assertIs(definition.factory, cls)
                self.assertTrue(definition.constrained)
                self.assertEqual(definition.revision, revision)
        self.assertIs(SCBOState, ScboStateImplementation)
        self.assertIs(SCBOState, legacy.SCBOState)
        self.assertIs(star_imports['SCBOState'], SCBOState)
        self.assertEqual(SCBOState.__module__, 'flowfield.optimization.scbo.state')
        self.assertIs(scbo_settings, scbo_implementation_settings)
        self.assertIs(qnei_settings, qnei_implementation_settings)

    def test_canonical_settings_preserve_dispatch_defaults_and_custom_controls(self):
        for method, settings in (('scbo', scbo_settings), ('qnei', qnei_settings)):
            with self.subTest(method=method):
                self.assertEqual(settings(), constrained_settings(method))
                self.assertEqual(settings(3, 32, 2, 16), constrained_settings(method, 3, 32, 2, 16))
                self.assertEqual(settings(initial_points=3, candidates=32, batch_size=2, mc_samples=16),
                                 constrained_settings(method, 3, 32, 2, 16))
                self.assertIsNone(settings()['candidate_repair'])
        self.assertEqual(scbo_settings()['acquisition'], 'ConstrainedMaxPosteriorSampling')
        self.assertEqual(qnei_settings()['acquisition'], 'qLogNoisyExpectedImprovement')

    def test_settings_validate_and_discovery_does_not_import_optional_packages(self):
        for method, _ in METHODS:
            self.assertIn(method, list_optimizers())
            self.assertEqual(constrained_settings(method)['batch_size'], 4)
            for change in (dict(initial_points=1), dict(candidates=1), dict(batch_size=0),
                           dict(batch_size=True), dict(mc_samples=17), dict(mc_samples=True)):
                with self.subTest(method=method, change=change), self.assertRaises(ValueError):
                    constrained_settings(method, **change)
        with self.assertRaises(ValueError):
            constrained_settings('bo')
        code = '''
import sys
sys.path.insert(0, sys.argv[1])
from flowfield.optimization import list_optimizers
from flowfield.optimization.scbo import SCBOSampler, SCBOState, scbo_settings
from flowfield.optimization.qnei import QNoisyConstrainedEISampler, qnei_settings
from flowfield.optimization.constrained import SCBOSampler as LegacySCBO
from flowfield.optimization.constrained import SCBOState as LegacyState
from flowfield.optimization.constrained import QNoisyConstrainedEISampler as LegacyQNEI
from flowfield.optimization.constrained import constrained_settings
legacy_exports = {}
exec('from flowfield.optimization.constrained import *', legacy_exports)
assert {'scbo','qnei'} <= set(list_optimizers())
assert SCBOSampler is LegacySCBO
assert SCBOState is LegacyState
assert QNoisyConstrainedEISampler is LegacyQNEI
assert legacy_exports['SCBOSampler'] is SCBOSampler
assert legacy_exports['SCBOState'] is SCBOState
assert legacy_exports['QNoisyConstrainedEISampler'] is QNoisyConstrainedEISampler
assert scbo_settings(3, 16, 2, 16) == constrained_settings('scbo', 3, 16, 2, 16)
assert qnei_settings(3, 16, 2, 16) == constrained_settings('qnei', 3, 16, 2, 16)
assert not {'numpy','scipy','torch','botorch','gpytorch','linear_operator','cma'} & set(sys.modules)
'''
        source = str(Path(__file__).resolve().parents[1]/'src')
        child = subprocess.run([sys.executable, '-S', '-c', code, source], capture_output=True, text=True)
        self.assertEqual(child.returncode, 0, child.stderr)

    def test_p003_requires_constraint_capability_and_rejects_before_files_or_cfd(self):
        from flowfield import P003Problem
        problem = P003Problem()
        self.assertEqual(resolve_optimizer(problem), 'scbo')
        for method in ('random', 'cmaes', 'pso', 'de', 'bo', 'turbo', 'cobyla', 'lqcmaes'):
            with self.subTest(method=method), self.assertRaises(ValueError):
                resolve_optimizer(problem, method)
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)/'rejected'
            with patch.object(problem, 'preflight', side_effect=AssertionError('No preflight')), \
                 self.assertRaises(ValueError):
                optimize(problem, optimizer='pso', budget=1, output=output, with_ioh=False)
            self.assertFalse(output.exists())
        for method, _ in METHODS:
            self.assertEqual(resolve_optimizer(problem, method), method)
            with self.assertRaises(ValueError):
                resolve_regime(method, 'multi')
            discrete = ConstrainedQuadratic()
            discrete.variable_type = 'integer'
            with self.assertRaises(ValueError):
                resolve_optimizer(discrete, method)

    def test_both_clis_plan_constraints_and_batch_controls_without_cfd(self):
        from flowfield import P003Problem
        from flowfield.benchmarking.runner import main as benchmark_main
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(P003Problem, 'preflight', side_effect=AssertionError('No CFD')), \
                patch.object(P003Problem, 'evaluate_raw', side_effect=AssertionError('No evaluation')):
            for method, _ in METHODS:
                stream = io.StringIO()
                with contextlib.redirect_stdout(stream):
                    self.assertEqual(main(['--problem', 'P003', '--dimension', '500', '--optimizer', method,
                        '--cbo-initial-points', '3', '--cbo-candidates', '16', '--cbo-batch-size', '2',
                        '--cbo-mc-samples', '16', '--output', tmp+'/plan', '--dry-run']), 0)
                entry = json.loads(stream.getvalue())['problems'][0]
                self.assertEqual(entry['dimension'], 500)
                self.assertEqual(entry['optimizer_settings']['batch_size'], 2)
                self.assertEqual(entry['optimizer_settings']['mc_samples'], 16)
            stream = io.StringIO()
            with contextlib.redirect_stdout(stream):
                self.assertEqual(benchmark_main(['--problem', 'P003', '--dimension', '6000',
                    '--optimizers', 'scbo', 'qnei', '--seeds', '42', '43', '--budget', '5',
                    '--cbo-initial-points', '3', '--cbo-candidates', '16', '--cbo-batch-size', '2',
                    '--cbo-mc-samples', '16', '--output', tmp+'/matrix', '--dry-run']), 0)
            plan = json.loads(stream.getvalue())
            self.assertEqual((plan['run_count'], plan['maximum_attempts']), (4, 20))
            self.assertEqual(plan['instances'][0]['dimension'], 6000)
            for method, _ in METHODS:
                self.assertEqual(plan['optimizer_options'][method]['cbo_batch_size'], 2)
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_registered_constrained_plugin_plans_and_resumes_without_builtin_method_hooks(self):
        from flowfield.benchmarking.planning import plan_benchmark
        class MinimalConstrainedProblem(FlowFieldProblem):
            requires_constraint_handling = True
            constraint_names = ('limit',)
            def __init__(self):
                super().__init__('ConstraintPluginTest', 1, [0.], [1.])
                self.calls = []
            def initial_design(self):
                return [.8]
            def decode(self, x):
                return self.validate_design(x)
            def evaluate_raw(self, x):
                self.calls.append(list(x))
                return dict(status='ok', objective=-x[0], constraints={'limit': x[0]-.5})
        class ConstraintPlugin(Sampler):
            def __init__(self, problem, **options):
                self.generation = 1
            def initialize(self, x, result):
                self.best = (list(x), result)
            def ask(self):
                x = self.best[0][0]
                return [[x*.5], [min(1., x+.1)]]
            def tell(self, designs, results):
                self.best = min([self.best, *zip(designs, results)], key=lambda entry: (
                    max(0., entry[1]['constraints']['limit']), entry[1]['objective']))
                self.generation += 1
        with tempfile.TemporaryDirectory() as tmp, patch.dict('flowfield.optimization.registry._OPTIMIZERS'):
            register_optimizer('constraint-plugin-test', ConstraintPlugin, constrained=True, revision='test1')
            problem = MinimalConstrainedProblem()
            with patch('flowfield.benchmarking.planning.create_problem', return_value=problem):
                plan = plan_benchmark(problems=['P000'], optimizers=['constraint-plugin-test'],
                                      seeds=[0], budget=5, with_ioh=False)
            self.assertEqual(plan['instances'][0]['constraint_names'], ['limit'])
            self.assertIsNone(plan['instances'][0]['constrained_objective'])
            output = Path(tmp)/'run'
            optimize(problem, optimizer='constraint-plugin-test', output=output, budget=3, with_ioh=False)
            after = MinimalConstrainedProblem()
            summary = optimize(after, optimizer='constraint-plugin-test', output=output, resume=True,
                               extend_budget=5, with_ioh=False)
            self.assertEqual((len(problem.calls), len(after.calls), summary['attempts']), (3, 2, 5))
            self.assertEqual(summary['best_objective'], -.5)
            self.assertEqual(summary['best_design'], [.5])
            self.assertEqual(summary['best_policy'], 'valid feasible evaluations only')


class SCBOStateTests(unittest.TestCase):
    def test_feasibility_precedes_objective_and_adaptation_counts_whole_batches(self):
        state = SCBOState(dimension=2, batch_size=2)
        state.observe([-100., 100.], [[2., -1.], [.5, -1.]], adapt=False)
        self.assertEqual(state.best_value, 100.)  # Lower violation wins before feasibility.
        self.assertEqual(tuple(state.best_constraints), (.5, -1.))
        state.observe([-1000.], [[.6, -1.]])
        self.assertEqual((state.best_value, state.failures), (100., 1))
        state.observe([500.], [[0., -.2]])
        self.assertEqual((state.best_value, state.successes, state.failures), (500., 1, 0))
        state.observe([-1e9], [[.1, -.2]])
        self.assertEqual(state.best_value, 500.)  # An infeasible objective cannot displace it.
        self.assertEqual(state.success_tolerance, 10)
        for value in range(400, 300, -10):
            state.observe([value], [[-.1, -.2]])
        self.assertEqual((state.length, state.successes), (1.6, 0))
        self.assertEqual(state.failure_tolerance, 2)
        for _ in range(state.failure_tolerance):
            state.observe([], [])  # Failed CFD does not fabricate a finite objective.
        self.assertEqual((state.length, state.best_value), (.8, 310.))
        state.length = state.length_min
        for _ in range(state.failure_tolerance):
            state.observe([], [])
        self.assertTrue(state.restart_required)


@unittest.skipUnless(AVAILABLE, 'optional constrained BoTorch dependencies unavailable')
class ConstrainedSamplerTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def sampler(self, cls, problem=None, **options):
        problem = problem or ConstrainedQuadratic()
        return cls(problem, seed=0, initial=problem.initial_design(), **(SMALL | options))

    def run_problem(self, problem, name, method, **options):
        return optimize(problem, optimizer=method, output=self.root/name,
                        **(dict(budget=6, seed=0, with_ioh=False) | SMALL | options))

    def rows(self, name):
        return [json.loads(line) for line in (self.root/name/'evaluations.jsonl').read_text().splitlines()]

    def test_real_model_batches_are_deterministic_and_preserve_global_rng_and_threads(self):
        import numpy as np
        import torch
        from botorch.acquisition.logei import qLogNoisyExpectedImprovement
        from botorch.generation.sampling import ConstrainedMaxPosteriorSampling
        from botorch.models import SingleTaskGP
        for method, cls in METHODS:
            with self.subTest(method=method):
                problems = [ConstrainedQuadratic(named_scale=value) for value in (1., -1000.)]
                samplers = [self.sampler(cls, problem) for problem in problems]
                numpy_state = np.random.get_state()
                torch_state = torch.random.get_rng_state().clone()
                threads = torch.get_num_threads()
                for sampler, problem in zip(samplers, problems):
                    sampler.initialize(problem.initial_design(), problem.evaluate_raw(problem.initial_design()))
                    for _ in range(3):
                        batch = sampler.ask()
                        self.assertEqual(len(batch), 2)
                        self.assertEqual(len(set(map(tuple, batch))), len(batch))
                        for row in batch:
                            problem.validate_design(row)
                        sampler.tell(batch, [problem.evaluate_raw(row) for row in batch])
                    self.assertIsInstance(sampler.objective_model, SingleTaskGP)
                    acquisition_type = (ConstrainedMaxPosteriorSampling if method == 'scbo'
                                        else qLogNoisyExpectedImprovement)
                    self.assertIsInstance(sampler.acquisition, acquisition_type)
                    targets = sampler.objective_model.train_targets.unsqueeze(-1)
                    restored, _ = sampler.objective_model.outcome_transform.untransform(targets)
                    np.testing.assert_allclose(restored.squeeze(-1).detach().numpy(),
                                               -np.asarray(sampler.y[:len(targets)]), atol=1e-12)
                    if method == 'qnei':
                        for index, constraint in enumerate(sampler.acquisition._constraints, 1):
                            samples = torch.zeros((2, 3), dtype=torch.double)
                            samples[:, index] = torch.tensor([-.2, .2])
                            values = constraint(samples)
                            self.assertLess(float(values[0]), 0.)
                            self.assertGreater(float(values[1]), 0.)
                    self.assertEqual(len(set(map(tuple, problem.calls))), len(problem.calls))
                self.assertEqual(problems[0].calls, problems[1].calls)
                after = np.random.get_state()
                self.assertEqual(numpy_state[0], after[0])
                np.testing.assert_array_equal(numpy_state[1], after[1])
                self.assertEqual(numpy_state[2:], after[2:])
                self.assertTrue(torch.equal(torch_state, torch.random.get_rng_state()))
                self.assertEqual(torch.get_num_threads(), threads)

    def test_malformed_feedback_is_atomic_and_never_uses_scalar_penalty_as_a_constraint(self):
        for method, cls in METHODS:
            with self.subTest(method=method):
                sampler = self.sampler(cls)
                problem = sampler.problem
                with self.assertRaises(RuntimeError):
                    sampler.ask()
                for raw in (dict(objective=1.), dict(objective=math.nan, constraints={'limit': .1, 'floor': -.1}),
                            dict(objective=1., constraints={'limit': .1}),
                            dict(objective=1., constraints={'limit': True, 'floor': -.1})):
                    with self.assertRaises(ValueError):
                        sampler.initialize(problem.initial_design(), raw)
                self.assertEqual(len(sampler.seen), 0)
                sampler.initialize(problem.initial_design(), problem.evaluate_raw(problem.initial_design()))
                batch = sampler.ask()
                with self.assertRaises(RuntimeError):
                    sampler.ask()
                with self.assertRaises(ValueError):
                    sampler.tell(batch, [])
                valid = problem.evaluate_raw(batch[0])
                malformed = dict(objective=1., constraints={'different': -.1, 'floor': -.1})
                with self.assertRaises(ValueError):
                    sampler.tell(batch, [valid, malformed])
                self.assertEqual(len(sampler.seen), 1)
                self.assertEqual(len(sampler.x), 1)
                sampler.tell(batch, [valid, problem.evaluate_raw(batch[1])])
                self.assertEqual(len(sampler.x), 3)

    def test_failed_objectives_are_excluded_but_known_constraint_measurements_are_retained(self):
        for method, cls in METHODS:
            with self.subTest(method=method):
                sampler = self.sampler(cls)
                sampler.initialize(sampler.initial, dict(status='penalized', objective=1e20,
                    constraints={'limit': .25}, metadata={'valid_cfd': False}))
                self.assertEqual(len(sampler.seen), 1)
                self.assertEqual(len(sampler.x), 0)
                self.assertEqual(len(sampler.constraint_x['limit']), 1)
                self.assertEqual(len(sampler.constraint_x['floor']), 0)
                batch = sampler.ask()
                sampler.tell(batch, [sampler.problem.evaluate_raw(row) for row in batch])
                self.assertEqual(len(sampler.x), 2)
                self.assertEqual(len(sampler.constraint_x['limit']), 3)
                self.assertEqual(len(sampler.constraint_x['floor']), 2)
                self.assertEqual(len(sampler.ask()), 2)  # Actual models accept different training row counts.

    def test_candidates_are_not_repaired_and_infeasible_observations_enter_models(self):
        for method, cls in METHODS:
            with self.subTest(method=method):
                problem = ConstrainedQuadratic(all_infeasible=True)
                problem.repair_before_evaluation = True
                problem.candidate_repair = {'constraint': 'limit'}
                problem.repair_candidates = lambda *a, **k: self.fail('Constrained BO must not project candidates')
                sampler = self.sampler(cls, problem)
                sampler.initialize(problem.initial_design(), problem.evaluate_raw(problem.initial_design()))
                for _ in range(2):
                    batch = sampler.ask()
                    sampler.tell(batch, [problem.evaluate_raw(row) for row in batch])
                self.assertEqual(len(sampler.x), 5)
                self.assertEqual(len(sampler.constraint_x['limit']), 5)
                self.assertTrue(all(result > 0 for result in sampler.constraint_y['limit']))
                self.assertIsNotNone(sampler.objective_model)

    def test_scbo_restart_reinitializes_local_data_without_repeating_attempted_designs(self):
        sampler = self.sampler(SCBOSampler)
        problem = sampler.problem
        sampler.initialize(problem.initial_design(), problem.evaluate_raw(problem.initial_design()))
        with patch.object(sampler, '_fit', side_effect=AssertionError('Initialization must not fit GP')):
            initial = sampler.ask()
            sampler.tell(initial, [problem.evaluate_raw(row) for row in initial])
            original_seen = copy.deepcopy(sampler.seen)
            sampler.state.restart_required = True
            restarted = sampler.ask()
            self.assertEqual(sampler.restarts, 1)
            self.assertEqual(sampler.seen, original_seen)
            self.assertEqual(sampler.x, [])
            self.assertTrue(all(row not in problem.calls for row in restarted))
            sampler.tell(restarted, [problem.evaluate_raw(row) for row in restarted])
            self.assertEqual((len(sampler.x), len(sampler.seen)), (2, 5))
            self.assertEqual(sampler.diagnostics['cbo_valid_observations'], 5)
            self.assertEqual(len(sampler.ask()), 1)  # Restart still fills its declared initial design size.

    def test_strict_budget_includes_baseline_and_partial_batches(self):
        for method, cls in METHODS:
            for budget in (1, 2, 3, 4, 6):
                with self.subTest(method=method, budget=budget):
                    problem = ConstrainedQuadratic()
                    name = f'{method}-{budget}'
                    summary = self.run_problem(problem, name, method, budget=budget)
                    rows = self.rows(name)
                    self.assertEqual((len(problem.calls), len(rows), summary['attempts']), (budget,)*3)
                    self.assertEqual(summary['complete_generations'], (budget-1)//2)
                    self.assertEqual(summary['partial_generation_evaluations'], (budget-1)%2)
                    self.assertEqual(rows[0]['phase'], 'baseline')
                    self.assertEqual(summary['stop_reason'], 'evaluation_budget')
                    feasible = [row['objective'] for row in rows if row['valid'] and row['feasible']]
                    self.assertEqual(summary['best_objective'], min(feasible) if feasible else None)

    def test_resume_and_budget_extension_match_uninterrupted_partial_batches(self):
        for method, _ in METHODS:
            reference = ConstrainedQuadratic()
            expected = self.run_problem(reference, method+'-reference', method)
            for stop in (2, 4):
                with self.subTest(method=method, stop=stop):
                    name = f'{method}-resume-{stop}'
                    before, after = ConstrainedQuadratic(), ConstrainedQuadratic()
                    def progress(problem, index, budget, status):
                        if index == stop and status == 'ok':
                            raise KeyboardInterrupt()
                    with self.assertRaises(KeyboardInterrupt):
                        self.run_problem(before, name, method, progress=progress)
                    prefix = (self.root/name/'evaluations.jsonl').read_bytes()
                    resumed = self.run_problem(after, name, method, resume=True)
                    self.assertEqual(before.calls+after.calls, reference.calls)
                    self.assertEqual(resumed['new_attempts'], 6-stop)
                    self.assertEqual(resumed['best_objective'], expected['best_objective'])
                    self.assertTrue((self.root/name/'evaluations.jsonl').read_bytes().startswith(prefix))
            before, after = ConstrainedQuadratic(), ConstrainedQuadratic()
            self.run_problem(before, method+'-extend', method, budget=4)
            self.run_problem(after, method+'-extend', method, resume=True, extend_budget=6)
            self.assertEqual(before.calls+after.calls, reference.calls)

    def test_failures_count_without_creating_feasible_winners(self):
        for method, _ in METHODS:
            problem = ConstrainedQuadratic(failures=(1, 2), all_infeasible=True)
            summary = self.run_problem(problem, method, method, failure_penalty=1e-20)
            self.assertEqual(len(problem.calls), 6)
            self.assertEqual(summary['failed_evaluations'], 2)
            self.assertEqual(summary['status'], 'completed_with_failures')
            self.assertIsNone(summary['best_objective'])
            self.assertIsNone(summary['best_feasible_objective'])
            self.assertFalse((self.root/method/'best.json').exists())
            self.assertEqual(len([row for row in self.rows(method) if row['valid']]), 4)

    def test_resume_pins_settings_and_botorch_dependencies(self):
        for method, _ in METHODS:
            self.run_problem(ConstrainedQuadratic(), method, method, budget=3)
            saved = json.loads((self.root/method/'experiment.json').read_text())
            self.assertIsNone(saved['population'])
            self.assertIsNone(saved['sigma_normalized'])
            self.assertEqual(saved['optimizer_settings']['batch_size'], 2)
            for key in ('python', 'numpy', 'scipy', 'torch', 'botorch', 'gpytorch', 'linear-operator'):
                changed = copy.deepcopy(saved)
                changed['versions'][key] = 'changed'
                with self.subTest(method=method, version=key), self.assertRaisesRegex(ResumeError, key):
                    validate_experiment(saved, changed)
            changed = copy.deepcopy(saved)
            changed['optimizer_settings']['batch_size'] = 1
            with self.assertRaisesRegex(ResumeError, 'optimizer_settings'):
                validate_experiment(saved, changed)

    def test_invalid_constraint_schema_is_counted_as_failed_before_valid_journaling(self):
        for method, _ in METHODS:
            for label, malformed in (
                    ('missing', dict(status='ok', objective=1., constraints={'limit': -.1})),
                    ('inconsistent', dict(status='ok', objective=1., feasible=False,
                                          constraints={'limit': -.1, 'floor': -.1}))):
                with self.subTest(method=method, schema=label):
                    problem = ConstrainedQuadratic()
                    baseline = problem.evaluate_raw(problem.initial_design())
                    folder = method+'-'+label
                    with patch.object(problem, 'evaluate_raw', side_effect=[baseline, malformed]) as evaluate:
                        with self.assertRaises(ValueError):
                            self.run_problem(problem, folder, method, failure_penalty=1e6)
                    self.assertEqual(evaluate.call_count, 2)
                    summary = json.loads((self.root/folder/'summary.json').read_text())
                    self.assertEqual((summary['attempts'], summary['successful_evaluations'],
                                      summary['failed_evaluations']), (2, 1, 1))
                    self.assertEqual(summary['status'], 'failed')
                    row = self.rows(folder)[-1]
                    self.assertFalse(row['valid'])
                    self.assertIsNone(row['objective'])
                    self.assertNotIn('result', row)

    @unittest.skipUnless(importlib.util.find_spec('ioh'), 'optional native IOH unavailable')
    def test_native_ioh_logs_unmodified_raw_values_and_rebuilds_history_without_cfd(self):
        for method, _ in METHODS:
            with self.subTest(method=method):
                before, after = ConstrainedQuadratic(failures=(2,)), ConstrainedQuadratic()
                first = self.run_problem(before, method, method, budget=4, with_ioh=True, failure_penalty=1e6)
                original_ioh = Path(first['ioh_directory'])
                original_files = {path: path.read_bytes() for path in original_ioh.rglob('*') if path.is_file()}
                summary = self.run_problem(after, method, method, resume=True, extend_budget=6,
                                           with_ioh=True, failure_penalty=1e6)
                self.assertEqual((len(before.calls), len(after.calls), summary['new_attempts']), (4, 2, 2))
                self.assertEqual(original_files, {path: path.read_bytes() for path in original_files})
                rows = self.rows(method)
                self.assertTrue(any(row['valid'] and not row['feasible'] for row in rows))
                log = next(Path(summary['ioh_directory']).rglob('*.dat'))
                lines = log.read_text().splitlines()
                self.assertEqual(lines[0].split(), ['evaluations', 'raw_y', 'x0', 'x1'])
                trace = [list(map(float, line.split())) for line in lines[1:] if line.strip()]
                self.assertEqual([int(line[0]) for line in trace], list(range(1, 7)))
                for actual, expected in zip(trace, rows):
                    # Native IOH writes raw_y to ten decimals and positions to six.
                    self.assertAlmostEqual(actual[1], expected['objective'], delta=5.1e-11)
                    for coordinate, x in zip(actual[2:], expected['x']):
                        self.assertAlmostEqual(coordinate, x, delta=5.1e-7)
                manifest = json.loads((self.root/method/'experiment.json').read_text())
                self.assertIn('diagnostic', manifest['ioh_trace'])
                metadata = json.loads(next(Path(summary['ioh_directory']).glob('IOHprofiler*.json')).read_text())
                self.assertIn('diagnostic', metadata['algorithm']['info'])
                feasible = [row['objective'] for row in rows if row['valid'] and row['feasible']]
                self.assertEqual(summary['best_objective'], min(feasible) if feasible else None)

    def test_cli_resume_restores_constrained_batch_options(self):
        for method, _ in METHODS:
            output = self.root/method
            before, after = ConstrainedQuadratic(), ConstrainedQuadratic()
            before.name = after.name = 'P000'
            with patch('flowfield.optimization.cli._make_problem', return_value=before), \
                    contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(main(['--problem', 'P000', '--optimizer', method, '--budget', '4',
                    '--seed', '0', '--cbo-initial-points', '3', '--cbo-candidates', '16',
                    '--cbo-batch-size', '2', '--cbo-mc-samples', '16', '--output', str(output)]), 0)
            with patch('flowfield.optimization.cli._make_problem', return_value=after), \
                    contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(main(['--resume', '--extend-budget', '6', '--output', str(output)]), 0)
            reference = ConstrainedQuadratic()
            self.run_problem(reference, method+'-reference', method)
            self.assertEqual(before.calls+after.calls, reference.calls)
            saved = json.loads((output/'P000/experiment.json').read_text())
            self.assertEqual(saved['optimizer'], method)
            self.assertEqual(saved['optimizer_settings']['batch_size'], 2)
            self.assertEqual(saved['optimizer_settings']['mc_samples'], 16)

    def test_p003_evaluates_unmodified_infeasible_fields_with_explicit_volume_constraint(self):
        from flowfield import P003Problem, TopologyConfig
        for method, _ in METHODS:
            with self.subTest(method=method):
                problem = P003Problem(config=TopologyConfig(design_nx=4, design_ny=4, filter_radius_m=.004))
                calls = []
                def synthetic_evaluate(geometry, config, output_root, runtime):
                    x = list(geometry['normalized_design'])
                    calls.append(x)
                    objective = -sum(x)/len(x)
                    return dict(status='ok', objective=objective,
                        objectives={'negative_power_domain_W': objective},
                        constraints={'channel_volume': geometry['volume_fraction']-config.volume_limit},
                        case_directory=None, runtime={'backend': 'synthetic-test'})
                with patch('flowfield.problems.level4_high_dimensional_topology.p003.evaluation.evaluate',
                           side_effect=synthetic_evaluate):
                    summary = self.run_problem(problem, method, method, budget=4)
                rows = self.rows(method)
                self.assertEqual(calls, [row['x'] for row in rows])
                self.assertTrue(any(row['result']['constraints']['channel_volume'] > 0 for row in rows))
                for row in rows:
                    self.assertEqual(len(row['x']), problem.dimension)
                    self.assertEqual(row['objective'], -sum(row['x'])/problem.dimension)
                    self.assertAlmostEqual(row['result']['constraints']['channel_volume'],
                        problem.decode(row['x'])['volume_fraction']-problem.config.volume_limit)
                feasible = [row['objective'] for row in rows if row['feasible']]
                self.assertEqual(summary['best_objective'], min(feasible) if feasible else None)


if __name__ == '__main__':
    unittest.main()
