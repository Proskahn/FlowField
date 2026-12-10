"""Particle-swarm feedback, bounded search, strict budgets and journal replay."""
import contextlib
import importlib.util
import io
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from flowfield.optimization import PSOSampler, list_optimizers, main, optimize
from flowfield.optimization.state import ResumeError
from flowfield.problem import FlowFieldProblem
from test_optimization import CountingProblem, DiscreteProblem


class ScaledQuadratic(FlowFieldProblem):
    def __init__(self, lower, upper):
        super().__init__('ScaledPSOTest', len(lower), lower, upper)

    def decode(self, x):
        return self.validate_design(x)

    def evaluate_raw(self, x):
        normalized = [(v-lo)/(hi-lo) for v, lo, hi in
                      zip(x, self.lower_bounds, self.upper_bounds)]
        return dict(objective=sum((v-.25)**2 for v in normalized))


class PSOTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def run_problem(self, name='run', problem=None, **options):
        problem = problem or CountingProblem()
        summary = optimize(problem, optimizer='pso', output=self.root/name,
                           **(dict(budget=21, seed=0, population=4, with_ioh=False) | options))
        return problem, summary

    def rows(self, name='run'):
        return [json.loads(line) for line in
                (self.root/name/'evaluations.jsonl').read_text().splitlines()]

    def test_strict_budget_includes_baseline_and_partial_swarm(self):
        for budget in (1, 2, 4, 5, 6, 9, 14):
            with self.subTest(budget=budget):
                problem, summary = self.run_problem(str(budget), budget=budget)
                rows = self.rows(str(budget))
                self.assertEqual((len(problem.calls), len(rows), summary['attempts']), (budget,)*3)
                self.assertEqual(summary['complete_generations'], (budget-1)//4)
                self.assertEqual(summary['partial_generation_evaluations'], (budget-1)%4)
                self.assertEqual(summary['stop_reason'], 'evaluation_budget')
                self.assertEqual(rows[0]['phase'], 'baseline')
                self.assertEqual(rows[0]['x'], problem.initial_design())
                self.assertTrue(all(-2 <= v <= 4 for row in rows for v in row['x']))
                self.assertEqual(summary['best_objective'], min(row['objective'] for row in rows))

    def test_seed_zero_reproducibility_and_private_rng(self):
        original = random.getstate()
        first, _ = self.run_problem('first')
        second, _ = self.run_problem('second')
        other, _ = self.run_problem('other', seed=1)
        self.assertEqual(random.getstate(), original)
        self.assertEqual(first.calls, second.calls)
        self.assertNotEqual(first.calls[1:], other.calls[1:])

    def test_swarm_improves_quadratic_beyond_initial_population(self):
        _, summary = self.run_problem(budget=241, population=8)
        rows = self.rows()
        initial_best = min(row['objective'] for row in rows[:9])
        self.assertLess(summary['best_objective'], initial_best*.01)
        self.assertLess(summary['best_objective'], 1e-3)
        self.assertEqual(summary['best_objective'], min(row['objective'] for row in rows))

    def test_feedback_selects_global_attractor_and_retains_personal_bests(self):
        problem = CountingProblem()
        samplers = [PSOSampler(problem, seed=0, initial=problem.initial_design()) for _ in range(2)]
        batches = []
        for sampler in samplers:
            sampler.initialize(problem.initial_design(), dict(objective=100.))
            batches.append(sampler.ask())
        self.assertEqual(*batches)
        for index, (sampler, batch) in enumerate(zip(samplers, batches)):
            best_index = index*(len(batch)-1)
            sampler.tell(batch, [dict(objective=0. if i == best_index else 10.)
                                 for i in range(len(batch))])
            expected = [(v-lo)/(hi-lo) for v, lo, hi in
                        zip(batch[best_index], problem.lower_bounds, problem.upper_bounds)]
            self.assertEqual(sampler.global_best_position, expected)
            self.assertEqual(sampler.global_best_value, 0.)
        next_batches = [sampler.ask() for sampler in samplers]
        self.assertNotEqual(*next_batches)
        for sampler, batch in zip(samplers, next_batches):
            personal = [list(row) for row in sampler.personal_best_positions]
            global_best = list(sampler.global_best_position)
            sampler.tell(batch, [dict(objective=1000.) for _ in batch])
            self.assertEqual(sampler.personal_best_positions, personal)
            self.assertEqual(sampler.global_best_position, global_best)
            self.assertEqual(sampler.global_best_value, 0.)

    def test_baseline_is_an_attractor_without_a_second_baseline_evaluation(self):
        problem = CountingProblem()
        samplers = [PSOSampler(problem, seed=3, initial=problem.initial_design()) for _ in range(2)]
        first_batches, next_batches = [], []
        for sampler, objective in zip(samplers, (-1., 100.)):
            sampler.initialize(problem.initial_design(), dict(objective=objective))
            batch = sampler.ask()
            first_batches.append(batch)
            self.assertNotIn(problem.initial_design(), batch)
            sampler.tell(batch, [dict(objective=float(i)) for i in range(len(batch))])
            next_batches.append(sampler.ask())
        self.assertEqual(*first_batches)
        self.assertNotEqual(*next_batches)

    def test_bounds_and_normalized_dynamics_on_differently_scaled_axes(self):
        problems = [ScaledQuadratic([0., 0.], [1., 1.]),
                    ScaledQuadratic([-8., 16.], [8., 80.])]
        samplers = [PSOSampler(p, seed=7, initial=p.initial_design(), population=8) for p in problems]
        for sampler, problem in zip(samplers, problems):
            sampler.initialize(problem.initial_design(), problem.evaluate_raw(problem.initial_design()))
        for _ in range(30):
            batches = [sampler.ask() for sampler in samplers]
            for a, b in zip(*batches):
                for actual, value, lo, hi in zip(a, b, problems[1].lower_bounds, problems[1].upper_bounds):
                    self.assertAlmostEqual(actual, (value-lo)/(hi-lo), places=11)
            for sampler, problem, batch in zip(samplers, problems, batches):
                for row in batch:
                    problem.validate_design(row)
                sampler.tell(batch, [problem.evaluate_raw(row) for row in batch])

    def test_protocol_rejects_mismatched_and_nonfinite_feedback(self):
        problem = CountingProblem()
        sampler = PSOSampler(problem, seed=0, initial=problem.initial_design())
        with self.assertRaises(RuntimeError):
            sampler.ask()
        sampler.initialize(problem.initial_design(), dict(objective=2.))
        batch = sampler.ask()
        with self.assertRaises(RuntimeError):
            sampler.ask()
        with self.assertRaises(ValueError):
            sampler.tell(batch, [])
        for value in (math.nan, math.inf, -math.inf):
            with self.subTest(value=value), self.assertRaises(ValueError):
                sampler.tell(batch, [dict(objective=value) for _ in batch])
        sampler.tell(batch, [problem.evaluate_raw(row) for row in batch])
        self.assertEqual(len(sampler.ask()), 4)

    def test_failures_consume_budget_and_are_excluded_from_reported_best(self):
        problem, summary = self.run_problem(problem=CountingProblem(failures=(2, 5)), failure_penalty=1e6)
        rows = self.rows()
        self.assertEqual(len(problem.calls), 21)
        self.assertEqual(summary['failed_evaluations'], 2)
        self.assertEqual(summary['status'], 'completed_with_failures')
        self.assertEqual([row['objective'] for row in rows if not row['valid']], [1e6, 1e6])
        self.assertEqual(summary['best_objective'], min(row['objective'] for row in rows if row['valid']))

    def test_interrupted_resume_matches_uninterrupted_stream_without_new_replay_calls(self):
        reference, expected = self.run_problem('reference')
        for stop in (1, 3, 5, 12, 21):
            with self.subTest(stop=stop):
                name = str(stop)
                before, after = CountingProblem(), CountingProblem()
                def progress(problem, index, budget, status):
                    if index == stop and status == 'ok':
                        raise KeyboardInterrupt()
                with self.assertRaises(KeyboardInterrupt):
                    self.run_problem(name, before, progress=progress)
                prefix = (self.root/name/'evaluations.jsonl').read_bytes()
                _, resumed = self.run_problem(name, after, resume=True)
                self.assertEqual(before.calls+after.calls, reference.calls)
                self.assertEqual(resumed['new_attempts'], 21-stop)
                for key in ('best_objective', 'complete_generations', 'partial_generation_evaluations'):
                    self.assertEqual(resumed[key], expected[key])
                self.assertTrue((self.root/name/'evaluations.jsonl').read_bytes().startswith(prefix))

    def test_budget_extension_continues_partial_and_complete_swarms(self):
        reference, expected = self.run_problem('reference', budget=25)
        for first_budget in (1, 6, 9):
            with self.subTest(first_budget=first_budget):
                name = str(first_budget)
                before, _ = self.run_problem(name, budget=first_budget)
                after, resumed = self.run_problem(name, resume=True, extend_budget=25)
                self.assertEqual(before.calls+after.calls, reference.calls)
                self.assertEqual(resumed['new_attempts'], 25-first_budget)
                self.assertEqual(resumed['best_objective'], expected['best_objective'])
                self.assertEqual(resumed['complete_generations'], 6)

    def test_interrupted_evaluation_resumes_as_penalty_without_retry(self):
        before = CountingProblem(interrupt=3)
        with self.assertRaises(KeyboardInterrupt):
            self.run_problem('pending', before, failure_penalty=1e6)
        after, summary = self.run_problem('pending', resume=True, failure_penalty=1e6)
        reference, expected = self.run_problem('reference', CountingProblem(failures=(3,)), failure_penalty=1e6)
        self.assertEqual(before.calls+after.calls, reference.calls)
        self.assertEqual((summary['attempts'], summary['new_attempts'], summary['failed_evaluations']), (21, 18, 1))
        self.assertEqual(summary['best_objective'], expected['best_objective'])

    def test_manifest_records_settings_and_rejects_incompatible_resume(self):
        self.run_problem(budget=9, population=8)
        path = self.root/'run/experiment.json'
        original = json.loads(path.read_text())
        self.assertEqual(original['optimizer'], 'pso')
        self.assertEqual(original['population'], 8)
        self.assertIsNone(original['sigma_normalized'])
        self.assertTrue(original['optimizer_settings'])
        for change in ('optimizer_revision', 'settings', 'python', 'population'):
            with self.subTest(change=change):
                saved = json.loads(json.dumps(original))
                if change == 'settings':
                    saved['optimizer_settings']['changed'] = True
                elif change == 'python':
                    saved['versions']['python'] = 'different'
                elif change == 'population':
                    saved['population'] = 4
                else:
                    saved[change] = 'different'
                path.write_text(json.dumps(saved))
                problem = CountingProblem()
                with self.assertRaises(ResumeError):
                    self.run_problem(problem=problem, budget=9, population=8, resume=True)
                self.assertEqual(problem.calls, [])

    def test_registry_cli_plan_and_unsupported_regimes(self):
        self.assertIn('pso', list_optimizers())
        capture = io.StringIO()
        output = self.root/'plan'
        with contextlib.redirect_stdout(capture):
            self.assertEqual(main(['--problem', 'P000', '--optimizer', 'pso', '--population', '8',
                                   '--budget', '40', '--output', str(output), '--dry-run']), 0)
        plan = json.loads(capture.getvalue())
        self.assertEqual(plan['maximum_cfd_attempts'], 40)
        self.assertIsNone(plan['problems'][0]['sigma_normalized'])
        self.assertTrue(plan['problems'][0]['optimizer_settings'])
        self.assertFalse(output.exists())
        for name, problem, extra in (('integer', DiscreteProblem(), {}),
                                     ('multi', CountingProblem(), {'regime': 'multi'})):
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.run_problem(name, problem, **extra)
            self.assertEqual(problem.calls, [])
            self.assertFalse((self.root/name).exists())

    def test_benchmark_cli_and_repeated_seed_matrix(self):
        from flowfield.benchmarking import run_benchmark
        from flowfield.benchmarking.runner import main as benchmark_main
        capture = io.StringIO()
        with contextlib.redirect_stdout(capture):
            self.assertEqual(benchmark_main(['--problem', 'P000', '--optimizer', 'pso',
                '--seeds', '0', '1', '--population', '8', '--budget', '12', '--no-ioh',
                '--output', str(self.root/'plan'), '--dry-run']), 0)
        self.assertEqual(json.loads(capture.getvalue())['optimizer_options']['pso']['population'], 8)
        self.assertFalse((self.root/'plan').exists())
        with patch('flowfield.benchmarking.runner.create_problem', side_effect=lambda *a, **k: CountingProblem()):
            result = run_benchmark(problems=['P000'], optimizers=['pso'], seeds=[0, 1], budget=12,
                                   output=self.root/'matrix', with_ioh=False,
                                   optimizer_options={'pso': {'population': 8}})
        self.assertEqual(result['status'], 'completed')
        self.assertEqual([run['attempts'] for run in result['runs']], [12, 12])
        designs = [[row['x'] for row in self.rows(f'matrix/P000/pso/seed-{seed}')] for seed in (0, 1)]
        self.assertNotEqual(*designs)

    def test_cli_resume_restores_pso_options_and_extends_partial_swarm(self):
        output = self.root/'cli'
        before, after, finished = CountingProblem(), CountingProblem(), CountingProblem()
        for problem in (before, after, finished):
            problem.name = 'P000'
        with patch('flowfield.optimization.cli._make_problem', return_value=before), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(main(['--problem', 'P000', '--optimizer', 'pso', '--population', '8',
                '--seed', '0', '--budget', '6', '--output', str(output)]), 0)
        manifest_path = output/'P000/experiment.json'
        original = json.loads(manifest_path.read_text())
        with patch('flowfield.optimization.cli._make_problem', return_value=after), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(main(['--resume', '--extend-budget', '19', '--output', str(output)]), 0)
        restored = json.loads(manifest_path.read_text())
        for key in ('optimizer', 'optimizer_revision', 'optimizer_settings', 'population', 'seed'):
            self.assertEqual(restored[key], original[key])
        self.assertEqual((restored['optimizer'], restored['population'], restored['budget']), ('pso', 8, 19))
        reference = CountingProblem()
        reference.name = 'P000'
        _, expected = self.run_problem('reference', reference, budget=19, population=8)
        self.assertEqual(before.calls+after.calls, reference.calls)
        summary = json.loads((output/'P000/summary.json').read_text())
        self.assertEqual((len(before.calls), len(after.calls), summary['new_attempts']), (6, 13, 13))
        for key in ('best_objective', 'complete_generations', 'partial_generation_evaluations'):
            self.assertEqual(summary[key], expected[key])
        with patch('flowfield.optimization.cli._make_problem', return_value=finished), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(main(['--resume', '--output', str(output)]), 0)
        self.assertEqual(finished.calls, [])

    def test_p002_mapping_scalarization_and_partial_swarm_resume_with_synthetic_cfd(self):
        """Use real P002 conversion and scalarization; replace only the CFD boundary."""
        from flowfield.problems.level2_medium_parametric.p002 import BASELINE_X, P002Problem
        from flowfield.problems.level2_medium_parametric.p002.config import PARAMETERS, scalar_objective
        calls = {}
        def synthetic_evaluate(geometry, config, output_root, runtime):
            calls.setdefault(str(output_root), []).append(list(geometry['normalized_design']))
            dimensions = geometry['dimensions_mm']
            voltage = 2.+.02*sum((dimensions[key]-1.1)**2 for key in PARAMETERS)
            pressure = 100.+sum((dimensions[key]-.8)**2 for key in PARAMETERS)
            return dict(status='ok', objective=scalar_objective(voltage, pressure, config),
                        objectives=dict(voltage_V=voltage, pressure_sum_Pa=pressure), constraints={},
                        case_directory=None, runtime={'backend': 'synthetic-test'},
                        metrics={'synthetic_test_only': True})
        resumed_problem = P002Problem(output_root=self.root/'synthetic-resumed-cases')
        reference_problem = P002Problem(output_root=self.root/'synthetic-reference-cases')
        with patch('flowfield.problems.level2_medium_parametric.p002.evaluation.evaluate',
                   side_effect=synthetic_evaluate):
            self.run_problem('p002-resumed', resumed_problem, budget=6, population=8, seed=42)
            _, resumed = self.run_problem('p002-resumed', resumed_problem, resume=True,
                                          extend_budget=17, population=8, seed=42)
            _, expected = self.run_problem('p002-reference', reference_problem,
                                           budget=17, population=8, seed=42)
        self.assertEqual(calls[str(resumed_problem.output_root)], calls[str(reference_problem.output_root)])
        self.assertEqual(len(calls[str(resumed_problem.output_root)]), 17)
        self.assertEqual(resumed['new_attempts'], 11)
        self.assertEqual(resumed['complete_generations'], 2)
        self.assertEqual(resumed['best_objective'], expected['best_objective'])
        rows = self.rows('p002-resumed')
        self.assertEqual(rows[0]['x'], list(BASELINE_X))
        self.assertEqual(list(rows[0]['result']['metadata']['geometry']['dimensions_mm'].values()), [1.]*7)
        for row in rows:
            self.assertEqual(len(row['x']), 7)
            resumed_problem.validate_design(row['x'])
            result = row['result']
            self.assertEqual(result['metadata']['geometry'], resumed_problem.decode(row['x']))
            self.assertTrue(result['metrics']['synthetic_test_only'])
            self.assertEqual(result['metadata']['scalarization'], 'total_power_w')
            self.assertAlmostEqual(row['objective'],
                                   1.21*result['objectives']['voltage_V']
                                   + 2.5e-7*result['objectives']['pressure_sum_Pa'])

    def test_unrepaired_sampler_requires_no_optional_packages(self):
        code = '''
import sys
class BlockOptional:
    def find_spec(self, fullname, *args):
        if fullname.split('.')[0] in ('numpy', 'scipy', 'cma', 'sklearn', 'ioh', 'torch'):
            raise ImportError('Optional import blocked: '+fullname)
sys.meta_path.insert(0, BlockOptional())
from flowfield import P000Problem
from flowfield.optimization import PSOSampler
p = P000Problem()
s = PSOSampler(p, seed=0, initial=p.initial_design())
s.initialize(p.initial_design(), dict(objective=1.))
for _ in range(3):
    batch = s.ask()
    assert len(batch) == 4
    s.tell(batch, [dict(objective=sum(v*v for v in row)) for row in batch])
'''
        child = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
        self.assertEqual(child.returncode, 0, child.stderr)

    @unittest.skipUnless(all(importlib.util.find_spec(name) for name in ('numpy', 'scipy')),
                         'optional synthetic repair dependencies unavailable')
    def test_optional_problem_repair_evaluates_feasible_coordinates_and_replays(self):
        from test_random_search import VolumeProblem
        before, _ = self.run_problem('repaired', VolumeProblem(), budget=7)
        after, summary = self.run_problem('repaired', VolumeProblem(), resume=True, extend_budget=17)
        reference, expected = self.run_problem('reference', VolumeProblem(), budget=17)
        self.assertEqual(before.calls+after.calls, reference.calls)
        self.assertEqual(summary['best_objective'], expected['best_objective'])
        rows = self.rows('repaired')
        self.assertTrue(any(row['proposal']['applied'] for row in rows[1:]))
        self.assertTrue(all(row['proposal']['candidate_repair'] for row in rows[1:]))
        for row in rows:
            self.assertLessEqual(reference.decode(row['x'])['volume_fraction'], reference.config.volume_limit+1e-12)


if __name__ == '__main__':
    unittest.main()
