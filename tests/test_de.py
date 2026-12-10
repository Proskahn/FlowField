"""Differential evolution operators, strict budgets and deterministic recovery."""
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

from flowfield.optimization import DifferentialEvolutionSampler, list_optimizers, main, optimize
from flowfield.optimization.state import ResumeError
from flowfield.problem import FlowFieldProblem
from flowfield.runtime import SimulationError
from test_optimization import CountingProblem, DiscreteProblem


class ScaledQuadratic(FlowFieldProblem):
    def __init__(self, lower=(0., 0.), upper=(1., 1.)):
        super().__init__('ScaledDETest', len(lower), lower, upper)

    def decode(self, x):
        return self.validate_design(x)

    def evaluate_raw(self, x):
        return dict(objective=sum(((v-lo)/(hi-lo)-.25)**2 for v, lo, hi in
                                  zip(x, self.lower_bounds, self.upper_bounds)))


class DETests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def run_problem(self, name='run', problem=None, **options):
        problem = problem or CountingProblem()
        summary = optimize(problem, optimizer='de', output=self.root/name,
                           **(dict(budget=20, seed=0, population=4, with_ioh=False) | options))
        return problem, summary

    def rows(self, name='run'):
        return [json.loads(line) for line in
                (self.root/name/'evaluations.jsonl').read_text().splitlines()]

    def test_rand_one_bin_donors_forced_coordinate_clipping_and_greedy_selection(self):
        problem = ScaledQuadratic()
        sampler = DifferentialEvolutionSampler(problem, seed=0, initial=problem.initial_design())
        sampler.initialize(problem.initial_design(), dict(objective=10.))
        initial = sampler.ask()
        self.assertEqual(len(initial), 3)
        sampler.tell(initial, [dict(objective=10.) for _ in initial])
        parents = [([.2, .7], 10.), ([.4, .1], 20.), ([.6, .9], 30.), ([.8, .3], 40.)]
        sampler.population = [(list(x), value) for x, value in parents]

        class ControlledRNG:
            """All random crossover tests fail, leaving the forced coordinate."""
            def __init__(self):
                self.donor_pools = []
            def sample(self, pool, count):
                self.donor_pools.append(list(pool))
                if count != 3:
                    raise AssertionError('rand/1 requires three distinct donors')
                return list(pool)[:count]
            def randrange(self, size):
                if size != 2:
                    raise AssertionError('Forced coordinate must range over the dimension')
                return 0
            def random(self):
                return .99

        sampler.rng = rng = ControlledRNG()
        trial = sampler.ask()
        self.assertEqual(rng.donor_pools, [[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]])
        # Hand-computed x_a + .8*(x_b-x_c), clipped, on coordinate zero only.
        for actual, expected in zip(trial, ([.24, .7], [.04, .1], [0., .9], [.04, .3])):
            for value, wanted in zip(actual, expected):
                self.assertAlmostEqual(value, wanted)
        self.assertEqual(sampler.population, parents)  # Synchronous frozen parents.
        sampler.tell(trial, [dict(objective=value) for value in (9., 21., 30., 50.)])
        self.assertEqual(sampler.population, [(trial[0], 9.), parents[1], (trial[2], 30.), parents[3]])

    def test_protocol_rejects_bad_options_and_feedback_without_changing_population(self):
        problem = CountingProblem()
        for options in ({'population': 3}, {'population': True}, {'seed': -1}, {'seed': True}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                DifferentialEvolutionSampler(problem, initial=problem.initial_design(), **({'seed': 0} | options))
        sampler = DifferentialEvolutionSampler(problem, seed=0, initial=problem.initial_design())
        with self.assertRaises(RuntimeError):
            sampler.ask()
        sampler.initialize(problem.initial_design(), dict(objective=2.))
        with self.assertRaises(ValueError):
            sampler.initialize(problem.initial_design(), dict(objective=2.))
        batch = sampler.ask()
        parents = [(list(x), value) for x, value in sampler.population]
        with self.assertRaises(RuntimeError):
            sampler.ask()
        with self.assertRaises(ValueError):
            sampler.tell(batch, [])
        with self.assertRaises(ValueError):
            sampler.tell(list(reversed(batch)), [dict(objective=1.) for _ in batch])
        for value in (math.nan, math.inf, -math.inf, True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                sampler.tell(batch, [dict(objective=1.), dict(objective=value), dict(objective=2.)])
            self.assertEqual(sampler.population, parents)
        sampler.tell(batch, [problem.evaluate_raw(x) for x in batch])
        self.assertEqual(len(sampler.ask()), 4)

    def test_normalized_search_respects_heterogeneous_bounds(self):
        problems = [ScaledQuadratic(), ScaledQuadratic((-8., 16.), (8., 80.))]
        samplers = [DifferentialEvolutionSampler(p, seed=7, initial=p.initial_design(), population=8)
                    for p in problems]
        for sampler, problem in zip(samplers, problems):
            sampler.initialize(problem.initial_design(), problem.evaluate_raw(problem.initial_design()))
        for _ in range(12):
            batches = [sampler.ask() for sampler in samplers]
            for first, second in zip(*batches):
                for actual, value, lo, hi in zip(first, second, problems[1].lower_bounds, problems[1].upper_bounds):
                    self.assertAlmostEqual(actual, (value-lo)/(hi-lo), places=11)
            for sampler, problem, batch in zip(samplers, problems, batches):
                for row in batch:
                    problem.validate_design(row)
                sampler.tell(batch, [problem.evaluate_raw(row) for row in batch])

    def test_seed_zero_reproducibility_and_rng_isolation(self):
        original = random.getstate()
        first, _ = self.run_problem('first')
        second, _ = self.run_problem('second', sigma=.4)
        other, _ = self.run_problem('other', seed=1)
        self.assertEqual(random.getstate(), original)
        self.assertEqual(first.calls, second.calls)
        self.assertNotEqual(first.calls[1:], other.calls[1:])

    def test_convergence_improves_beyond_initial_population(self):
        _, summary = self.run_problem(population=12, budget=480)
        rows = self.rows()
        initial_best = min(row['objective'] for row in rows[:12])
        self.assertLess(summary['best_objective'], initial_best*.001)
        self.assertLess(summary['best_objective'], 1e-4)
        self.assertEqual(summary['best_objective'], min(row['objective'] for row in rows))

    def test_budget_counts_baseline_as_initial_population_member(self):
        for budget, complete, partial in ((1, 0, 0), (2, 0, 1), (3, 0, 2), (4, 1, 0),
                                          (5, 1, 1), (7, 1, 3), (8, 2, 0), (13, 3, 1)):
            with self.subTest(budget=budget):
                problem, summary = self.run_problem(str(budget), budget=budget)
                rows = self.rows(str(budget))
                self.assertEqual((len(problem.calls), len(rows), summary['attempts']), (budget,)*3)
                self.assertEqual(summary['complete_generations'], complete)
                self.assertEqual(summary['partial_generation_evaluations'], partial)
                self.assertEqual(summary['stop_reason'], 'evaluation_budget')
                self.assertEqual(rows[0]['phase'], 'baseline')
                self.assertEqual(rows[0]['x'], problem.initial_design())
                self.assertTrue(all(-2 <= value <= 4 for row in rows for value in row['x']))
                self.assertTrue(all(row['generation'] == 1 for row in rows[1:4]))
                if budget >= 5:
                    self.assertEqual(rows[4]['generation'], 2)

    def test_interrupted_initialization_and_trial_generations_replay_exactly(self):
        reference, expected = self.run_problem('reference')
        for stop in (1, 2, 4, 6, 9, 20):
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
                self.assertEqual(resumed['new_attempts'], 20-stop)
                for key in ('best_objective', 'complete_generations', 'partial_generation_evaluations'):
                    self.assertEqual(resumed[key], expected[key])
                self.assertTrue((self.root/name/'evaluations.jsonl').read_bytes().startswith(prefix))

    def test_budget_extension_continues_partial_initial_and_trial_populations(self):
        reference, expected = self.run_problem('reference')
        for initial_budget in (1, 2, 4, 7):
            with self.subTest(initial_budget=initial_budget):
                name = str(initial_budget)
                before, _ = self.run_problem(name, budget=initial_budget)
                after, resumed = self.run_problem(name, resume=True, extend_budget=20)
                self.assertEqual(before.calls+after.calls, reference.calls)
                self.assertEqual(resumed['new_attempts'], 20-initial_budget)
                self.assertEqual(resumed['best_objective'], expected['best_objective'])
                self.assertEqual(resumed['complete_generations'], 5)

    def test_failed_or_interrupted_calls_consume_budget_without_becoming_reported_best(self):
        before = CountingProblem(interrupt=3)
        with self.assertRaises(KeyboardInterrupt):
            self.run_problem('pending', before, failure_penalty=1e6)
        after, summary = self.run_problem('pending', resume=True, failure_penalty=1e6)
        reference, expected = self.run_problem('reference', CountingProblem(failures=(3,)), failure_penalty=1e6)
        self.assertEqual(before.calls+after.calls, reference.calls)
        self.assertEqual((summary['attempts'], summary['new_attempts'], summary['failed_evaluations']), (20, 17, 1))
        self.assertEqual(summary['best_objective'], expected['best_objective'])
        _, penalized = self.run_problem('small-penalty', CountingProblem(failures=(2, 5)), failure_penalty=1e-20)
        rows = self.rows('small-penalty')
        self.assertEqual(penalized['failed_evaluations'], 2)
        self.assertEqual(penalized['status'], 'completed_with_failures')
        self.assertEqual(penalized['best_objective'], min(row['objective'] for row in rows if row['valid']))

    def test_manifest_and_resume_guard_algorithm_settings_population_and_python(self):
        self.run_problem(budget=9, population=8)
        path = self.root/'run/experiment.json'
        original = json.loads(path.read_text())
        self.assertEqual(original['optimizer'], 'de')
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

    def test_registry_cli_plan_rejects_integer_and_multi_objective_use(self):
        self.assertIn('de', list_optimizers())
        capture = io.StringIO()
        with contextlib.redirect_stdout(capture):
            self.assertEqual(main(['--problem', 'P002', '--optimizer', 'de', '--population', '8',
                '--budget', '40', '--output', str(self.root/'plan'), '--dry-run']), 0)
        plan = json.loads(capture.getvalue())
        self.assertEqual(plan['maximum_cfd_attempts'], 40)
        self.assertEqual(plan['problems'][0]['population'], 8)
        self.assertTrue(plan['problems'][0]['optimizer_settings'])
        self.assertFalse((self.root/'plan').exists())
        for name, problem, extra in (('integer', DiscreteProblem(), {}),
                                     ('multi', CountingProblem(), {'regime': 'multi'})):
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.run_problem(name, problem, **extra)
            self.assertEqual(problem.calls, [])
            self.assertFalse((self.root/name).exists())

    def test_cli_resume_restores_de_settings_and_extends_partial_population(self):
        output = self.root/'cli'
        before, after, finished = CountingProblem(), CountingProblem(), CountingProblem()
        for problem in (before, after, finished):
            problem.name = 'P000'
        with patch('flowfield.optimization.cli._make_problem', return_value=before), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(main(['--problem', 'P000', '--optimizer', 'de', '--population', '8',
                '--seed', '0', '--budget', '6', '--output', str(output)]), 0)
        original = json.loads((output/'P000/experiment.json').read_text())
        with patch('flowfield.optimization.cli._make_problem', return_value=after), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(main(['--resume', '--extend-budget', '19', '--output', str(output)]), 0)
        restored = json.loads((output/'P000/experiment.json').read_text())
        for key in ('optimizer', 'optimizer_revision', 'optimizer_settings', 'population', 'seed'):
            self.assertEqual(restored[key], original[key])
        self.assertEqual((restored['optimizer'], restored['population'], restored['budget']), ('de', 8, 19))
        reference, expected = self.run_problem('reference', budget=19, population=8)
        self.assertEqual(before.calls+after.calls, reference.calls)
        summary = json.loads((output/'P000/summary.json').read_text())
        self.assertEqual((len(before.calls), len(after.calls), summary['new_attempts']), (6, 13, 13))
        for key in ('best_objective', 'complete_generations', 'partial_generation_evaluations'):
            self.assertEqual(summary[key], expected[key])
        with patch('flowfield.optimization.cli._make_problem', return_value=finished), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(main(['--resume', '--output', str(output)]), 0)
        self.assertEqual(finished.calls, [])

    def test_benchmark_cli_and_independent_seed_matrix(self):
        from flowfield.benchmarking import run_benchmark
        from flowfield.benchmarking.runner import main as benchmark_main
        capture = io.StringIO()
        with contextlib.redirect_stdout(capture):
            self.assertEqual(benchmark_main(['--problem', 'P000', '--optimizer', 'de', '--seeds', '0', '1',
                '--population', '8', '--budget', '12', '--no-ioh', '--output', str(self.root/'plan'), '--dry-run']), 0)
        self.assertEqual(json.loads(capture.getvalue())['optimizer_options']['de']['population'], 8)
        self.assertFalse((self.root/'plan').exists())
        with patch('flowfield.benchmarking.runner.create_problem', side_effect=lambda *a, **k: CountingProblem()):
            result = run_benchmark(problems=['P000'], optimizers=['de'], seeds=[0, 1], budget=12,
                output=self.root/'matrix', with_ioh=False, optimizer_options={'de': {'population': 8}})
        self.assertEqual(result['status'], 'completed')
        self.assertEqual([run['attempts'] for run in result['runs']], [12, 12])
        designs = [[row['x'] for row in self.rows(f'matrix/P000/de/seed-{seed}')] for seed in (0, 1)]
        self.assertNotEqual(*designs)

    def test_reference_launcher_executes_de_and_keeps_default_pso(self):
        from flowfield.problems.level2_medium_parametric.p002 import PEMConfig, P002Problem
        from flowfield.problems.level2_medium_parametric.p002.config import scalar_objective
        from flowfield.runtime import Runtime
        script = Path(__file__).resolve().parents[1]/'scripts/run_pso_from_reference.py'
        spec = importlib.util.spec_from_file_location('reference_launcher_test', script)
        launcher = importlib.util.module_from_spec(spec)
        with patch.object(sys, 'path', list(sys.path)):
            spec.loader.exec_module(launcher)
        def synthetic_evaluate(geometry, config, output_root, runtime):
            pressure = 100.+sum(value*value for value in geometry['normalized_design'])
            return dict(status='ok', objective=scalar_objective(2., pressure, config),
                        objectives={'voltage_V': 2., 'pressure_sum_Pa': pressure}, constraints={},
                        case_directory=None, runtime={'backend': 'synthetic-test'},
                        metrics={'synthetic_test_only': True})
        reference = P002Problem(config=PEMConfig(mesh='medium', scalarization='pressure_sum_pa'))
        source = self.root/'reference/experiment.json'
        with patch('flowfield.problems.level2_medium_parametric.p002.evaluation.evaluate', side_effect=synthetic_evaluate), \
                patch.object(Runtime, 'resolve', return_value={'backend': 'synthetic-test'}), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            optimize(reference, optimizer='random', output=source.parent, budget=10, seed=7,
                     initial=[.35]*7, failure_penalty=1e6, with_ioh=False)
            source_bytes = source.read_bytes()
            arguments = ['--problem', 'P002', '--reference-template', str(source),
                         '--population', '8', '--backend', 'native']
            self.assertEqual(launcher.main(arguments+['--optimizer', 'de', '--seeds', '42', '43',
                '--output-template', str(self.root/'de-seed-{seed}')]), 0)
            self.assertEqual(launcher.main(arguments+['--seeds', '42',
                '--output-template', str(self.root/'default-seed-{seed}')]), 0)
        saved = json.loads(source_bytes)
        self.assertEqual(source.read_bytes(), source_bytes)
        for folder, method, seed in (('de-seed-42', 'de', 42), ('de-seed-43', 'de', 43),
                                      ('default-seed-42', 'pso', 42)):
            with self.subTest(method=method, seed=seed):
                manifest = json.loads((self.root/folder/'experiment.json').read_text())
                self.assertEqual((manifest['optimizer'], manifest['seed'], manifest['population']), (method, seed, 8))
                for key in ('config', 'budget', 'initial_design', 'failure_penalty', 'ioh_enabled'):
                    self.assertEqual(manifest[key], saved[key])
                self.assertEqual(len(self.rows(folder)), 10)
                self.assertEqual(self.rows(folder)[0]['x'], [.35]*7)

    def test_p002_mapping_and_scalarization_resume_with_explicitly_synthetic_cfd(self):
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
        with patch('flowfield.problems.level2_medium_parametric.p002.evaluation.evaluate', side_effect=synthetic_evaluate):
            self.run_problem('p002-resumed', resumed_problem, budget=6, population=8, seed=42)
            _, resumed = self.run_problem('p002-resumed', resumed_problem, resume=True,
                                          extend_budget=17, population=8, seed=42)
            _, expected = self.run_problem('p002-reference', reference_problem, budget=17, population=8, seed=42)
        self.assertEqual(calls[str(resumed_problem.output_root)], calls[str(reference_problem.output_root)])
        self.assertEqual(len(calls[str(resumed_problem.output_root)]), 17)
        self.assertEqual((resumed['new_attempts'], resumed['complete_generations']), (11, 2))
        self.assertEqual(resumed['best_objective'], expected['best_objective'])
        rows = self.rows('p002-resumed')
        self.assertEqual(rows[0]['x'], list(BASELINE_X))
        self.assertEqual(list(rows[0]['result']['metadata']['geometry']['dimensions_mm'].values()), [1.]*7)
        for row in rows:
            self.assertEqual(len(row['x']), 7)
            result = row['result']
            self.assertEqual(result['metadata']['geometry'], resumed_problem.decode(row['x']))
            self.assertTrue(result['metrics']['synthetic_test_only'])
            self.assertEqual(result['metadata']['scalarization'], 'total_power_w')
            self.assertAlmostEqual(row['objective'], 1.21*result['objectives']['voltage_V']
                                   + 2.5e-7*result['objectives']['pressure_sum_Pa'])

    def test_p011_requires_qualified_baseline_before_population_initialization(self):
        from flowfield.problems.level1_small_continuous.p011 import P011Problem
        problem = P011Problem(output_root=self.root/'synthetic-cases')
        with patch.object(problem, 'preflight'), patch.object(problem, 'evaluate_raw', return_value=dict(
                status='penalized', objective=1e6, metadata={'valid_cfd': False})) as evaluate:
            with self.assertRaisesRegex(SimulationError, 'baseline did not qualify'):
                self.run_problem('p011', problem, budget=8)
        evaluate.assert_called_once_with(problem.initial_design())
        self.assertEqual(len(self.rows('p011')), 1)

    @unittest.skipUnless(all(importlib.util.find_spec(name) for name in ('numpy', 'scipy')),
                         'optional synthetic repair dependencies unavailable')
    def test_optional_problem_repair_retains_evaluated_population_coordinates(self):
        from test_random_search import VolumeProblem
        problem = VolumeProblem()
        sampler = DifferentialEvolutionSampler(problem, seed=42, initial=problem.initial_design())
        sampler.initialize(problem.initial_design(), problem.evaluate_raw(problem.initial_design()))
        initial = sampler.ask()
        self.assertTrue(any(metadata['applied'] for metadata in sampler.batch_proposal_metadata))
        sampler.tell(initial, [problem.evaluate_raw(x) for x in initial])
        self.assertEqual([x for x, _ in sampler.population], [problem.initial_design()]+initial)
        trial = sampler.ask()
        for x in trial:
            self.assertLessEqual(problem.decode(x)['volume_fraction'], problem.config.volume_limit+1e-12)
        sampler.tell(trial, [dict(objective=-1.) for _ in trial])
        self.assertEqual([x for x, _ in sampler.population], trial)

    def test_unrepaired_sampler_has_no_optional_dependencies(self):
        code = '''
import sys
class BlockOptional:
    def find_spec(self, fullname, *args):
        if fullname.split('.')[0] in ('numpy', 'scipy', 'cma', 'sklearn', 'ioh', 'torch'):
            raise ImportError('Optional import blocked: '+fullname)
sys.meta_path.insert(0, BlockOptional())
from flowfield import P000Problem
from flowfield.optimization import DifferentialEvolutionSampler
p = P000Problem()
s = DifferentialEvolutionSampler(p, seed=0, initial=p.initial_design())
s.initialize(p.initial_design(), dict(objective=1.))
for size in (3,4,4):
    batch = s.ask()
    assert len(batch) == size
    s.tell(batch, [dict(objective=sum(v*v for v in row)) for row in batch])
'''
        child = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
        self.assertEqual(child.returncode, 0, child.stderr)


if __name__ == '__main__':
    unittest.main()
