"""Constrained evolution adapters through the shared execution interfaces.

Every evaluation is synthetic, including the test retaining P003's real mapping.
Algorithm-specific mathematical tests live beside the individual samplers.
"""
import contextlib
import copy
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from flowfield.optimization import main, optimize
from flowfield.optimization.registry import list_optimizers, resolve_optimizer, resolve_regime
from flowfield.optimization.state import ResumeError, validate_experiment
from flowfield.problem import FlowFieldProblem
from flowfield.runtime import SimulationError


METHODS = ('alcmaes', 'sres')
AL_AVAILABLE = importlib.util.find_spec('cma') is not None


class EvolutionConstraintProblem(FlowFieldProblem):
    requires_constraint_handling = True
    constraint_names = ('limit', 'floor')
    constrained_objective = 'unpenalized synthetic squared distance'

    def __init__(self, *, all_infeasible=False, failures=False):
        super().__init__('ConstrainedEvolutionTest', 2, [-2., 1.], [4., 5.])
        self.calls = []
        self.all_infeasible, self.failures = all_infeasible, failures

    def initial_design(self):
        return [2.8, 3.]

    def decode(self, x):
        return self.validate_design(x)

    def evaluate_raw(self, x):
        self.calls.append(list(x))
        index = len(self.calls)
        if self.failures and index == 2:
            # A failed solve can supply a real partial constraint observation.
            return dict(status='failed', objective=-1e20, constraints={'limit': -.1},
                        metadata={'valid_cfd': False})
        if self.failures and index == 3:
            raise SimulationError('Synthetic failed solve without constraint observations')
        if self.failures and index == 4:
            return dict(status='ok', objective=-1e20,
                        constraints={'limit': -.1, 'floor': -.1}, metadata={'valid_cfd': False})
        a, b = (x[0]+2)/6, (x[1]-1)/4
        return dict(status='ok', objective=(a-.2)**2+(b-.3)**2,
                    objectives={'unrelated_named_metric': -1e20},
                    constraints={'limit': a+.1 if self.all_infeasible else a-.6, 'floor': .1-b},
                    metadata={'valid_cfd': True, 'synthetic_test_only': True})


class ConstrainedEvolutionPlanningTests(unittest.TestCase):
    def test_discovery_and_sres_execution_need_no_optional_dependencies(self):
        source = str(Path(__file__).resolve().parents[1]/'src')
        code = '''
import sys, tempfile
sys.path.insert(0, sys.argv[1])
from flowfield.optimization import list_optimizers, optimize
from flowfield.problem import FlowFieldProblem
assert {'alcmaes', 'sres'} <= set(list_optimizers())
assert not {'cma', 'numpy', 'scipy', 'torch', 'botorch'} & set(sys.modules)
class Problem(FlowFieldProblem):
    requires_constraint_handling = True
    constraint_names = ('limit',)
    def __init__(self):
        super().__init__('StdlibSRESTest', 1, [0.], [1.])
        self.calls = 0
    def decode(self, x):
        return self.validate_design(x)
    def evaluate_raw(self, x):
        self.calls += 1
        return dict(status='ok', objective=x[0]**2, constraints={'limit': x[0]-.6})
with tempfile.TemporaryDirectory() as output:
    problem = Problem()
    result = optimize(problem, optimizer='sres', budget=9, seed=0, output=output+'/run', with_ioh=False)
    assert problem.calls == result['attempts'] == 9
assert not {'cma', 'numpy', 'scipy', 'torch', 'botorch'} & set(sys.modules)
'''
        child = subprocess.run([sys.executable, '-S', '-c', code, source], capture_output=True, text=True)
        self.assertEqual(child.returncode, 0, child.stderr)

    def test_registry_and_both_cli_plans_accept_p003_without_evaluation(self):
        from flowfield import P003Problem
        from flowfield.benchmarking.runner import main as benchmark_main
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(P003Problem, 'preflight', side_effect=AssertionError('No CFD')), \
                patch.object(P003Problem, 'evaluate_raw', side_effect=AssertionError('No evaluation')):
            for method in METHODS:
                with self.subTest(method=method):
                    self.assertIn(method, list_optimizers())
                    self.assertEqual(resolve_optimizer(P003Problem(), method), method)
                    with self.assertRaises(ValueError):
                        resolve_regime(method, 'multi')
                    discrete = EvolutionConstraintProblem()
                    discrete.variable_type = 'integer'
                    with self.assertRaises(ValueError):
                        resolve_optimizer(discrete, method)
                    unconstrained = EvolutionConstraintProblem()
                    unconstrained.constraint_names = ()
                    with self.assertRaises(ValueError):
                        resolve_optimizer(unconstrained, method)
                    stream = io.StringIO()
                    with contextlib.redirect_stdout(stream):
                        self.assertEqual(main(['--problem', 'P003', '--optimizer', method,
                            '--population', '8', '--sigma', '.23', '--budget', '11',
                            '--output', tmp+'/plan', '--dry-run']), 0)
                    entry = json.loads(stream.getvalue())['problems'][0]
                    self.assertEqual(entry['dimension'], 2145)
                    self.assertEqual(entry['population'], 8)
                    self.assertEqual(entry['sigma_normalized'], .23)
                    self.assertTrue(entry['optimizer_settings'])
                    if method == 'alcmaes':
                        self.assertTrue(entry['optimizer_settings']['diagonal'])
                        self.assertEqual(entry['optimizer_settings']['algorithm_label'], 'Sep-AL-CMA-ES')
            stream = io.StringIO()
            with contextlib.redirect_stdout(stream):
                self.assertEqual(benchmark_main(['--problem', 'P003', '--optimizers', *METHODS,
                    '--seeds', '42', '43', '--budget', '11', '--population', '8', '--sigma', '.23',
                    '--output', tmp+'/matrix', '--dry-run']), 0)
            plan = json.loads(stream.getvalue())
            self.assertEqual((plan['run_count'], plan['maximum_attempts']), (4, 44))
            for method in METHODS:
                self.assertEqual(plan['optimizer_options'][method]['population'], 8)
                self.assertEqual(plan['optimizer_options'][method]['sigma'], .23)
            self.assertEqual(list(Path(tmp).iterdir()), [])


class ConstrainedEvolutionExecutionTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def methods(self):
        return METHODS if AL_AVAILABLE else ('sres',)

    def run_problem(self, problem, name, method, **options):
        return optimize(problem, optimizer=method, output=self.root/name,
                        **(dict(budget=11, seed=0, population=4, sigma=.23, with_ioh=False) | options))

    def rows(self, name):
        return [json.loads(line) for line in (self.root/name/'evaluations.jsonl').read_text().splitlines()]

    def assert_feasible_best(self, summary, rows):
        feasible = [row for row in rows if row['valid'] and row['feasible']]
        best = min(feasible, key=lambda row: row['objective']) if feasible else None
        self.assertEqual(summary['best_objective'], best['objective'] if best else None)
        self.assertEqual(summary['best_design'], best['x'] if best else None)
        self.assertEqual(summary['best_policy'], 'valid feasible evaluations only')

    def test_strict_budget_and_distinct_baseline_population_accounting(self):
        for method in self.methods():
            for budget in (1, 2, 4, 5, 6, 9):
                with self.subTest(method=method, budget=budget):
                    name = f'{method}-{budget}'
                    problem = EvolutionConstraintProblem()
                    summary = self.run_problem(problem, name, method, budget=budget)
                    rows = self.rows(name)
                    self.assertEqual((len(problem.calls), len(rows), summary['attempts']), (budget,)*3)
                    completed, partial = divmod(budget-1, 4)
                    if method == 'sres' and budget >= 4:
                        completed, partial = 1+(budget-4)//4, (budget-4)%4
                    self.assertEqual(summary['complete_generations'], completed)
                    self.assertEqual(summary['partial_generation_evaluations'], partial)
                    self.assertEqual(rows[0]['phase'], 'baseline')
                    self.assertEqual(summary['stop_reason'], 'evaluation_budget')
                    self.assertEqual(problem.calls, [row['x'] for row in rows])
                    self.assert_feasible_best(summary, rows)

    def test_partial_initial_and_later_generations_resume_and_extend_without_repeating_evaluations(self):
        for method in self.methods():
            reference = EvolutionConstraintProblem()
            expected = self.run_problem(reference, method+'-reference', method)
            for stop in (2, 6):
                with self.subTest(method=method, stop=stop):
                    name = f'{method}-resume-{stop}'
                    before, after = EvolutionConstraintProblem(), EvolutionConstraintProblem()
                    def progress(problem, index, budget, status):
                        if index == stop and status == 'ok':
                            raise KeyboardInterrupt()
                    with self.assertRaises(KeyboardInterrupt):
                        self.run_problem(before, name, method, progress=progress)
                    prefix = (self.root/name/'evaluations.jsonl').read_bytes()
                    summary = self.run_problem(after, name, method, resume=True)
                    self.assertEqual(before.calls+after.calls, reference.calls)
                    self.assertEqual(summary['new_attempts'], 11-stop)
                    self.assertEqual(summary['best_objective'], expected['best_objective'])
                    self.assertTrue((self.root/name/'evaluations.jsonl').read_bytes().startswith(prefix))
                    before, after = EvolutionConstraintProblem(), EvolutionConstraintProblem()
                    name += '-extend'
                    self.run_problem(before, name, method, budget=stop)
                    self.run_problem(after, name, method, resume=True, extend_budget=11)
                    self.assertEqual(before.calls+after.calls, reference.calls)

    @unittest.skipUnless(AL_AVAILABLE, 'optional pycma unavailable')
    def test_constant_objective_al_initialization_replays_without_changing_raw_observations(self):
        class ConstantObjective(EvolutionConstraintProblem):
            def evaluate_raw(self, x):
                result = super().evaluate_raw(x)
                result['objective'] = 7.
                return result
        before, after, reference = ConstantObjective(), ConstantObjective(), ConstantObjective()
        with contextlib.redirect_stderr(io.StringIO()):
            first = self.run_problem(before, 'constant', 'alcmaes', budget=6)
            resumed = self.run_problem(after, 'constant', 'alcmaes', resume=True, extend_budget=11)
            expected = self.run_problem(reference, 'constant-reference', 'alcmaes')
        self.assertGreater(first['alcmaes_constant_objective_initializations'], 0)
        self.assertEqual(before.calls+after.calls, reference.calls)
        self.assertEqual(resumed['best_objective'], expected['best_objective'])
        self.assertEqual(resumed['alcmaes_constant_objective_initializations'],
                         expected['alcmaes_constant_objective_initializations'])
        rows = self.rows('constant')
        self.assertTrue(all(row['objective'] == 7. for row in rows))
        self.assert_feasible_best(resumed, rows)

    def test_problem_repair_hooks_are_unused_and_manifest_reports_actual_policy(self):
        for method in self.methods():
            with self.subTest(method=method):
                problem = EvolutionConstraintProblem()
                problem.candidate_repair = {'method': 'unrequested synthetic repair'}
                problem.repair_before_evaluation = True
                problem.repair_candidates = lambda *a, **k: self.fail('Constrained ES must evaluate its own proposals')
                self.run_problem(problem, method, method, budget=6)
                manifest = json.loads((self.root/method/'experiment.json').read_text())
                self.assertEqual(manifest['candidate_repair_policy'], 'none')
                self.assertIsNone(manifest['optimizer_settings']['candidate_repair'])
                self.assertEqual(problem.calls, [row['x'] for row in self.rows(method)])

    def test_failed_objectives_and_partial_constraints_never_create_a_feasible_incumbent(self):
        for method in self.methods():
            with self.subTest(method=method):
                problem = EvolutionConstraintProblem(all_infeasible=True, failures=True)
                summary = self.run_problem(problem, method, method, failure_penalty=1e-20)
                rows = self.rows(method)
                self.assertEqual(summary['failed_evaluations'], 3)
                self.assertEqual(summary['successful_evaluations'], 8)
                self.assertEqual(summary['status'], 'completed_with_failures')
                self.assertEqual([row['evaluation'] for row in rows if not row['valid']], [2, 3, 4])
                self.assertEqual(rows[1]['result']['constraints'], {'limit': -.1})
                self.assertEqual(rows[2]['result']['constraints'], {})
                self.assert_feasible_best(summary, rows)
                self.assertFalse((self.root/method/'best.json').exists())

    def test_successful_missing_constraints_fail_before_valid_journaling(self):
        for method in self.methods():
            with self.subTest(method=method):
                problem = EvolutionConstraintProblem()
                baseline = problem.evaluate_raw(problem.initial_design())
                malformed = dict(status='ok', objective=-1e20, constraints={'limit': -.1})
                with patch.object(problem, 'evaluate_raw', side_effect=[baseline, malformed]) as evaluate, \
                        self.assertRaises(ValueError):
                    self.run_problem(problem, method, method, failure_penalty=1e6)
                self.assertEqual(evaluate.call_count, 2)
                summary = json.loads((self.root/method/'summary.json').read_text())
                self.assertEqual((summary['attempts'], summary['successful_evaluations'],
                                  summary['failed_evaluations']), (2, 1, 1))
                row = self.rows(method)[-1]
                self.assertFalse(row['valid'])
                self.assertIsNone(row['objective'])

    def test_resume_pins_population_sigma_settings_revision_and_relevant_dependency_versions(self):
        for method in self.methods():
            self.run_problem(EvolutionConstraintProblem(), method, method, budget=2)
            saved = json.loads((self.root/method/'experiment.json').read_text())
            self.assertEqual(saved['population'], 4)
            self.assertEqual(saved['sigma_normalized'], .23)
            self.assertEqual(saved['optimization_mode'], 'constrained')
            self.assertEqual(saved['constraint_names'], ['limit', 'floor'])
            for key, value in (('population', 8), ('sigma_normalized', .1),
                               ('optimizer_revision', 'changed'), ('optimizer_settings', {})):
                changed = copy.deepcopy(saved)
                changed[key] = value
                with self.subTest(method=method, key=key), self.assertRaisesRegex(ResumeError, key):
                    validate_experiment(saved, changed)
            for key in ('python', 'cma', 'numpy', 'scipy') if method == 'alcmaes' else ('python',):
                changed = copy.deepcopy(saved)
                changed['versions'][key] = 'changed'
                with self.subTest(method=method, version=key), self.assertRaisesRegex(ResumeError, key):
                    validate_experiment(saved, changed)

    def test_cli_resume_restores_nondefault_population_sigma_and_method(self):
        for method in self.methods():
            with self.subTest(method=method):
                before, after = EvolutionConstraintProblem(), EvolutionConstraintProblem()
                before.name = after.name = 'P000'
                output = self.root/method
                with patch('flowfield.optimization.cli._make_problem', return_value=before), \
                        contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    self.assertEqual(main(['--problem', 'P000', '--optimizer', method, '--budget', '6',
                        '--seed', '0', '--population', '8', '--sigma', '.23', '--output', str(output)]), 0)
                with patch('flowfield.optimization.cli._make_problem', return_value=after), \
                        contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    self.assertEqual(main(['--resume', '--extend-budget', '19', '--output', str(output)]), 0)
                reference = EvolutionConstraintProblem()
                self.run_problem(reference, method+'-reference', method, population=8, budget=19)
                self.assertEqual(before.calls+after.calls, reference.calls)
                saved = json.loads((output/'P000/experiment.json').read_text())
                self.assertEqual((saved['optimizer'], saved['population'], saved['sigma_normalized']),
                                 (method, 8, .23))

    def test_benchmark_executes_seed_matrix_and_uses_constraints_without_problem_requirement_flag(self):
        from flowfield.benchmarking import run_benchmark
        def problem_factory(*args, **kwargs):
            problem = EvolutionConstraintProblem()
            problem.requires_constraint_handling = False
            return problem
        methods = self.methods()
        with patch('flowfield.benchmarking.planning.create_problem', side_effect=problem_factory), \
                patch('flowfield.benchmarking.runner.create_problem', side_effect=problem_factory):
            result = run_benchmark(problems=['P000'], optimizers=methods, seeds=[0, 1], budget=11,
                output=self.root/'matrix', with_ioh=False, regime='single',
                optimizer_options={method: dict(population=8, sigma=.23) for method in methods})
        self.assertEqual(result['status'], 'completed')
        self.assertEqual([run['attempts'] for run in result['runs']], [11]*(2*len(methods)))
        for method in methods:
            designs = []
            for seed in (0, 1):
                name = f'matrix/P000/{method}/seed-{seed}'
                manifest = json.loads((self.root/name/'experiment.json').read_text())
                summary = json.loads((self.root/name/'summary.json').read_text())
                rows = self.rows(name)
                self.assertEqual((manifest['population'], manifest['sigma_normalized']), (8, .23))
                self.assertEqual(manifest['optimization_mode'], 'constrained')
                self.assertFalse(manifest['constraint_handling_required'])
                self.assert_feasible_best(summary, rows)
                designs.append([row['x'] for row in rows])
            self.assertNotEqual(*designs)

    @unittest.skipUnless(importlib.util.find_spec('ioh'), 'optional native IOH unavailable')
    def test_native_ioh_preserves_raw_objectives_and_submitted_positions_across_extension(self):
        for method in self.methods():
            with self.subTest(method=method):
                before, after = EvolutionConstraintProblem(), EvolutionConstraintProblem()
                first = self.run_problem(before, method, method, budget=6, with_ioh=True)
                original_ioh = Path(first['ioh_directory'])
                original_files = {path: path.read_bytes() for path in original_ioh.rglob('*') if path.is_file()}
                summary = self.run_problem(after, method, method, resume=True, extend_budget=11, with_ioh=True)
                self.assertEqual((len(before.calls), len(after.calls), summary['new_attempts']), (6, 5, 5))
                self.assertEqual(original_files, {path: path.read_bytes() for path in original_files})
                rows = self.rows(method)
                self.assertTrue(any(row['valid'] and not row['feasible'] for row in rows))
                lines = next(Path(summary['ioh_directory']).rglob('*.dat')).read_text().splitlines()
                self.assertEqual(lines[0].split(), ['evaluations', 'raw_y', 'x0', 'x1'])
                trace = [list(map(float, line.split())) for line in lines[1:] if line.strip()]
                self.assertEqual([int(line[0]) for line in trace], list(range(1, 12)))
                for actual, expected in zip(trace, rows):
                    self.assertAlmostEqual(actual[1], expected['objective'], delta=5.1e-11)
                    for coordinate, x in zip(actual[2:], expected['x']):
                        self.assertAlmostEqual(coordinate, x, delta=5.1e-7)
                metadata = json.loads(next(Path(summary['ioh_directory']).glob('IOHprofiler*.json')).read_text())
                self.assertIn('diagnostic', metadata['algorithm']['info'])
                self.assert_feasible_best(summary, rows)

    def test_p003_mapping_uses_raw_volume_inequality_without_repair(self):
        from flowfield import P003Problem, TopologyConfig
        for method in self.methods():
            with self.subTest(method=method):
                problem = P003Problem(config=TopologyConfig(design_nx=4, design_ny=4, filter_radius_m=.004))
                calls = []
                def synthetic_evaluate(geometry, config, output_root, runtime):
                    x = list(geometry['normalized_design'])
                    calls.append(x)
                    return dict(status='ok', objective=-sum(x)/len(x),
                        constraints={'channel_volume': geometry['volume_fraction']-config.volume_limit},
                        case_directory=None, runtime={'backend': 'synthetic-test'})
                with patch('flowfield.problems.level4_high_dimensional_topology.p003.evaluation.evaluate',
                           side_effect=synthetic_evaluate):
                    summary = self.run_problem(problem, method, method, budget=6)
                rows = self.rows(method)
                self.assertEqual(calls, [row['x'] for row in rows])
                self.assertTrue(any(row['result']['constraints']['channel_volume'] > 0 for row in rows))
                for row in rows:
                    self.assertEqual(len(row['x']), problem.dimension)
                    self.assertEqual(row['objective'], -sum(row['x'])/problem.dimension)
                    self.assertAlmostEqual(row['result']['constraints']['channel_volume'],
                        problem.decode(row['x'])['volume_fraction']-problem.config.volume_limit)
                self.assert_feasible_best(summary, rows)


if __name__ == '__main__':
    unittest.main()
