"""Native pycma AL handling, raw constraints, and strict-budget journal replay.

Every evaluation here is synthetic. No OpenFOAM/CFD process is launched.
"""
import contextlib
import copy
import importlib.util
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest
import warnings
from unittest.mock import patch

from flowfield.optimization.alcmaes import AugmentedLagrangianCMAESSampler, alcmaes_settings
from flowfield.problem import FlowFieldProblem
from flowfield.runtime import SimulationError


AVAILABLE = all(importlib.util.find_spec(name) for name in ('cma', 'numpy'))


class ALProblem(FlowFieldProblem):
    requires_constraint_handling = True
    constraint_names = ('limit',)
    constrained_objective = 'unpenalized squared distance'

    def __init__(self, dimension=2, *, multiple=False, nonlinear=False, failures=()):
        super().__init__('ALTest', dimension, [-2.]*dimension, [2.]*dimension)
        self.multiple, self.nonlinear = multiple, nonlinear
        self.failures, self.calls = failures, []
        if multiple:
            self.constraint_names = ('limit', 'floor')

    def decode(self, x):
        return self.validate_design(x)

    def evaluate_raw(self, x):
        self.calls.append(list(x))
        if len(self.calls) in self.failures:
            raise SimulationError('Synthetic failed evaluation')
        g = sum(v*v for v in x)-.25 if self.nonlinear else x[0]-.25
        constraints = dict(limit=g)
        if self.multiple:
            constraints['floor'] = .1-x[1]
        return dict(status='ok', objective=(x[0]-1.)**2+sum(v*v for v in x[1:]),
                    constraints=constraints, metadata=dict(valid_cfd=True))


class ALPlanningTests(unittest.TestCase):
    def test_settings_validate_and_remain_dependency_lazy(self):
        self.assertEqual(alcmaes_settings(ALProblem())['algorithm_label'], 'AL-CMA-ES')
        self.assertEqual(alcmaes_settings(ALProblem(2145))['algorithm_label'], 'Sep-AL-CMA-ES')
        self.assertFalse(alcmaes_settings(ALProblem(100))['diagonal'])
        self.assertTrue(alcmaes_settings(ALProblem(101))['diagonal'])
        for options in (dict(population=3), dict(population=True), dict(sigma=0.), dict(sigma=.6),
                        dict(sigma=math.inf), dict(sigma=True)):
            with self.subTest(options=options), self.assertRaises(ValueError):
                alcmaes_settings(ALProblem(), **options)
        child = subprocess.run([sys.executable, '-c', '''
import sys
from flowfield.optimization.alcmaes import AugmentedLagrangianCMAESSampler
assert 'cma' not in sys.modules
assert 'numpy' not in sys.modules
'''], capture_output=True, text=True)
        self.assertEqual(child.returncode, 0, child.stderr)


@unittest.skipUnless(AVAILABLE, 'AL-CMA-ES optional dependencies unavailable')
class ALSamplerTests(unittest.TestCase):
    def make_sampler(self, problem=None, **options):
        problem = problem or ALProblem()
        sampler = AugmentedLagrangianCMAESSampler(problem, initial=problem.initial_design(),
            **(dict(seed=42, population=8, sigma=.2) | options))
        sampler.initialize(problem.initial_design(), problem.evaluate_raw(problem.initial_design()))
        return problem, sampler

    def test_native_frozen_al_ranking_and_evaluated_best_update(self):
        import numpy as np
        from cma.constraints_handler import AugmentedLagrangian
        problem, sampler = self.make_sampler(ALProblem(multiple=True), population=4)
        self.assertIsInstance(sampler.al, AugmentedLagrangian)
        sampler.al.set_m(2)
        sampler.al.lam[:] = [2., 3.]
        sampler.al.mu[:] = [4., 2.]
        sampler.al._initialized[:] = True
        sampler.al.stall_update = True
        batch = sampler.ask()
        observations = [(3., [-2., .1]), (1., [.8, -.2]), (2., [-.1, -.1]), (0., [.9, .8])]
        results = [dict(objective=f, constraints=dict(zip(problem.constraint_names, g))) for f, g in observations]
        expected = [f+sum(lam*max(v, -lam/mu)+.5*mu*max(v, -lam/mu)**2
                          for v, lam, mu in zip(g, [2., 3.], [4., 2.])) for f, g in observations]
        with patch.object(sampler.al, 'update', wraps=sampler.al.update) as update, \
             patch.object(problem, 'evaluate_raw', side_effect=AssertionError('No hidden evaluation')):
            sampler.tell(batch, results)
        np.testing.assert_allclose(sampler.last_augmented_values, expected)
        self.assertEqual(sampler.last_representative, min(range(4), key=expected.__getitem__))
        update.assert_called_once_with(*observations[sampler.last_representative])
        self.assertEqual(np.argsort(sampler.last_cma_fitness).tolist(), np.argsort(expected).tolist())
        self.assertEqual(sampler.best_feasible['objective'], 2.)  # Baseline violates the floor constraint.

    def test_first_native_coefficient_calibration_includes_baseline_only_once(self):
        problem, sampler = self.make_sampler(population=4)
        baseline = problem.evaluate_raw(problem.initial_design())
        with patch.object(sampler.al, 'set_coefficients', wraps=sampler.al.set_coefficients) as setup:
            for generation in range(2):
                batch = sampler.ask()
                results = [problem.evaluate_raw(x) for x in batch]
                sampler.tell(batch, results)
                objectives, constraints = setup.call_args.args
                self.assertEqual(len(objectives), 5 if generation == 0 else 4)
                if generation == 0:
                    self.assertEqual(objectives[0], baseline['objective'])
                    self.assertEqual(constraints[0], [baseline['constraints']['limit']])
        self.assertEqual(sampler.al_updates, 2)

    def test_linear_constraint_converges_to_feasible_boundary(self):
        problem, sampler = self.make_sampler()
        for _ in range(100):
            batch = sampler.ask()
            if not batch:
                break
            sampler.tell(batch, [problem.evaluate_raw(x) for x in batch])
        self.assertIsNotNone(sampler.best_feasible)
        self.assertLess(sampler.best_feasible['objective'], .564)
        self.assertLessEqual(sampler.best_feasible['constraints']['limit'], 1e-12)
        self.assertGreater(sampler.best_feasible['x'][0], .248)

    def test_multiple_and_nonlinear_constraints_use_raw_observations(self):
        for problem, optimum in ((ALProblem(multiple=True), .5725), (ALProblem(nonlinear=True), .25)):
            with self.subTest(problem=problem.multiple):
                _, sampler = self.make_sampler(problem)
                with patch.object(problem, 'repair_candidate', create=True,
                                  side_effect=AssertionError('No candidate repair')):
                    for _ in range(120):
                        batch = sampler.ask()
                        if not batch:
                            break
                        sampler.tell(batch, [problem.evaluate_raw(x) for x in batch])
                self.assertIsNotNone(sampler.best_feasible)
                self.assertLess(sampler.best_feasible['objective'], optimum+.008)
                self.assertTrue(all(g <= 1e-12 for g in sampler.best_feasible['constraints'].values()))
                self.assertEqual(len(sampler.al.lam), len(problem.constraint_names))

    def test_constant_physical_objective_initializes_constraints_and_finds_feasibility(self):
        class ConstantProblem(ALProblem):
            def initial_design(self):
                return [.9, 0.]
            def evaluate_raw(self, x):
                result = super().evaluate_raw(x)
                result['objective'] = 7.
                return result
        problem, sampler = self.make_sampler(ConstantProblem())
        self.assertIsNone(sampler.best_feasible)
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', message=r'iqr\(f\), iqr\(G\)')
            for _ in range(35):
                batch = sampler.ask()
                if not batch:
                    break
                results = [problem.evaluate_raw(x) for x in batch]
                self.assertTrue(all(result['objective'] == 7. for result in results))
                sampler.tell(batch, results)
        self.assertEqual(sampler.constant_objective_initializations, 1)
        self.assertGreater(sampler.al.mu[0], 0.)
        self.assertIsNotNone(sampler.best_feasible)
        self.assertEqual(sampler.best_feasible['objective'], 7.)
        self.assertLessEqual(sampler.best_feasible['constraints']['limit'], 1e-12)
        self.assertEqual(sampler.es.opts['tolstagnation'], 0)
        self.assertEqual(sampler.es.opts['tolfunrel'], 0)

    def test_constant_objective_all_feasible_then_violated_initializes_only_when_needed(self):
        problem = ALProblem(multiple=True)
        sampler = AugmentedLagrangianCMAESSampler(problem, seed=2, initial=problem.initial_design())
        sampler.initialize(problem.initial_design(), dict(objective=4., constraints={'limit': -.1, 'floor': -.2}))
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', message=r'iqr\(f\), iqr\(G\)')
            batch = sampler.ask()
            sampler.tell(batch, [dict(objective=4., constraints={'limit': -.1*(i+1), 'floor': -.1})
                                 for i in range(4)])
            self.assertEqual(sampler.constant_objective_initializations, 0)
            self.assertTrue(all(value == 0. for value in sampler.al.mu))
            batch = sampler.ask()
            sampler.tell(batch, [dict(objective=4., constraints={'limit': .1*(i+1), 'floor': -.1})
                                 for i in range(4)])
            self.assertEqual(sampler.constant_objective_initializations, 1)
            self.assertGreater(sampler.al.mu[0], 0.)
            self.assertEqual(sampler.al.mu[1], 0.)
            original_mu, original_lam = sampler.al.mu[0], sampler.al.lam[0]
            # The narrow initialization hook never replaces adaptive values.
            sampler._initialize_constant_objective([(4., [.5, .2]), (4., [.6, .3])])
            self.assertEqual((sampler.al.mu[0], sampler.al.lam[0]), (original_mu, original_lam))
            self.assertGreater(sampler.al.mu[1], 0.)
            self.assertEqual(sampler.constant_objective_initializations, 2)

    def test_failed_objectives_and_known_constraints_never_initialize_or_update_al(self):
        problem, sampler = self.make_sampler(population=4)
        batch = sampler.ask()
        valid = problem.evaluate_raw(batch[0])
        failed = dict(status='penalized', objective=-1e300, constraints={'limit': -999.},
                      metadata=dict(valid_cfd=False))
        with patch.object(sampler.al, 'set_coefficients', wraps=sampler.al.set_coefficients) as setup, \
             patch.object(sampler.al, 'update', wraps=sampler.al.update) as update:
            sampler.tell(batch, [valid, failed, failed, failed])
        self.assertEqual(setup.call_args.args[0], [1., valid['objective']])
        self.assertEqual(update.call_args.args, (valid['objective'], [valid['constraints']['limit']]))
        self.assertEqual(sampler.last_cma_fitness, [0., 1., 1., 1.])
        self.assertEqual(sampler.valid_observations, 2)
        previous = sampler.al_updates
        for _ in range(3):
            batch = sampler.ask()
            with patch.object(sampler.al, 'update', side_effect=AssertionError('No fabricated outputs')), \
                 patch.object(sampler.al, 'set_coefficients', side_effect=AssertionError('No fabricated outputs')):
                sampler.tell(batch, [failed]*4)
        self.assertEqual(sampler.al_updates, previous)
        self.assertEqual(sampler.attempts, 17)
        self.assertTrue(all(math.isfinite(value) for value in sampler.last_cma_fitness))

    def test_malformed_feedback_is_atomic_and_pending_batch_is_strict(self):
        problem, sampler = self.make_sampler(population=4)
        batch = sampler.ask()
        results = [problem.evaluate_raw(x) for x in batch]
        before = copy.deepcopy(sampler.diagnostics)
        calls, countiter = sampler.al.count_calls, sampler.es.countiter
        malformed = [dict(objective=math.nan, constraints={'limit': 1.}),
            dict(objective=True, constraints={'limit': 1.}),
            dict(objective=1., constraints={}), dict(objective=1., constraints={'other': 1.}),
            dict(objective=1., constraints={'limit': math.inf}),
            dict(objective=1., constraints={'limit': -1.}, feasible=False)]
        for bad in malformed:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                sampler.tell(batch, results[:-1]+[bad])
            self.assertEqual(sampler.diagnostics, before)
            self.assertEqual((sampler.al.count_calls, sampler.es.countiter), (calls, countiter))
        with self.assertRaises(RuntimeError):
            sampler.ask()
        with self.assertRaises(ValueError):
            sampler.tell(list(reversed(batch)), results)
        sampler.tell(batch, results)
        with self.assertRaises(ValueError):
            sampler.tell(batch, results)

    def test_private_rng_determinism_and_no_pycma_output_files(self):
        import numpy as np
        # Import cma before entering the output-free directory: optional library
        # import itself may populate its matplotlib font cache outside the run.
        import cma
        python_state, numpy_state = random.getstate(), np.random.get_state()
        with tempfile.TemporaryDirectory() as tmp, contextlib.chdir(tmp):
            runs = []
            for seed in (0, 0, 1):
                problem, sampler = self.make_sampler(seed=seed, population=4)
                designs = []
                for _ in range(5):
                    batch = sampler.ask()
                    designs.extend(batch)
                    sampler.tell(batch, [problem.evaluate_raw(x) for x in batch])
                runs.append(designs)
            self.assertEqual(list(Path(tmp).iterdir()), [])
        self.assertEqual(runs[0], runs[1])
        self.assertNotEqual(runs[0], runs[2])
        self.assertEqual(random.getstate(), python_state)
        after = np.random.get_state()
        self.assertEqual(numpy_state[0], after[0])
        np.testing.assert_array_equal(numpy_state[1], after[1])
        self.assertEqual(numpy_state[2:], after[2:])

    def test_2145_dimensions_use_real_separable_cma_and_native_al(self):
        import numpy as np
        problem, sampler = self.make_sampler(ALProblem(2145), population=4)
        batch = sampler.ask()
        self.assertEqual(np.asarray(batch).shape, (4, 2145))
        self.assertTrue(sampler.es.opts['CMA_diagonal'])
        self.assertEqual(np.asarray(sampler.es.C).ndim, 0)
        sampler.tell(batch, [problem.evaluate_raw(x) for x in batch])
        self.assertEqual(sampler.es.countiter, 1)
        self.assertEqual(len(sampler.al.mu), 1)
        self.assertTrue(np.all(np.isfinite(sampler.al.mu)))
        self.assertEqual(sampler.settings['algorithm_label'], 'Sep-AL-CMA-ES')

    def test_p003_declared_nonlinear_constraint_accepts_unrepaired_designs_without_cfd(self):
        from flowfield import P003Problem
        problem = P003Problem()
        with patch.object(problem, 'evaluate_raw', side_effect=AssertionError('No CFD')), \
             patch.object(problem, 'preflight', side_effect=AssertionError('No CFD')):
            sampler = AugmentedLagrangianCMAESSampler(problem, seed=3, initial=problem.initial_design())
            self.assertIsNone(sampler.settings['candidate_repair'])
            sampler.initialize(problem.initial_design(), dict(objective=1., constraints={
                name: -.01 for name in problem.constraint_names}))
            batch = sampler.ask()
            sampler.tell(batch, [dict(objective=1.+index, constraints={
                name: .01*(index+1)**2 for name in problem.constraint_names}) for index in range(len(batch))])
            self.assertEqual(sampler.es.countiter, 1)


@unittest.skipUnless(AVAILABLE, 'AL-CMA-ES optional dependencies unavailable')
class ALIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def run_problem(self, name, problem=None, **options):
        from flowfield.optimization import optimize
        problem = problem or ALProblem()
        summary = optimize(problem, optimizer='alcmaes', output=self.root/name,
            **(dict(seed=0, population=4, sigma=.2, budget=14, with_ioh=False, failure_penalty=1e-20) | options))
        return problem, summary

    def test_budget_baseline_failures_partial_generations_and_raw_feasible_reporting(self):
        for budget in (1, 2, 5, 6, 9, 14):
            with self.subTest(budget=budget):
                problem, summary = self.run_problem(str(budget), ALProblem(failures=(3,)), budget=budget)
                rows = [json.loads(line) for line in (self.root/str(budget)/'evaluations.jsonl').read_text().splitlines()]
                self.assertEqual(len(rows), budget)
                self.assertEqual(len(problem.calls), budget)
                self.assertEqual(summary['complete_generations'], (budget-1)//4)
                self.assertEqual(summary['partial_generation_evaluations'], (budget-1)%4)
                self.assertEqual(rows[0]['phase'], 'baseline')
                feasible = [row['objective'] for row in rows if row['valid'] and row['feasible']]
                self.assertEqual(summary['best_objective'], min(feasible))
                self.assertEqual(summary['failed_evaluations'], int(budget >= 3))

    def test_interruption_and_partial_budget_extension_replay_exactly(self):
        reference, expected = self.run_problem('reference')
        for stop in (1, 3, 5, 8):
            with self.subTest(stop=stop):
                name = str(stop)
                before, after = ALProblem(), ALProblem()
                def progress(problem, index, budget, status):
                    if index == stop and status == 'ok':
                        raise KeyboardInterrupt()
                with self.assertRaises(KeyboardInterrupt):
                    self.run_problem(name, before, progress=progress)
                prefix = (self.root/name/'evaluations.jsonl').read_bytes()
                _, resumed = self.run_problem(name, after, resume=True)
                self.assertEqual(before.calls+after.calls, reference.calls)
                self.assertTrue((self.root/name/'evaluations.jsonl').read_bytes().startswith(prefix))
                self.assertEqual(resumed['best_objective'], expected['best_objective'])
        before, _ = self.run_problem('extended', budget=3)
        after, summary = self.run_problem('extended', resume=True, extend_budget=14)
        self.assertEqual(before.calls+after.calls, reference.calls)
        self.assertEqual(summary['best_objective'], expected['best_objective'])

    def test_constant_objective_fallback_replays_and_keeps_raw_journal(self):
        class ConstantProblem(ALProblem):
            def initial_design(self):
                return [.9, 0.]
            def evaluate_raw(self, x):
                result = super().evaluate_raw(x)
                result['objective'] = 7.
                return result
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', message=r'iqr\(f\), iqr\(G\)')
            reference, expected = self.run_problem('constant-reference', ConstantProblem(), budget=33)
            before, _ = self.run_problem('constant-resume', ConstantProblem(), budget=7)
            after, resumed = self.run_problem('constant-resume', ConstantProblem(), resume=True, extend_budget=33)
        self.assertEqual(reference.calls, before.calls+after.calls)
        self.assertEqual(resumed['best_objective'], expected['best_objective'])
        self.assertEqual(resumed['alcmaes_constant_objective_initializations'], 1)
        rows = [json.loads(line) for line in (self.root/'constant-resume/evaluations.jsonl').read_text().splitlines()]
        self.assertTrue(all(row['objective'] == 7. for row in rows))


if __name__ == '__main__':
    unittest.main()
