"""FuRBO's inspector-defined regions and reproducible constrained execution.

Reference variant: https://botorch.org/docs/notebooks_community/furbo.
All objective evaluations here are synthetic; no CFD is launched.
"""
import contextlib
import copy
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from flowfield.optimization import FurBOSampler, main, optimize
from flowfield.optimization.constrained import constrained_settings
from flowfield.optimization.furbo import FuRBOState, rank_inspectors
from flowfield.optimization.registry import list_optimizers, resolve_optimizer, resolve_regime
from flowfield.optimization.state import ResumeError, validate_experiment
from flowfield.problem import FlowFieldProblem
from test_constrained import AVAILABLE, ConstrainedQuadratic, SMALL


class UnitConstrained(FlowFieldProblem):
    requires_constraint_handling = True
    constraint_names = ('limit',)
    def __init__(self, dimension):
        super().__init__('FuRBODimensionTest', dimension, [0.]*dimension, [1.]*dimension)
    def initial_design(self):
        return [.8]*self.dimension
    def decode(self, x):
        return self.validate_design(x)
    def evaluate_raw(self, x):
        return dict(status='ok', objective=sum((v-.2)**2 for v in x)/len(x),
                    constraints={'limit': sum(x)/len(x)-.6}, metadata={'synthetic_test_only': True})


class FuRBOStateTests(unittest.TestCase):
    def test_radius_uses_two_strict_successes_three_failures_and_feasibility_first_incumbent(self):
        state = FuRBOState(dimension=2, batch_size=2)
        self.assertEqual((state.radius, state.radius_min, state.radius_max), (1., 2.**-7, 1.))
        self.assertEqual((state.success_tolerance, state.failure_tolerance), (2, 3))
        state.observe([-100., 100.], [[2., -1.], [.5, -1.]], adapt=False)
        self.assertEqual(state.best_value, 100.)  # Raw summed violation determines the incumbent.
        self.assertEqual((state.successes, state.failures), (0, 0))
        state.radius = .25
        state.observe([50.], [[.4, -1.]])
        state.observe([1000.], [[0., -1.]])  # Reaching feasibility wins even with a larger objective.
        self.assertEqual((state.radius, state.best_value), (.5, 1000.))
        state.observe([999.99999], [[-.1, -1.]])
        state.observe([999.99998], [[-.1, -1.]])  # Strict improvement, without SCBO's relative threshold.
        self.assertEqual(state.radius, 1.)
        for _ in range(3):
            state.observe([-1e20], [[1., -1.]])
        self.assertEqual(state.radius, .5)
        self.assertEqual(state.best_value, 999.99998)
        state.radius = state.radius_min
        for _ in range(3):
            state.observe([], [])
        self.assertTrue(state.restart_required)


@unittest.skipUnless(AVAILABLE, 'optional constrained BoTorch dependencies unavailable')
class FuRBOInspectorTests(unittest.TestCase):
    def sampler(self, dimension=2):
        problem = UnitConstrained(dimension)
        return FurBOSampler(problem, seed=0, initial=problem.initial_design(), **SMALL)

    def test_ranking_normalizes_over_all_inspectors_and_handles_zero_scales_and_ties(self):
        import numpy as np
        # A large feasible negative slack changes the normalizer, as in the community notebook.
        objectives = [100., -1000., -2000., -3000.]
        constraints = [[-1000., -.1, 0.], [10., .1, 0.], [1., 1., 0.], [-1., 2., 0.]]
        np.testing.assert_array_equal(rank_inspectors(objectives, constraints), [0, 1, 2, 3])
        # Equal zero constraints remain feasible, and equal objective values retain input order.
        np.testing.assert_array_equal(rank_inspectors([3., 1., 1., 2.], [[0., 0.]]*4), [1, 2, 3, 0])
        # Max normalized violation differs from ranking by raw summed positive violations.
        np.testing.assert_array_equal(rank_inspectors([0., 0., 0.], [[100., .1], [1., 1.], [50., .6]]), [2, 0, 1])

    def test_inspectors_have_reference_uniform_radial_distance_and_bounded_corner_fallback(self):
        import numpy as np
        sampler = self.sampler()
        sampler.state.radius = .2
        center = np.array([.5, .5])
        points = sampler._inspectors(center, 4096)
        distances = np.linalg.norm(points-center, axis=1)
        self.assertTrue(np.all(distances <= .2+1e-12))
        self.assertAlmostEqual(float(np.mean(distances))/.2, .5, delta=.02)
        self.assertTrue(np.all((points >= 0.) & (points <= 1.)))
        for dimension in (1, 32):
            with self.subTest(dimension=dimension):
                sampler = self.sampler(dimension)
                sampler.state.radius = .4
                for corner in (np.zeros(dimension), np.ones(dimension)):
                    points = sampler._inspectors(corner, 32)
                    self.assertEqual(points.shape, (32, dimension))
                    self.assertTrue(np.all(np.isfinite(points)))
                    self.assertTrue(np.all((points >= 0.) & (points <= 1.)))
                    self.assertTrue(np.all(np.linalg.norm(points-corner, axis=1) <= .4+1e-12))
                    self.assertEqual(len(np.unique(points, axis=0)), 32)

    def test_posterior_inspectors_shift_and_reshape_region_and_widen_degenerate_axes(self):
        import numpy as np
        import torch
        sampler = self.sampler()
        points = np.array([[.2, .3], [.4, .31]]+[[.8+i*.001, .8] for i in range(18)])
        sampler.objective_model = SimpleNamespace(posterior=lambda x: SimpleNamespace(mean=-x[:, :1]))
        sampler.constraint_models = [SimpleNamespace(posterior=lambda x:
            SimpleNamespace(mean=x[:, :1]-.4-1e-12))]
        with patch.object(sampler, '_inspectors', return_value=points):
            low, high = sampler._inspector_bounds(np.array([.95, .95]))
        np.testing.assert_allclose(low, [.2, .3], atol=1e-12)
        np.testing.assert_allclose(high, [.4, .31], atol=1e-12)
        self.assertGreater((high[0]-low[0])/(high[1]-low[1]), 10.)
        self.assertTrue(np.all(high < .95))  # The incumbent need not lie inside the learned box.
        self.assertEqual(sampler.inspector_elite_count, 2)
        points[:, 1] = .3
        with patch.object(sampler, '_inspectors', return_value=points):
            low, high = sampler._inspector_bounds(np.array([.95, .95]))
        self.assertTrue(np.all(np.isfinite(low)) and np.all(np.isfinite(high)))
        self.assertTrue(np.all(high > low))
        self.assertTrue(np.all(low >= 0.) and np.all(high <= 1.))

    def test_sparse_candidates_stay_inside_shifted_region_when_incumbent_is_outside(self):
        import numpy as np
        sampler = self.sampler(64)
        sampler.initialize(sampler.initial, sampler.problem.evaluate_raw(sampler.initial))
        captured = []
        class CaptureSelection:
            def __init__(self, **options):
                self.options = options
            def __call__(self, points, *, num_samples):
                captured.append(points.detach().cpu().numpy())
                return points[:num_samples]
        low, high = np.full(64, .1), np.full(64, .2)
        with patch.object(sampler, '_inspector_bounds', return_value=(low, high)), \
                patch.dict(sampler.lib, {'ConstrainedMaxPosteriorSampling': CaptureSelection,
                                        'ModelListGP': lambda *models: models}):
            points = sampler._model_batch()
        self.assertEqual(points.shape, (2, 64))
        self.assertTrue(captured)
        self.assertTrue(np.all(captured[0] >= low) and np.all(captured[0] <= high))
        self.assertEqual(len(np.unique(captured[0], axis=0)), len(captured[0]))


class FurBOPlanningTests(unittest.TestCase):
    def test_registered_constrained_method_and_both_cli_plans(self):
        from flowfield import P003Problem
        from flowfield.benchmarking.runner import main as benchmark_main
        self.assertIn('furbo', list_optimizers())
        self.assertEqual(resolve_optimizer(P003Problem(), 'furbo'), 'furbo')
        with self.assertRaises(ValueError):
            resolve_regime('furbo', 'multi')
        settings = constrained_settings('furbo', initial_points=3, candidates=16, batch_size=2, mc_samples=16)
        self.assertEqual(settings['batch_size'], 2)
        self.assertIsNone(settings['candidate_repair'])
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(P003Problem, 'preflight', side_effect=AssertionError('No CFD')), \
                patch.object(P003Problem, 'evaluate_raw', side_effect=AssertionError('No evaluation')):
            stream = io.StringIO()
            with contextlib.redirect_stdout(stream):
                self.assertEqual(main(['--problem', 'P003', '--optimizer', 'furbo', '--budget', '6',
                    '--cbo-initial-points', '3', '--cbo-candidates', '16', '--cbo-batch-size', '2',
                    '--cbo-mc-samples', '16', '--output', tmp+'/plan', '--dry-run']), 0)
            entry = json.loads(stream.getvalue())['problems'][0]
            self.assertEqual(entry['dimension'], 2145)
            self.assertEqual(entry['optimizer_settings']['candidates'], 16)
            self.assertEqual(entry['optimizer_settings']['batch_size'], 2)
            stream = io.StringIO()
            with contextlib.redirect_stdout(stream):
                self.assertEqual(benchmark_main(['--problem', 'P003', '--optimizers', 'furbo',
                    '--seeds', '42', '43', '--budget', '6', '--cbo-initial-points', '3',
                    '--cbo-candidates', '16', '--cbo-batch-size', '2', '--cbo-mc-samples', '16',
                    '--output', tmp+'/matrix', '--dry-run']), 0)
            plan = json.loads(stream.getvalue())
            self.assertEqual(plan['run_count'], 2)
            self.assertEqual(plan['optimizer_options']['furbo']['cbo_batch_size'], 2)
            self.assertEqual(list(Path(tmp).iterdir()), [])


@unittest.skipUnless(AVAILABLE, 'optional constrained BoTorch dependencies unavailable')
class FurBOSamplerTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def sampler(self, problem=None, **options):
        problem = problem or ConstrainedQuadratic()
        return FurBOSampler(problem, seed=0, initial=problem.initial_design(), **(SMALL | options))

    def run_problem(self, problem, name, **options):
        return optimize(problem, optimizer='furbo', output=self.root/name,
                        **(dict(budget=6, seed=0, with_ioh=False) | SMALL | options))

    def rows(self, name):
        return [json.loads(line) for line in (self.root/name/'evaluations.jsonl').read_text().splitlines()]

    def test_real_gp_and_constrained_sampling_are_deterministic_and_preserve_global_rng(self):
        import numpy as np
        import torch
        from botorch.generation.sampling import ConstrainedMaxPosteriorSampling
        from botorch.models import SingleTaskGP
        problems = [ConstrainedQuadratic(named_scale=value) for value in (1., -1000.)]
        samplers = [self.sampler(problem) for problem in problems]
        numpy_state = np.random.get_state()
        torch_state = torch.random.get_rng_state().clone()
        threads = torch.get_num_threads()
        for sampler, problem in zip(samplers, problems):
            sampler.initialize(problem.initial_design(), problem.evaluate_raw(problem.initial_design()))
            for _ in range(3):
                batch = sampler.ask()
                self.assertEqual(len(batch), 2)
                for row in batch:
                    problem.validate_design(row)
                sampler.tell(batch, [problem.evaluate_raw(row) for row in batch])
            self.assertIsInstance(sampler.objective_model, SingleTaskGP)
            self.assertIsInstance(sampler.acquisition, ConstrainedMaxPosteriorSampling)
            self.assertEqual(len(set(map(tuple, problem.calls))), len(problem.calls))
        self.assertEqual(problems[0].calls, problems[1].calls)
        after = np.random.get_state()
        self.assertEqual(numpy_state[0], after[0])
        np.testing.assert_array_equal(numpy_state[1], after[1])
        self.assertEqual(numpy_state[2:], after[2:])
        self.assertTrue(torch.equal(torch_state, torch.random.get_rng_state()))
        self.assertEqual(torch.get_num_threads(), threads)

    def test_strict_budget_counts_initialization_and_partial_model_batches(self):
        for budget in (1, 2, 3, 4, 6):
            with self.subTest(budget=budget):
                problem = ConstrainedQuadratic()
                summary = self.run_problem(problem, str(budget), budget=budget)
                rows = self.rows(str(budget))
                self.assertEqual((len(problem.calls), len(rows), summary['attempts']), (budget,)*3)
                self.assertEqual(summary['complete_generations'], (budget-1)//2)
                self.assertEqual(summary['partial_generation_evaluations'], (budget-1)%2)
                self.assertEqual(summary['stop_reason'], 'evaluation_budget')
                feasible = [row['objective'] for row in rows if row['valid'] and row['feasible']]
                self.assertEqual(summary['best_objective'], min(feasible) if feasible else None)

    def test_interrupted_model_batch_and_budget_extension_replay_exactly(self):
        reference = ConstrainedQuadratic()
        expected = self.run_problem(reference, 'reference')
        before, after = ConstrainedQuadratic(), ConstrainedQuadratic()
        def progress(problem, index, budget, status):
            if index == 4 and status == 'ok':
                raise KeyboardInterrupt()
        with self.assertRaises(KeyboardInterrupt):
            self.run_problem(before, 'resume', progress=progress)
        prefix = (self.root/'resume/evaluations.jsonl').read_bytes()
        resumed = self.run_problem(after, 'resume', resume=True)
        self.assertEqual(before.calls+after.calls, reference.calls)
        self.assertEqual(resumed['new_attempts'], 2)
        self.assertEqual(resumed['best_objective'], expected['best_objective'])
        self.assertTrue((self.root/'resume/evaluations.jsonl').read_bytes().startswith(prefix))
        for budget in (2, 4):
            before, after = ConstrainedQuadratic(), ConstrainedQuadratic()
            name = 'extend-'+str(budget)
            self.run_problem(before, name, budget=budget)
            self.run_problem(after, name, resume=True, extend_budget=6)
            self.assertEqual(before.calls+after.calls, reference.calls)

    def test_failed_objectives_keep_known_constraints_and_do_not_create_feasible_best(self):
        sampler = self.sampler()
        sampler.initialize(sampler.initial, dict(status='penalized', objective=1e20,
            constraints={'limit': .25}, metadata={'valid_cfd': False}))
        self.assertEqual(len(sampler.x), 0)
        self.assertEqual(len(sampler.constraint_x['limit']), 1)
        self.assertEqual(len(sampler.constraint_x['floor']), 0)
        batch = sampler.ask()
        sampler.tell(batch, [sampler.problem.evaluate_raw(row) for row in batch])
        self.assertEqual(len(sampler.ask()), 2)  # Real GP fits with unequal observation counts.
        problem = ConstrainedQuadratic(failures=(1, 2), all_infeasible=True)
        problem.repair_before_evaluation = True
        problem.candidate_repair = {'constraint': 'limit'}
        problem.repair_candidates = lambda *a, **k: self.fail('FuRBO must not repair evaluated designs')
        summary = self.run_problem(problem, 'failures', failure_penalty=1e-20)
        self.assertEqual((len(problem.calls), summary['failed_evaluations']), (6, 2))
        self.assertIsNone(summary['best_objective'])
        self.assertFalse((self.root/'failures/best.json').exists())

    def test_cli_resume_restores_furbo_and_saved_settings_guard_replay(self):
        output = self.root/'cli'
        before, after = ConstrainedQuadratic(), ConstrainedQuadratic()
        before.name = after.name = 'P000'
        with patch('flowfield.optimization.cli._make_problem', return_value=before), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(main(['--problem', 'P000', '--optimizer', 'furbo', '--budget', '4', '--seed', '0',
                '--cbo-initial-points', '3', '--cbo-candidates', '16', '--cbo-batch-size', '2',
                '--cbo-mc-samples', '16', '--output', str(output)]), 0)
        with patch('flowfield.optimization.cli._make_problem', return_value=after), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(main(['--resume', '--extend-budget', '6', '--output', str(output)]), 0)
        reference = ConstrainedQuadratic()
        self.run_problem(reference, 'reference')
        self.assertEqual(before.calls+after.calls, reference.calls)
        saved = json.loads((output/'P000/experiment.json').read_text())
        self.assertEqual(saved['optimizer'], 'furbo')
        self.assertEqual(saved['optimizer_settings']['batch_size'], 2)
        changed = copy.deepcopy(saved)
        changed['optimizer_settings']['inspector_fraction'] = .75
        with self.assertRaisesRegex(ResumeError, 'optimizer_settings'):
            validate_experiment(saved, changed)
        changed = copy.deepcopy(saved)
        changed['versions']['botorch'] = 'different'
        with self.assertRaisesRegex(ResumeError, 'botorch'):
            validate_experiment(saved, changed)

    def test_restart_discards_local_models_and_preserves_attempt_history(self):
        sampler = self.sampler()
        problem = sampler.problem
        sampler.initialize(problem.initial_design(), problem.evaluate_raw(problem.initial_design()))
        with patch.object(sampler, '_fit', side_effect=AssertionError('No model fit during initialization')):
            initial = sampler.ask()
            sampler.tell(initial, [problem.evaluate_raw(row) for row in initial])
            seen = copy.deepcopy(sampler.seen)
            sampler.state.restart_required = True
            batch = sampler.ask()
            self.assertEqual(sampler.restarts, 1)
            self.assertEqual(sampler.seen, seen)
            self.assertEqual(sampler.x, [])
            self.assertEqual(sampler.state.radius, 1.)
            self.assertTrue(all(row not in problem.calls for row in batch))
            sampler.tell(batch, [problem.evaluate_raw(row) for row in batch])
            self.assertEqual((len(sampler.x), len(sampler.seen)), (2, 5))

    def test_real_2145_dimensional_model_batch_preserves_every_variable_without_cfd(self):
        import numpy as np
        from botorch.generation.sampling import ConstrainedMaxPosteriorSampling
        sampler = self.sampler(UnitConstrained(2145))
        problem = sampler.problem
        sampler.initialize(problem.initial_design(), problem.evaluate_raw(problem.initial_design()))
        initial = sampler.ask()
        sampler.tell(initial, [problem.evaluate_raw(row) for row in initial])
        batch = sampler.ask()
        self.assertEqual((len(batch), len(batch[0])), (2, 2145))
        for row in batch:
            problem.validate_design(row)
        self.assertIsInstance(sampler.acquisition, ConstrainedMaxPosteriorSampling)
        self.assertEqual(sampler.inspector_points.shape, (16, 2145))
        self.assertEqual(len(sampler.trust_region_lower), 2145)
        self.assertTrue(np.all(np.asarray(batch) >= sampler.trust_region_lower))
        self.assertTrue(np.all(np.asarray(batch) <= sampler.trust_region_upper))


if __name__ == '__main__':
    unittest.main()
