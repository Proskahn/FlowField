"""Original SRES operators, native constraints and deterministic budget recovery.

All evaluations are synthetic; no CFD is launched.
"""
import copy
import json
import math
from pathlib import Path
import random
import tempfile
import unittest

from flowfield.optimization import optimize
from flowfield.optimization.sres import SRESSampler, sres_settings, stochastic_ranking
from flowfield.problem import FlowFieldProblem
from flowfield.runtime import SimulationError


class Quadratic(FlowFieldProblem):
    requires_constraint_handling = True
    constraint_names = ('ceiling', 'floor')

    def __init__(self, dimension=2, *, failures=(), infeasible=False):
        super().__init__('SRESTest', dimension, [0.]*dimension, [1.]*dimension)
        self.calls, self.failures, self.infeasible = [], failures, infeasible

    def initial_design(self):
        return [.8]*self.dimension

    def decode(self, x):
        return self.validate_design(x)

    def evaluate_raw(self, x):
        self.calls.append(list(x))
        if len(self.calls) in self.failures:
            raise SimulationError('Synthetic failed evaluation')
        return dict(status='ok', objective=sum((v-.25)**2 for v in x)/self.dimension,
            constraints={'ceiling': x[0]+.1 if self.infeasible else x[0]-.6,
                         'floor': .1-x[-1]}, metadata={'valid_cfd': True})


class FixedRankingRNG:
    def __init__(self, value=.9, reverse=False):
        self.value, self.reverse = value, reverse
        self.draws = self.shuffles = 0

    def shuffle(self, order):
        self.shuffles += 1
        if self.reverse:
            order.reverse()

    def random(self):
        self.draws += 1
        return self.value


class StochasticRankingTests(unittest.TestCase):
    def test_pf_extremes_and_feasible_pairs(self):
        objectives, violation = [0., 2., 1.], [1., 0., 0.]
        self.assertEqual(stochastic_ranking(objectives, violation, FixedRankingRNG(), pf=0), [2, 1, 0])
        self.assertEqual(stochastic_ranking(objectives, violation, FixedRankingRNG(), pf=1), [0, 2, 1])
        self.assertEqual(stochastic_ranking([2., 0., 1.], [0.]*3, FixedRankingRNG(), pf=0), [1, 2, 0])

    def test_random_initial_order_and_no_swap_early_stop(self):
        rng = FixedRankingRNG()
        self.assertEqual(stochastic_ranking([0., 1., 2., 3.], [0.]*4, rng), list(range(4)))
        self.assertEqual((rng.shuffles, rng.draws), (1, 3))
        # Equal keys retain the randomized initial ordering, not input order.
        rng = FixedRankingRNG(reverse=True)
        self.assertEqual(stochastic_ranking([1.]*4, [1.]*4, rng), [3, 2, 1, 0])
        self.assertEqual(rng.draws, 3)

    def test_invalid_is_last_even_under_objective_only_comparison(self):
        order = stochastic_ranking([-1e100, 4., 1., None], [0., 1., 0., None],
                                   FixedRankingRNG(), pf=1, valid=[False, True, True, False])
        self.assertEqual(order[:2], [2, 1])
        self.assertEqual(set(order[2:]), {0, 3})
        for args in (([1.], [], .45), ([math.nan], [0.], .45), ([1.], [-1.], .45), ([1.], [0.], 2.)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                stochastic_ranking(args[0], args[1], random.Random(0), pf=args[2])


class SRESOperatorTests(unittest.TestCase):
    def sampler(self, dimension=2, **options):
        problem = Quadratic(dimension)
        return SRESSampler(problem, initial=problem.initial_design(), **({'seed': 0} | options))

    def valid(self, sampler, x, sigmas, value=1.):
        return sampler._individual(x, sigmas, dict(objective=value,
            constraints={'ceiling': -1., 'floor': -1.}))

    def test_original_sigma_only_recombination_and_log_normal_mutation(self):
        sampler = self.sampler(population=20, sigma=.5)
        sampler.parents = [self.valid(sampler, x, steps) for x, steps in (
            ([.2, .8], [.02, .04]), ([.7, .1], [.06, .1]), ([.4, .6], [.14, .12]))]
        class ControlledRNG:
            def __init__(self):
                self.partners, self.normals = iter([1, 2]), iter([.4, -.5, .75, 1., -1.])
            def randrange(self, size):
                assert size == 3
                return next(self.partners)
            def gauss(self, mean, scale):
                assert (mean, scale) == (0., 1.)
                return next(self.normals)
        sampler.rng = ControlledRNG()
        child, steps = sampler._offspring(sampler.parents[0])
        expected = [.04*math.exp(.4/math.sqrt(4)-.5/math.sqrt(2*math.sqrt(2))),
                    .08*math.exp(.4/math.sqrt(4)+.75/math.sqrt(2*math.sqrt(2)))]
        for actual, wanted in zip(steps, expected):
            self.assertAlmostEqual(actual, wanted)
        self.assertAlmostEqual(child[0], .2+expected[0])
        self.assertAlmostEqual(child[1], .8-expected[1])
        self.assertEqual(sampler.parents[0].sigmas, [.02, .04])
        self.assertFalse(sampler.settings['differential_variation'])
        self.assertFalse(sampler.settings['exponential_smoothing'])

    def test_bound_retry_retains_parent_after_ten_retries(self):
        sampler = self.sampler(dimension=1, sigma=.5)
        sampler.parents = [self.valid(sampler, [.9], [.5])]
        class OutOfBoundsRNG:
            calls = 0
            def randrange(self, size):
                return 0
            def gauss(self, mean, scale):
                self.calls += 1
                return 0. if self.calls <= 2 else 100.
        sampler.rng = rng = OutOfBoundsRNG()
        child, steps = sampler._offspring(sampler.parents[0])
        self.assertEqual(child, [.9])
        self.assertEqual(rng.calls, 13)  # Two adaptation draws; initial mutation + ten retries.
        self.assertAlmostEqual(steps[0], .5)

    def test_initialization_and_comma_selection_never_reinsert_old_parents(self):
        sampler = self.sampler()
        baseline = dict(objective=-1000., constraints={'ceiling': -1., 'floor': -1.})
        sampler.initialize(sampler.initial, baseline)
        batch = sampler.ask()
        self.assertEqual(len(batch), 3)
        sampler.tell(batch, [dict(objective=0., constraints=baseline['constraints']) for _ in batch])
        self.assertEqual(sampler.parents[0].x, sampler.initial)
        previous = sampler.parents[0]
        batch = sampler.ask()
        self.assertEqual(len(batch), 4)
        sampler.tell(batch, [dict(objective=1000., constraints=baseline['constraints']) for _ in batch])
        self.assertTrue(all(item is not previous for item in sampler.population+sampler.parents))
        self.assertEqual(sampler.parents[0].objective, 1000.)
        self.assertEqual(sampler.attempts, 8)

    def test_native_constraints_failure_exclusion_and_atomic_feedback(self):
        sampler = self.sampler()
        item = sampler._individual(sampler.initial, [.1, .1],
            dict(objective=2., constraints={'ceiling': 2., 'floor': -5.}))
        self.assertEqual(item.violation, 4.)
        both = sampler._individual(sampler.initial, [.1, .1],
            dict(objective=2., constraints={'ceiling': 2., 'floor': 3.}))
        self.assertEqual(both.violation, 13.)
        bad = sampler._individual(sampler.initial, [.1, .1], dict(status='penalized',
            objective=-1e100, constraints={'ceiling': 2.}, metadata={'valid_cfd': False}))
        self.assertEqual(bad.constraints, {'ceiling': 2.})
        self.assertFalse(bad.valid)
        self.assertIsNone(bad.objective)
        self.assertIsNone(bad.violation)
        sampler.initialize(sampler.initial, sampler.problem.evaluate_raw(sampler.initial))
        batch = sampler.ask()
        state = copy.deepcopy(sampler.population), sampler.rng.getstate()
        results = [sampler.problem.evaluate_raw(x) for x in batch]
        results[-1]['constraints'].pop('floor')
        with self.assertRaises(ValueError):
            sampler.tell(batch, results)
        self.assertEqual((sampler.population, sampler.rng.getstate()), state)
        self.assertEqual(sampler.pending, batch)

    def test_settings_protocol_and_rng_isolation(self):
        problem = Quadratic()
        self.assertEqual(sres_settings(problem, 200)['parents'], 30)
        self.assertEqual(sres_settings(problem, 4)['parents'], 1)
        for options in ({'population': 3}, {'population': True}, {'sigma': 0}, {'sigma': math.nan},
                        {'sigma': True}, {'sigma': .6}, {'seed': -1}, {'seed': True}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.sampler(**options)
        problem.variable_type = 'integer'
        with self.assertRaises(ValueError):
            sres_settings(problem)
        before = random.getstate()
        samplers = [self.sampler(), self.sampler()]
        for sampler in samplers:
            with self.assertRaises(RuntimeError):
                sampler.ask()
            sampler.initialize(sampler.initial, sampler.problem.evaluate_raw(sampler.initial))
            with self.assertRaises(ValueError):
                sampler.initialize(sampler.initial, sampler.problem.evaluate_raw(sampler.initial))
            for _ in range(3):
                batch = sampler.ask()
                with self.assertRaises(RuntimeError):
                    sampler.ask()
                with self.assertRaises(ValueError):
                    sampler.tell(batch, [])
                sampler.tell(batch, [sampler.problem.evaluate_raw(x) for x in batch])
        self.assertEqual(samplers[0].population, samplers[1].population)
        self.assertEqual(before, random.getstate())

    def test_full_2145_variables_and_small_constrained_convergence(self):
        sampler = self.sampler(dimension=2145)
        sampler.initialize(sampler.initial, sampler.problem.evaluate_raw(sampler.initial))
        for _ in range(2):
            batch = sampler.ask()
            self.assertTrue(all(len(x) == 2145 and all(0 <= v <= 1 for v in x) for x in batch))
            sampler.tell(batch, [sampler.problem.evaluate_raw(x) for x in batch])
        self.assertEqual(len(sampler.parents[0].sigmas), 2145)
        sampler = self.sampler(population=20)
        sampler.initialize(sampler.initial, sampler.problem.evaluate_raw(sampler.initial))
        best = math.inf
        for _ in range(60):
            batch = sampler.ask()
            results = [sampler.problem.evaluate_raw(x) for x in batch]
            best = min([best]+[r['objective'] for r in results if max(r['constraints'].values()) <= 0])
            sampler.tell(batch, results)
        self.assertLess(best, 1e-4)


class SRESRunnerTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def run_problem(self, problem, name, **options):
        return optimize(problem, optimizer='sres', output=self.root/name,
                        **(dict(budget=12, seed=0, population=4, with_ioh=False) | options))

    def test_budget_partial_batches_and_failed_feasible_best(self):
        for budget in (1, 2, 3, 4, 5, 8, 9):
            problem = Quadratic()
            summary = self.run_problem(problem, str(budget), budget=budget)
            rows = [json.loads(row) for row in (self.root/str(budget)/'evaluations.jsonl').read_text().splitlines()]
            self.assertEqual((len(rows), len(problem.calls), summary['attempts']), (budget,)*3)
            self.assertEqual(summary['complete_generations'], 0 if budget < 4 else 1+(budget-4)//4)
            self.assertEqual(summary['partial_generation_evaluations'], budget-1 if budget < 4 else (budget-4)%4)
            feasible = [row['objective'] for row in rows if row['valid'] and row['feasible']]
            self.assertEqual(summary['best_objective'], min(feasible) if feasible else None)
        problem = Quadratic(failures=(1, 3), infeasible=True)
        summary = self.run_problem(problem, 'failed', failure_penalty=1e-30)
        self.assertEqual(summary['failed_evaluations'], 2)
        self.assertIsNone(summary['best_objective'])
        self.assertFalse((self.root/'failed/best.json').exists())

    def test_interruption_and_budget_extension_replay_exactly(self):
        reference = Quadratic()
        self.run_problem(reference, 'reference')
        before, after = Quadratic(), Quadratic()
        def progress(problem, index, budget, status):
            if index == 6 and status == 'ok':
                raise KeyboardInterrupt()
        with self.assertRaises(KeyboardInterrupt):
            self.run_problem(before, 'resume', progress=progress)
        prefix = (self.root/'resume/evaluations.jsonl').read_bytes()
        self.run_problem(after, 'resume', resume=True)
        self.assertEqual(before.calls+after.calls, reference.calls)
        self.assertTrue((self.root/'resume/evaluations.jsonl').read_bytes().startswith(prefix))
        for budget in (2, 6):
            before, after = Quadratic(), Quadratic()
            name = 'extend'+str(budget)
            self.run_problem(before, name, budget=budget)
            self.run_problem(after, name, resume=True, extend_budget=12)
            self.assertEqual(before.calls+after.calls, reference.calls)

    def test_bad_budget_and_replay_settings_are_rejected(self):
        from flowfield.optimization.state import ResumeError
        for budget in (0, -1, True):
            with self.subTest(budget=budget), self.assertRaises(ValueError):
                self.run_problem(Quadratic(), 'invalid', budget=budget)
        self.assertFalse((self.root/'invalid').exists())
        self.run_problem(Quadratic(), 'saved', budget=4)
        for changed in ({'sigma': .2}, {'population': 8}):
            with self.subTest(changed=changed), self.assertRaises(ResumeError):
                self.run_problem(Quadratic(), 'saved', budget=4, resume=True, **changed)


if __name__ == '__main__':
    unittest.main()
