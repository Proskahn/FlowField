"""One-time handoff of evaluated shared data; no CFD or hidden evaluations."""

import copy
import importlib.util
import random
import unittest
import warnings
from unittest.mock import patch

from flowfield.optimization.alcmaes import AugmentedLagrangianCMAESSampler
from flowfield.optimization.furbo import FurBOSampler
from flowfield.optimization.qnei import QNoisyConstrainedEISampler
from flowfield.optimization.scbo import SCBOSampler
from flowfield.optimization.sres import StochasticRankingESSampler, stochastic_ranking
from flowfield.problem import FlowFieldProblem


CBO_AVAILABLE = all(importlib.util.find_spec(name) for name in ('numpy', 'torch', 'botorch', 'gpytorch'))
CMA_AVAILABLE = all(importlib.util.find_spec(name) for name in ('numpy', 'cma'))
CBO = (SCBOSampler, QNoisyConstrainedEISampler, FurBOSampler)
CLASSES = ((CBO if CBO_AVAILABLE else ())
           + ((AugmentedLagrangianCMAESSampler,) if CMA_AVAILABLE else ())
           + (StochasticRankingESSampler,))


class HandoffProblem(FlowFieldProblem):
    requires_constraint_handling = True
    constraint_names = ('limit', 'floor')

    def __init__(self):
        super().__init__('HandoffTest', 2, [0., 0.], [1., 1.])

    def decode(self, x):
        return self.validate_design(x)

    def evaluate_raw(self, x):
        raise AssertionError('The handoff must never evaluate a design')


def observation(value, limit, floor):
    return dict(objective=value, constraints=dict(limit=limit, floor=floor))


BASELINE = observation(10., -.2, -.4)
POINTS = [[.2, .2], [.4, .4], [.8, .8]]
RESULTS = [observation(1., -.4, -.1), observation(-100., .2, -.3),
           dict(status='penalized', objective=-1e9, constraints={'limit': -.1},
                metadata={'valid_cfd': False})]


def make_sampler(cls, *, baseline=BASELINE, **options):
    problem = HandoffProblem()
    extra = dict(cbo_initial_points=4, cbo_candidates=16, cbo_batch_size=2, cbo_mc_samples=16) if cls in CBO else {}
    sampler = cls(problem, seed=7, initial=problem.initial_design(),
                  **(dict(population=4, sigma=.05) | extra | options))
    if baseline is not None:
        sampler.initialize(problem.initial_design(), baseline)
    return sampler


def rng_state(sampler):
    if isinstance(sampler.rng, random.Random):
        return sampler.rng.getstate()
    state = sampler.rng.get_state()
    return state[0], state[1].tolist(), *state[2:]


class HandoffProtocolTests(unittest.TestCase):
    def test_malformed_prefix_is_atomic_and_retryable_for_every_method(self):
        for cls in CLASSES:
            with self.subTest(method=cls.__name__):
                sampler = make_sampler(cls)
                before, random_before = copy.deepcopy(sampler.diagnostics), rng_state(sampler)
                for designs, results in (
                    (POINTS, RESULTS[:-1]),
                    (POINTS[:-1]+[[2., .8]], RESULTS),
                    (POINTS, RESULTS[:-1]+[observation(float('nan'), -.2, -.3)]),
                    (POINTS, RESULTS[:-1]+[dict(objective=0., constraints={'limit': 0.})]),
                ):
                    with self.assertRaises(ValueError):
                        sampler.warm_start(designs, results)
                    self.assertEqual(sampler.diagnostics, before)
                    self.assertEqual(rng_state(sampler), random_before)
                    self.assertFalse(sampler._warm_started)
                sampler.warm_start(POINTS, RESULTS)
                self.assertEqual(sampler.generation, 1)
                with self.assertRaises(RuntimeError):
                    sampler.warm_start(POINTS, RESULTS)

    def test_handoff_requires_baseline_and_is_forbidden_after_ask(self):
        for cls in CLASSES:
            with self.subTest(method=cls.__name__):
                sampler = make_sampler(cls, baseline=None)
                with self.assertRaises(RuntimeError):
                    sampler.warm_start(POINTS, RESULTS)
                sampler.initialize(sampler.problem.initial_design(), BASELINE)
                sampler.ask()
                before = copy.deepcopy(sampler.diagnostics)
                with self.assertRaises(RuntimeError):
                    sampler.warm_start(POINTS, RESULTS)
                self.assertEqual(sampler.diagnostics, before)


@unittest.skipUnless(CBO_AVAILABLE, 'Constrained BO optional dependencies unavailable')
class CBOHandoffTests(unittest.TestCase):
    def test_actual_data_and_known_failure_constraints_are_ingested_without_fitting(self):
        for cls in CBO:
            with self.subTest(method=cls.__name__):
                sampler = make_sampler(cls)
                before_rng = rng_state(sampler)
                with patch.object(sampler, '_fit', side_effect=AssertionError('No fit during handoff')), \
                     patch.object(sampler, '_sobol', side_effect=AssertionError('No candidate draw during handoff')):
                    sampler.warm_start(POINTS, RESULTS)
                self.assertEqual(sampler.seen, [[.5, .5], *POINTS])
                self.assertEqual(sampler.y, [10., 1., -100.])
                self.assertEqual(len(sampler.constraint_x['limit']), 4)
                self.assertEqual(len(sampler.constraint_x['floor']), 3)
                self.assertEqual((sampler.local_attempts, sampler.total_valid), (4, 3))
                self.assertEqual(rng_state(sampler), before_rng)
                self.assertIsNone(sampler.model)
                if sampler.state is not None:
                    self.assertEqual(sampler.state.best_value, 1.)
                    self.assertEqual((sampler.state.successes, sampler.state.failures), (0, 0))
                with patch.object(sampler, '_fit') as fit, \
                     patch.object(sampler, '_model_batch', return_value=sampler.np.array([[.25, .25]])) as model_batch, \
                     patch.object(sampler, '_initial_batch', side_effect=AssertionError('Shared prefix already complete')):
                    self.assertEqual(sampler.ask(), [[.25, .25]])
                fit.assert_called_once()
                model_batch.assert_called_once()
                self.assertEqual(sampler.batch_proposal_metadata[0]['constrained_bo']['phase'], 'acquisition')

    def test_failed_prefix_keeps_existing_model_readiness_rules(self):
        sampler = make_sampler(SCBOSampler)
        sampler.warm_start(POINTS, [RESULTS[-1]]*3)
        self.assertFalse(sampler._ready())
        self.assertEqual(sampler.local_attempts, 4)
        self.assertEqual(sampler.y, [10.])
        self.assertEqual(len(sampler.constraint_x['limit']), 4)
        with patch.object(sampler, '_fit', side_effect=AssertionError('Insufficient objective observations')):
            batch = sampler.ask()
        self.assertEqual(len(batch), 2)
        self.assertEqual(sampler.batch_proposal_metadata[0]['constrained_bo']['phase'], 'initialization')


@unittest.skipUnless(CMA_AVAILABLE, 'CMA optional dependencies unavailable')
class ALHandoffTests(unittest.TestCase):
    def test_recenter_best_feasible_calibrate_valid_raw_data_and_preserve_rng_sigma(self):
        sampler = make_sampler(AugmentedLagrangianCMAESSampler, sigma=.003)
        before_rng = rng_state(sampler)
        with patch.object(sampler.al, 'set_coefficients', wraps=sampler.al.set_coefficients) as calibrate, \
             patch.object(sampler.al, 'update', side_effect=AssertionError('No AL iteration during handoff')), \
             patch.object(sampler.es, 'tell', side_effect=AssertionError('No synthetic CMA generation')):
            sampler.warm_start(POINTS, RESULTS)
        self.assertEqual(calibrate.call_args.args[0], [10., 1., -100.])
        self.assertEqual(calibrate.call_args.args[1], [[-.2, -.4], [-.4, -.1], [.2, -.3]])
        self.assertEqual(sampler.es.mean.tolist(), [.2, .2])
        self.assertEqual(sampler.es.sigma, .003)
        self.assertEqual(sampler.es.popsize, 4)
        self.assertEqual(rng_state(sampler), before_rng)
        self.assertEqual((sampler.attempts, sampler.valid_observations), (4, 3))
        self.assertEqual((sampler.es.countiter, sampler.es.countevals, sampler.al_updates), (0, 0, 0))
        self.assertTrue(sampler._coefficient_initialization_started)
        self.assertEqual(sampler._initialization_data, [])
        self.assertIsNotNone(sampler.al.mu)
        self.assertEqual(sampler.best_feasible['x'], POINTS[0])
        self.assertEqual(len(sampler.ask()), 4)
        self.assertEqual(sampler.generation, 1)

    def test_recenter_least_violation_and_all_invalid_baseline_fallback(self):
        sampler = make_sampler(AugmentedLagrangianCMAESSampler, baseline=observation(-200., .6, .6))
        sampler.warm_start(POINTS[:2], [observation(100., .1, 0.), observation(-100., .2, .1)])
        self.assertEqual(sampler.es.mean.tolist(), POINTS[0])
        self.assertIsNone(sampler.best_feasible)
        failed = dict(status='failed', constraints={})
        sampler = make_sampler(AugmentedLagrangianCMAESSampler, baseline=failed)
        sampler.warm_start(POINTS, [failed]*3)
        self.assertEqual(sampler.es.mean.tolist(), [.5, .5])
        self.assertIsNone(sampler.al.mu)
        self.assertEqual(sampler.valid_observations, 0)
        self.assertEqual(sampler.attempts, 4)

    def test_single_valid_prefix_retains_calibration_buffer_until_real_tell(self):
        sampler = make_sampler(AugmentedLagrangianCMAESSampler)
        sampler.warm_start(POINTS, [RESULTS[-1]]*3)
        self.assertFalse(sampler._coefficient_initialization_started)
        self.assertEqual(len(sampler._initialization_data), 1)
        self.assertIsNone(sampler.al.mu)
        batch = sampler.ask()
        results = [observation(i+1., .2*i-.3, -.05*(i+1)) for i in range(4)]
        with patch.object(sampler.al, 'set_coefficients', wraps=sampler.al.set_coefficients) as calibrate:
            sampler.tell(batch, results)
        self.assertEqual(calibrate.call_args.args[0], [10., 1., 2., 3., 4.])
        self.assertEqual((sampler.al_updates, sampler.es.countiter), (1, 1))

    def test_constant_shared_objective_uses_existing_calibration_fallback_before_ask(self):
        sampler = make_sampler(AugmentedLagrangianCMAESSampler, baseline=observation(7., .3, .2))
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', message=r'iqr\(f\), iqr\(G\)')
            sampler.warm_start(POINTS[:2], [observation(7., .1, .05), observation(7., -.2, -.4)])
        self.assertTrue(all(value > 0. for value in sampler.al.mu))
        self.assertEqual(sampler.constant_objective_initializations, 2)
        self.assertEqual(sampler.best_feasible['objective'], 7.)
        self.assertEqual((sampler.al_updates, sampler.es.countiter), (0, 0))


class SRESHandoffTests(unittest.TestCase):
    def test_stochastic_rank_shared_pool_once_and_generate_normal_offspring(self):
        sampler = make_sampler(StochasticRankingESSampler, population=20)
        reference_rng = random.Random()
        reference_rng.setstate(sampler.rng.getstate())
        order = stochastic_ranking([10., 1., -100., None], [0., 0., .04, None],
                                   reference_rng, valid=[True, True, True, False])
        with patch('flowfield.optimization.sres.stochastic_ranking', wraps=stochastic_ranking) as rank:
            sampler.warm_start(POINTS, RESULTS)
        rank.assert_called_once()
        self.assertEqual(sampler.rng.getstate(), reference_rng.getstate())
        self.assertEqual([item.x for item in sampler.parents], [sampler.population[i].x for i in order[:3]])
        self.assertEqual(len(sampler.population), 4)
        self.assertEqual((sampler.attempts, sampler.failed_attempts), (4, 1))
        self.assertTrue(all(item.sigmas == [.05, .05] for item in sampler.population))
        self.assertFalse(sampler.initializing)
        self.assertEqual(sampler.generation, 1)
        self.assertEqual(len(sampler.ask()), 20)
        self.assertTrue(all(item['sres']['phase'] == 'offspring' for item in sampler.batch_proposal_metadata))

    def test_too_small_parent_pool_rejected_before_rng_or_state_changes(self):
        sampler = make_sampler(StochasticRankingESSampler, population=20)
        before_rng, before = rng_state(sampler), copy.deepcopy(sampler.diagnostics)
        with self.assertRaises(ValueError):
            sampler.warm_start(POINTS[:1], RESULTS[:1])
        self.assertEqual(rng_state(sampler), before_rng)
        self.assertEqual(sampler.diagnostics, before)
        sampler.warm_start(POINTS, RESULTS)
        self.assertEqual(len(sampler.parents), 3)


if __name__ == '__main__':
    unittest.main()
