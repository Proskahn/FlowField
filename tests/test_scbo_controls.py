"""SCBO trust-region controls and budget-scale adaptation; no CFD evaluations."""

import hashlib
import importlib.util
import json
import math
import unittest
from unittest.mock import patch

from flowfield.optimization.constrained import constrained_settings, validate_scbo_options
from flowfield.optimization.scbo import SCBOSampler, SCBOState, scbo_settings
from flowfield.problem import FlowFieldProblem


TUNED = dict(scbo_length_initial=.02, scbo_length_min=.0001,
             scbo_length_max=.04, scbo_failure_tolerance=3)
AVAILABLE = all(importlib.util.find_spec(name) for name in ('numpy', 'torch', 'botorch', 'gpytorch'))


class SCBOControlTests(unittest.TestCase):
    def test_native_manifests_are_unchanged_and_overrides_use_existing_fields(self):
        # Captured from the pre-control implementation. Existing run manifests
        # must retain their exact identities when no tuning is requested.
        expected = dict(scbo='4ce7514767ef29c871762abbf6973cbf54aca86bbdf65fedf0f6326c2d853d0e',
                        qnei='83e571bd34479ac51698acc46156d22fc530cccfac92ff0ff6ad55a8551d4acd',
                        furbo='ed072d41bed8bee4589007589a514b843436bd6dca86bd9ae2a2c5fc7ceedd82')
        for method, digest in expected.items():
            settings = constrained_settings(method)
            self.assertEqual(hashlib.sha256(json.dumps(settings, sort_keys=True,
                separators=(',', ':')).encode()).hexdigest(), digest)
            self.assertEqual(validate_scbo_options(method), {})
        original, tuned = scbo_settings(), constrained_settings('scbo', **TUNED)
        self.assertEqual(original.keys(), tuned.keys())
        changed = {key for key in original if original[key] != tuned[key]}
        self.assertEqual(changed, {'length_initial', 'length_min', 'length_max', 'failure_tolerance'})
        self.assertEqual(tuned, scbo_settings(**TUNED))
        self.assertEqual(tuned['failure_tolerance'], 3)
        self.assertEqual(SCBOState(2145, 4).failure_tolerance, 537)

    def test_lengths_are_finite_positive_and_coherent_with_effective_defaults(self):
        changes = [dict(scbo_length_initial=value) for value in (0, -1, True, math.nan, math.inf, '0.02')]
        changes += [dict(scbo_length_min=value) for value in (0, -1, False, math.nan, math.inf)]
        changes += [dict(scbo_length_max=value) for value in (0, -1, True, math.nan, math.inf)]
        changes += [dict(scbo_length_initial=.006), dict(scbo_length_min=.9),
                    dict(scbo_length_max=.4), dict(scbo_length_initial=.02, scbo_length_min=.03),
                    dict(scbo_length_initial=.02, scbo_length_max=.01)]
        changes += [dict(scbo_failure_tolerance=value) for value in (0, -1, True, 3., math.inf, '3')]
        for options in changes:
            with self.subTest(options=options), self.assertRaises(ValueError):
                constrained_settings('scbo', **options)
            with self.subTest(constructor=options), \
                    patch('flowfield.optimization.constrained.dependencies', side_effect=AssertionError('No imports')), \
                    self.assertRaises(ValueError):
                SCBOSampler(object(), seed=42, initial=[], **options)
        self.assertEqual(validate_scbo_options('scbo', scbo_length_initial=.006,
            scbo_length_min=.001), dict(scbo_length_initial=.006, scbo_length_min=.001))

    def test_other_methods_reject_any_supplied_scbo_control(self):
        for method in ('qnei', 'furbo', 'sres', 'alcmaes', 'bo', None):
            for key, value in TUNED.items():
                with self.subTest(method=method, key=key), self.assertRaisesRegex(ValueError, 'require optimizer="scbo"'):
                    validate_scbo_options(method, **{key: value})
        for method in ('qnei', 'furbo'):
            with self.assertRaises(ValueError):
                constrained_settings(method, **TUNED)

    def test_tuned_state_contracts_after_three_unsuccessful_batches(self):
        state = SCBOState(2145, 4, length=.02, length_min=.0001, length_max=.04,
                          failure_tolerance_override=3)
        state.observe([-.2], [[-.001]], adapt=False)
        for _ in range(2):
            state.observe([-.3]*4, [[.01]]*4)
        self.assertEqual((state.length, state.failures), (.02, 2))
        state.observe([-.3]*4, [[.01]]*4)
        self.assertEqual((state.length, state.failures), (.01, 0))
        self.assertEqual(state.best_value, -.2)
        self.assertFalse(state.restart_required)
        for _ in range(3):
            state.observe([], [])  # Entirely failed CFD batch also contracts.
        self.assertEqual(state.length, .005)
        self.assertFalse(state.restart_required)
        state.length = state.length_min
        for _ in range(3):
            state.observe([-.3], [[.01]])
        self.assertTrue(state.restart_required)
        self.assertEqual(state.length, .00005)

    def test_expansion_respects_custom_maximum_and_resets_failure_count(self):
        state = SCBOState(2145, 4, length=.02, length_min=.0001, length_max=.03,
                          failure_tolerance_override=3)
        state.observe([-.2], [[-.001]], adapt=False)
        state.observe([-.3], [[.01]])
        for index in range(10):
            state.observe([-.3-index*.01], [[-.001]])
        self.assertEqual(state.length, .03)
        self.assertEqual((state.successes, state.failures), (0, 0))


class TinyConstraint(FlowFieldProblem):
    constraint_names = ('limit',)
    requires_constraint_handling = True

    def __init__(self):
        super().__init__('SCBOControls', 2, [0., 0.], [1., 1.])

    def initial_design(self):
        return [.5, .5]

    def decode(self, x):
        return self.validate_design(x)

    def evaluate_raw(self, x):
        raise AssertionError('No objective or constraint queries belong in these tests')


@unittest.skipUnless(AVAILABLE, 'optional constrained BO dependencies unavailable')
class SCBORestartControlTests(unittest.TestCase):
    def test_candidate_region_uses_tuned_length_around_the_incumbent(self):
        problem = TinyConstraint()
        sampler = SCBOSampler(problem, seed=42, initial=[.014, .014],
            cbo_initial_points=3, cbo_candidates=32, cbo_batch_size=2, cbo_mc_samples=16, **TUNED)
        sampler.initialize([.014, .014], dict(status='ok', objective=1., constraints={'limit': -.001}))
        captured = []

        class CapturePool:
            def __call__(self, points, *, num_samples):
                captured.extend(points.tolist())
                return points[:num_samples]

        # Isolate candidate generation from posterior sampling; this verifies
        # the configured length controls the real pool, not just its manifest.
        with patch.dict(sampler.lib, ConstrainedMaxPosteriorSampling=lambda **kw: CapturePool(),
                        ModelListGP=lambda *models: None):
            selected = sampler._model_batch()
        self.assertEqual(len(selected), 2)
        self.assertEqual(len(captured), 32)
        self.assertTrue(all(.004 <= value <= .024 for point in captured for value in point))
        self.assertTrue(any(value < .014 for point in captured for value in point))
        self.assertTrue(any(value > .014 for point in captured for value in point))

    def test_restart_reuses_custom_lengths_and_failure_tolerance(self):
        problem = TinyConstraint()
        sampler = SCBOSampler(problem, seed=42, initial=problem.initial_design(),
            cbo_initial_points=3, cbo_candidates=16, cbo_batch_size=2, cbo_mc_samples=16, **TUNED)
        sampler.initialize(problem.initial_design(), dict(status='ok', objective=1., constraints={'limit': -.1}))
        sampler.state.length = .00001
        sampler.state.restart_required = True
        with patch.object(sampler, '_fit', side_effect=AssertionError('Restart begins with native initialization')):
            points = sampler.ask()
        self.assertEqual(len(points), 2)
        self.assertEqual(sampler.restarts, 1)
        self.assertEqual((sampler.state.length, sampler.state.length_min, sampler.state.length_max,
                          sampler.state.failure_tolerance), (.02, .0001, .04, 3))
        self.assertFalse(sampler.state.restart_required)
        self.assertEqual(sampler.settings['failure_tolerance'], sampler.state.failure_tolerance)
        self.assertEqual(len(sampler.seen), 1)
        self.assertEqual(sampler.local_attempts, 0)
        self.assertEqual(sampler.batch_proposal_metadata[0]['constrained_bo']['scbo_state']['length'], .02)


if __name__ == '__main__':
    unittest.main()
