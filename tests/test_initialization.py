"""Shared P003 local proposals, provenance and geometry-only validation.

Generation must not inspect physical feasibility; geometry is decoded only
after generation in the explicit distribution test. No CFD is run.
"""

import copy
from dataclasses import replace
import json
import math
import random
import statistics
import subprocess
import sys
import unittest
from unittest.mock import patch

from flowfield import P003Problem
from flowfield.optimization.initialization import (
    METHODS, initialization_settings, initial_designs, with_initialization_settings)


class SharedInitializationTests(unittest.TestCase):
    def setUp(self):
        self.problem = P003Problem()
        self.baseline = self.problem.initial_design()

    def settings(self, method='scbo', **options):
        return initialization_settings(self.problem, method,
            **(dict(initialization='p003-local', initial=self.baseline) | options))

    def test_native_is_unchanged_lazy_and_does_not_inspect_problem(self):
        class NoAccess:
            def __getattribute__(self, name):
                raise AssertionError('Native initialization must not inspect the problem')
        self.assertIsNone(initialization_settings(NoAccess(), 'anything'))
        original = dict(initialization='native original description', nested={'value': [1, 2]})
        self.assertEqual(with_initialization_settings(original, 'scbo', None), original)
        code = '''
import sys
from flowfield.optimization.initialization import initialization_settings
assert initialization_settings(None, 'random') is None
assert not any(name in sys.modules for name in ('numpy','scipy','torch','botorch','cma'))
assert not any(name.endswith('.p003') for name in sys.modules)
'''
        child = subprocess.run([sys.executable, '-c', code], text=True, capture_output=True)
        self.assertEqual(child.returncode, 0, child.stderr)

    def test_identical_cross_method_designs_and_private_seed_stream(self):
        settings = [self.settings(method) for method in METHODS]
        self.assertTrue(all(item == settings[0] for item in settings))
        before = random.getstate()
        generated = {}
        for seed in range(42, 47):
            rows = [initial_designs(self.problem, self.baseline, seed=seed, settings=item) for item in settings]
            self.assertTrue(all(item == rows[0] for item in rows))
            self.assertEqual(rows[0][0], self.baseline)
            self.assertEqual(len(rows[0]), 10)
            generated[seed] = rows[0]
        self.assertEqual(before, random.getstate())
        self.assertNotEqual(generated[42][1:], generated[43][1:])
        generated[42][0][0] = .25
        self.assertNotEqual(generated[42][0], self.baseline)

    def test_no_geometry_constraint_repair_or_solver_queries(self):
        def forbidden(*args, **kwargs):
            raise AssertionError('Initializer must only use grid, bounds and baseline')
        with patch.object(self.problem, 'decode', forbidden), \
             patch.object(self.problem, 'evaluate_raw', forbidden), \
             patch.object(self.problem, 'volume_gradient', forbidden), \
             patch.object(self.problem, 'preflight', forbidden), \
             patch.object(self.problem, 'initial_design', forbidden), \
             patch.object(self.problem, 'repair_candidates', forbidden, create=True):
            settings = self.settings()
            rows = initial_designs(self.problem, self.baseline, seed=42, settings=settings)
        self.assertEqual(len(rows), 10)
        self.assertEqual(rows[0], self.baseline)

    def test_grid_fields_are_smooth_zero_mean_scaled_and_in_bounds(self):
        settings = self.settings()
        rows = initial_designs(self.problem, self.baseline, seed=42, settings=settings)
        self.assertEqual(settings['grid_shape'], [65, 33])
        for index, row in enumerate(rows[1:]):
            offset = settings['offset_cycle'][index % 3]
            delta = [value-base-offset for value, base in zip(row, self.baseline)]
            self.assertAlmostEqual(math.fsum(delta), 0., places=12)
            self.assertAlmostEqual(max(abs(value) for value in delta), settings['radius'], places=14)
            self.assertTrue(all(0 <= value <= 1 for value in row))
            self.assertGreater(max(row)-min(row), settings['radius'])
            horizontal = [row[i+1]-row[i] for i in range(len(row)-1) if (i+1) % 33]
            vertical = [row[i+33]-row[i] for i in range(len(row)-33)]
            rms_neighbor = math.sqrt(statistics.mean(v*v for v in horizontal+vertical))
            self.assertLess(rms_neighbor, .2*statistics.pstdev(row))

    def test_exact_p003_geometry_distributions_for_seeds_42_to_46(self):
        settings = self.settings()
        for seed in range(42, 47):
            with self.subTest(seed=seed):
                rows = initial_designs(self.problem, self.baseline, seed=seed, settings=settings)
                # This independent test may inspect geometry; the generator cannot.
                residuals = [self.problem.decode(row)['volume_fraction']-.5 for row in rows]
                self.assertAlmostEqual(residuals[0], 0., places=13)
                self.assertTrue(all(value < -.02 for value in residuals[1::3]))
                self.assertTrue(all(abs(value) < .003 for value in residuals[2::3]))
                self.assertTrue(all(value > .02 for value in residuals[3::3]))
                self.assertGreaterEqual(sum(value <= 1e-12 for value in residuals), 4)
                self.assertLessEqual(sum(value <= 1e-12 for value in residuals), 8)
                self.assertEqual(len({tuple(row) for row in rows}), len(rows))

    def test_invalid_controls_rejected_and_methods_do_not_silently_add_points(self):
        for options in (dict(initialization='other'), dict(initialization_points=1),
                dict(initialization_points=True), dict(initialization_points=10.),
                dict(initialization_radius=0), dict(initialization_radius=-.01),
                dict(initialization_radius=math.nan), dict(initialization_radius=True),
                dict(initialization_offset=-1), dict(initialization_offset=math.inf),
                dict(initialization_offset=True), dict(population=3), dict(population=True),
                dict(cbo_initial_points=9), dict(cbo_initial_points=10.)):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.settings(**options)
        for options in (dict(initialization_points=11), dict(initialization_points=10.),
                        dict(initialization_radius=.004), dict(initialization_offset=0)):
            with self.subTest(options=options), self.assertRaises(ValueError):
                initialization_settings(self.problem, 'scbo', **options)
        for method in ('random', 'cmaes', 'de', 'not-an-optimizer'):
            with self.subTest(method=method), self.assertRaises(ValueError):
                self.settings(method)
        with self.assertRaisesRegex(ValueError, 'at least mu'):
            self.settings('sres', population=200)
        self.assertEqual(self.settings('sres', population=200, initialization_points=30)['points'], 30)
        self.assertEqual(self.settings(initialization_points=12, cbo_initial_points=12)['points'], 12)

    def test_problem_configuration_bounds_and_baseline_mismatch_rejected(self):
        for attribute, value in (('name', 'P007'), ('dimension', 2144), ('config', None),
                                 ('variable_type', 'integer')):
            with self.subTest(attribute=attribute), patch.object(self.problem, attribute, value, create=True), \
                    self.assertRaises(ValueError):
                self.settings()
        with patch.object(self.problem, 'lower_bounds', [.001]*self.problem.dimension), self.assertRaises(ValueError):
            self.settings()
        with patch.object(self.problem, 'upper_bounds', [math.inf]*self.problem.dimension), self.assertRaises(ValueError):
            self.settings()
        with self.assertRaises(ValueError):
            initialization_settings(object(), 'scbo', initialization='p003-local')
        with self.assertRaisesRegex(ValueError, 'margin'):
            self.settings(initialization_radius=.02)
        with self.assertRaisesRegex(ValueError, 'margin'):
            self.settings(initial=[.001]*self.problem.dimension)
        with self.assertRaises(ValueError):
            self.settings(initial=self.baseline[:-1])
        settings = self.settings()
        changed_baseline = [value+.0001 for value in self.baseline]
        with self.assertRaisesRegex(ValueError, 'do not match'):
            initial_designs(self.problem, changed_baseline, seed=42, settings=settings)
        with patch.object(self.problem, 'config', replace(self.problem.config, stage=2)), \
                self.assertRaisesRegex(ValueError, 'do not match'):
            initial_designs(self.problem, self.baseline, seed=42, settings=settings)

    def test_invalid_seed_and_modified_recipe_rejected(self):
        settings = self.settings()
        for seed in (-1, 2**32, True, 42., None):
            with self.subTest(seed=seed), self.assertRaises(ValueError):
                initial_designs(self.problem, self.baseline, seed=seed, settings=settings)
        for key, value in (('version', 'different'), ('offset_cycle', [0., 0., 0.]),
                           ('grid_shape', [33, 65]), ('config_sha256', 'different')):
            changed = copy.deepcopy(settings)
            changed[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                initial_designs(self.problem, self.baseline, seed=42, settings=changed)
        with self.assertRaises(ValueError):
            initial_designs(self.problem, self.baseline, seed=42, settings=None)

    def test_metadata_handoffs_are_truthful_and_do_not_mutate_native_settings(self):
        settings = self.settings()
        original = dict(initialization='native', initial_population='native population',
                        baseline='native baseline', al_initialization='native AL', sigma_initial=.1)
        before = copy.deepcopy(original)
        for method in METHODS:
            merged = with_initialization_settings(original, method, settings)
            self.assertEqual(merged['shared_initialization'], settings)
            self.assertIn('shared_initialization_handoff', merged)
            self.assertEqual(original, before)
            self.assertEqual(merged['sigma_initial'], .1)
            json.dumps(merged, allow_nan=False)
            merged['shared_initialization']['points'] = 999
            self.assertEqual(settings['points'], 10)
        self.assertIn('actual shared observations', with_initialization_settings(original, 'scbo', settings)['shared_initialization_handoff'])
        self.assertIn('before first ask', with_initialization_settings(original, 'alcmaes', settings)['al_initialization'])
        self.assertIn('stochastic ranking', with_initialization_settings(original, 'sres', settings)['shared_initialization_handoff'])
        with self.assertRaises(ValueError):
            with_initialization_settings(original, 'de', settings)


if __name__ == '__main__':
    unittest.main()
