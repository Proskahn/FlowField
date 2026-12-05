"""Material-preserving initial guesses must stay bounded and deterministic."""
import importlib.util
import json
from pathlib import Path
import unittest

import numpy as np

SCRIPT = Path(__file__).resolve().parents[1]/'scripts/p011_initial_guess_mapping.py'
spec = importlib.util.spec_from_file_location('p011_initial_guess_mapping', SCRIPT)
mapping = importlib.util.module_from_spec(spec); spec.loader.exec_module(mapping)
map_cell_centres = mapping.map_cell_centres


class P011InitialGuessMappingTests(unittest.TestCase):
    def test_identity_and_no_input_mutation(self):
        points = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 1.], [1., 1., 1.]])
        materials = np.array([0, 0, 4, 4])
        original_points, original_materials = points.copy(), materials.copy()
        indices, info = map_cell_centres(points, materials, points, materials)
        np.testing.assert_array_equal(indices, np.arange(4))
        np.testing.assert_array_equal(points, original_points)
        np.testing.assert_array_equal(materials, original_materials)
        self.assertEqual(info['max_normalized_distance'], 0.)
        self.assertFalse(info['qualified_solution'])
        self.assertFalse(info['conservative_transfer'])
        json.dumps(info, allow_nan=False)

    def test_nearest_geometric_point_of_wrong_material_is_never_selected(self):
        source = np.array([[0., 0., 0.], [100., 0., 0.]])
        target = np.array([[.01, 0., 0.], [99., 0., 0.]])
        indices, _ = map_cell_centres(source, [1, 4], target, [4, 1])
        np.testing.assert_array_equal(indices, [1, 0])

    def test_absent_source_coverage_and_absent_target_material_are_refused(self):
        points = [[0., 0., 0.], [1., 0., 0.]]
        for source_ids, target_ids, message in (([1, 1], [1, 4], 'without source coverage: \\[4\\]'),
                                                ([1, 4], [1, 1], 'absent from target: \\[4\\]'),
                                                ([1, 1], [5, 5], 'material sets must match')):
            with self.subTest(source_ids=source_ids, target_ids=target_ids):
                with self.assertRaisesRegex(ValueError, message):
                    map_cell_centres(points, source_ids, points, target_ids)

    def test_scalar_vector_bounds_and_shared_species_identity(self):
        source = np.array([[0., 0., 0.], [1., 0., 0.], [0., 0., .01], [1., 0., .01]])
        source_ids = np.array([1, 1, 5, 5])
        target = np.array([[.1, 0., 0.], [.7, 0., .01], [.8, 0., 0.], [.2, 0., .01]])
        target_ids = np.array([1, 5, 1, 5])
        indices, _ = map_cell_centres(source, source_ids, target, target_ids)
        scalar = np.array([2., 4., 50., 70.])
        vector = np.column_stack((scalar, -scalar, 3*scalar+7))
        water = np.array([.1, .2, .4, .6]); reactant = 1-water
        for material in (1, 5):
            s, t = source_ids == material, target_ids == material
            for value in (scalar[:, None], vector):
                self.assertTrue(np.all(value[indices][t] >= value[s].min(axis=0)))
                self.assertTrue(np.all(value[indices][t] <= value[s].max(axis=0)))
        np.testing.assert_allclose(reactant[indices]+water[indices], 1., atol=0, rtol=0)
        np.testing.assert_allclose(vector[indices, 2], 3*scalar[indices]+7, atol=0, rtol=0)

    def test_refined_mesh_maps_with_material_normalized_actual_centres(self):
        def grid(n):
            x = (np.arange(n)+.5)/n
            # Thin layer: a raw Euclidean metric would almost ignore z.
            return np.array([[i, 0., j*1e-5] for i in x for j in x])
        source, target = grid(2), grid(4)
        indices, info = map_cell_centres(source, np.full(4, 3), target, np.full(16, 3))
        expected = np.array([(i//2)*2+j//2 for i in range(4) for j in range(4)])
        np.testing.assert_array_equal(indices, expected)
        material = info['materials'][0]
        np.testing.assert_allclose(material['normalization_scales'], [.75, 1., .75e-5])
        self.assertEqual(material['zero_span_axes'], [1])
        self.assertEqual(material['source_count'], 4)
        self.assertEqual(material['target_count'], 16)
        self.assertEqual(material['target_outside_source_centre_bounds'], 12)
        self.assertAlmostEqual(info['max_normalized_distance'], np.sqrt(2)/6)

    def test_normalization_changes_thin_layer_nearest_choice(self):
        source = np.array([[.4, 0., 1e-5], [.1, 0., 0.]])
        target = np.array([[0., 0., 1e-5]])
        indices, _ = map_cell_centres(source, [3, 3], target, [3])
        # In normalized space source 0 has distance 1, source 1 > 1.
        self.assertEqual(indices.tolist(), [0])
        self.assertEqual(np.linalg.norm(source-target, axis=1).argmin(), 1)

    def test_ties_duplicates_and_repeated_runs_are_deterministic(self):
        source = np.array([[1., 0., 0.], [-1., 0., 0.], [1., 0., 0.]])
        target = np.array([[0., 0., 0.], [1., 0., 0.]])
        results = [map_cell_centres(source, [1, 1, 1], target, [1, 1]) for _ in range(5)]
        for indices, info in results:
            np.testing.assert_array_equal(indices, [0, 0])
            self.assertEqual(info, results[0][1])
            self.assertEqual(info['materials'][0]['duplicate_normalized_source_locations'], 1)
            self.assertEqual(info['materials'][0]['equal_distance_tie_targets'], 1)

    def test_close_distances_are_not_mistaken_for_equal_ties(self):
        source = np.array([[1e-15, 0., 0.], [0., 0., 0.], [1., 0., 0.]])
        indices, _ = map_cell_centres(source, [1, 1, 1], [[0., 0., 0.]], [1])
        self.assertEqual(indices.tolist(), [1])

    def test_coincident_single_material_has_finite_diagnostics(self):
        indices, info = map_cell_centres(np.ones((4, 3)), [4]*4, np.ones((7, 3)), [4]*7)
        np.testing.assert_array_equal(indices, np.zeros(7, dtype=int))
        self.assertEqual(info['materials'][0]['normalization_scales'], [1., 1., 1.])
        self.assertEqual(info['max_normalized_distance'], 0.)
        json.dumps(info, allow_nan=False)

    def test_invalid_shapes_materials_and_nonfinite_coordinates_are_refused(self):
        good = np.zeros((2, 3))
        for bad in ([], np.zeros((2, 2)), np.zeros((2, 3, 1)), [[0, 0, np.nan]],
                    [[0, 0, np.inf]], [[0, 0, -np.inf]], [[0, 0, 1j]]):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    map_cell_centres(bad, [1, 1], good, [1, 1])
                with self.assertRaises(ValueError):
                    map_cell_centres(good, [1, 1], bad, [1, 1])
        for bad in ([1], [[1], [1]], [1, np.nan], [1, np.inf], [1, 1.5], [1, -1],
                    [1, 2**40], ['1', '1'], [True, True]):
            with self.subTest(bad_material=bad):
                with self.assertRaises(ValueError):
                    map_cell_centres(good, bad, good, [1, 1])
                with self.assertRaises(ValueError):
                    map_cell_centres(good, [1, 1], good, bad)

    def test_overflowing_coordinate_span_is_refused(self):
        with self.assertRaisesRegex(ValueError, 'spans are not finite'):
            map_cell_centres([[-1e308, 0., 0.]], [1], [[1e308, 0., 0.]], [1])


if __name__ == '__main__':
    unittest.main()
