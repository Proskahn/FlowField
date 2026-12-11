"""Independent geometry, filter, chain-rule and volume checks for P012."""

from dataclasses import replace
from pathlib import Path
import re
import tempfile
import unittest

import numpy as np

from flowfield.problems.level4_high_dimensional_topology.p012.config import TopologyConfig
from flowfield.problems.level4_high_dimensional_topology.p012.design import (
    decode, operators, repair_candidates, volume_gradient,
)
from flowfield.problems.level4_high_dimensional_topology.p012.mesh import mesh, mesh_description


def read_mesh_list(path, columns=1):
    match = re.search(r'\n(\d+)\n\(\n(.*)\)\n\s*$', path.read_text(), re.S)
    count = int(match[1])
    body = match[2].replace('(', ' ').replace(')', ' ')
    array = np.fromstring(body, sep=' ')
    if array.size != count*columns:
        raise AssertionError('Malformed generated mesh list')
    return array.reshape(count, columns) if columns > 1 else array


class P012DesignTests(unittest.TestCase):
    def test_paper_parameters_and_fixed_reference_units(self):
        c = TopologyConfig()
        self.assertEqual(c.weights, (.6, .4))
        self.assertAlmostEqual(c.alpha_max*c.density, 469.9)
        self.assertAlmostEqual(c.heat_scale, 200000.)
        self.assertAlmostEqual(c.reynolds, c.density*c.inlet_speed*c.port_width/c.dynamic_viscosity)
        self.assertAlmostEqual(c.dissipation_scale,
                               c.density*c.alpha_max*c.inlet_speed**2*c.length**2)
        for field in ('inlet_temperature', 'heat_coefficient', 'filter_radius'):
            self.assertNotEqual(c.fingerprint, replace(c, **{field: getattr(c, field)*.99}).fingerprint)
        for change in ({'scheme': 5}, {'geometry': 'unknown'}, {'source_temperature': 333.15},
                       {'darcy': 0}, {'design_nx': 41}, {'stub_length': .0201}, {'iterations': True}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                replace(c, **change)

    def test_closed_cartesian_cells_and_physical_port_normals(self):
        for kind in ('SC', 'DC', 'ODC'):
            with self.subTest(geometry=kind), tempfile.TemporaryDirectory() as tmp:
                c = TopologyConfig(geometry=kind)
                m = mesh_description(c)
                mesh(Path(tmp), m)
                p = Path(tmp)/'constant/polyMesh'
                xyz = read_mesh_list(p/'points', 3)
                faces = read_mesh_list(p/'faces', 5).astype(int)
                owner = read_mesh_list(p/'owner').astype(int)
                neighbor = read_mesh_list(p/'neighbour').astype(int)
                self.assertTrue(np.all(faces[:, 0] == 4))
                corners = xyz[faces[:, 1:]]
                centroids = corners.mean(axis=1)
                sf = .5*np.cross(corners, np.roll(corners, -1, axis=1)).sum(axis=1)
                closure = np.zeros((len(m['cells']), 3))
                np.add.at(closure, owner, sf)
                np.add.at(closure, neighbor, -sf[:len(neighbor)])
                np.testing.assert_allclose(closure, 0, atol=1e-18)
                # Divergence theorem: V = integral(x.n)/3, independently of
                # cell addressing assumptions in the mesh generator.
                face_volumes = np.sum(centroids*sf, axis=1)/3
                volumes = np.bincount(owner, weights=face_volumes, minlength=len(m['cells']))
                volumes -= np.bincount(neighbor, weights=face_volumes[:len(neighbor)], minlength=len(m['cells']))
                np.testing.assert_allclose(volumes, (c.length/c.mesh_cells)**2*c.depth, rtol=1e-12)
                self.assertAlmostEqual(volumes.sum()/c.depth, .0108)
                self.assertAlmostEqual(np.asarray(m['design_mask'])@volumes/c.depth, .01)
                boundary = (p/'boundary').read_text()
                patch_vectors = {}
                for patch in ('inlet', 'outlet'):
                    block = re.search(r'\b'+patch+r'\s*\{([^}]+)\}', boundary)[1]
                    start = int(re.search(r'startFace\s+(\d+)', block)[1])
                    count = int(re.search(r'nFaces\s+(\d+)', block)[1])
                    patch_sf = sf[start:start+count]
                    magnitude = np.linalg.norm(patch_sf, axis=1)
                    self.assertAlmostEqual(magnitude.sum()/c.depth, .02)
                    patch_vectors[patch] = patch_sf/magnitude[:, None]
                np.testing.assert_allclose(np.asarray(m['inlet_vectors']),
                                           -c.inlet_speed*patch_vectors['inlet'], atol=1e-17)
                if kind == 'ODC':
                    self.assertEqual(set(np.sign(np.asarray(m['inlet_vectors'])[:, 0])), {-1., 1.})
                    self.assertEqual(set(np.sign(patch_vectors['outlet'][:, 1])), {-1., 1.})

    def test_filter_conserves_square_mean_and_constant_at_each_refinement(self):
        rng = np.random.default_rng(814)
        c = TopologyConfig()
        values = rng.uniform(0, 1, c.dimension)
        for level in ('coarse', 'medium', 'fine'):
            with self.subTest(mesh=level):
                cfg = replace(c, mesh=level)
                solve, areas, mapping = operators(cfg)
                filtered = solve.solve(areas*values[mapping])
                self.assertAlmostEqual(float(areas@filtered), float(areas@values[mapping]), places=13)
                self.assertGreaterEqual(filtered.min(), values.min()-1e-12)
                self.assertLessEqual(filtered.max(), values.max()+1e-12)
                for value in (0., .5, 1.):
                    g = decode([value]*cfg.dimension, cfg)
                    np.testing.assert_allclose(np.asarray(g['filtered'])[np.asarray(g['design_mask'], bool)], value, atol=1e-13)
                    self.assertAlmostEqual(g['volume_fraction'], value, places=12)
                    stubs = ~np.asarray(g['design_mask'], bool)
                    np.testing.assert_array_equal(np.asarray(g['indicator'])[stubs], 1.)
                    np.testing.assert_array_equal(np.asarray(g['brinkman'])[stubs], 0.)
                    np.testing.assert_array_equal(np.asarray(g['conductivity'])[stubs], cfg.fluid_conductivity)

    def test_adjoint_volume_gradient_matches_directional_difference(self):
        c = TopologyConfig(design_nx=8, design_ny=10)
        rng = np.random.default_rng(42)
        x = rng.uniform(.25, .75, c.dimension)
        gradient = np.asarray(volume_gradient(x, c))
        self.assertTrue(np.all(gradient >= 0))
        for _ in range(3):
            direction = rng.normal(size=c.dimension)
            direction /= np.linalg.norm(direction)
            step = 1e-5
            numeric = (decode(x+step*direction, c)['volume_fraction']
                       -decode(x-step*direction, c)['volume_fraction'])/(2*step)
            self.assertAlmostEqual(numeric, float(gradient@direction), delta=2e-8)

    def test_volume_repair_preserves_feasible_and_respects_anchor(self):
        c = TopologyConfig(design_nx=8, design_ny=10)
        rng = np.random.default_rng(123)
        rows = np.array([np.full(c.dimension, .2), np.ones(c.dimension), rng.uniform(.4, 1, c.dimension)])
        anchor = np.full(c.dimension, .1)
        repaired = repair_candidates(rows, c, anchor=anchor)
        np.testing.assert_array_equal(repaired[0], rows[0])
        self.assertTrue(np.all(repaired >= anchor))
        self.assertTrue(np.all(repaired <= rows))
        for row in repaired:
            self.assertLessEqual(decode(row, c)['volume_fraction'], c.volume_limit+1e-12)
        np.testing.assert_allclose(repair_candidates(repaired, c, anchor=anchor), repaired, atol=0)
        with self.assertRaises(ValueError):
            repair_candidates(rows, c, anchor=np.full(c.dimension, .9))


if __name__ == '__main__':
    unittest.main()
