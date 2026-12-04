"""Independent geometry checks for the conformal tapered-channel mesh."""
import math
from pathlib import Path
import re
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from flowfield.problems.level1_small_continuous.p011.geometry import (
    MESH_POLICY, RESOLUTION, _fractions, analytic_channel_volume, boundary_patch,
    build_geometry, mesh, point, section,
)


def geometry(widths=(1., 1., 1., 1.)):
    result = {}
    for key, width in zip(('cathode_inlet', 'cathode_outlet', 'anode_inlet', 'anode_outlet'), widths):
        result[key+'_width_mm'] = width
        result[key+'_height_mm'] = 1/width
    return result


def config(resolution='coarse'):
    return SimpleNamespace(mesh=resolution, plate_thickness_mm=.5)


def scalar_list(path):
    return [int(value) for value in re.search(r'\n\(\n(.*?)\n\)', path.read_text(), re.S)[1].split()]


def subtract(a, b):
    return tuple(x-y for x, y in zip(a, b))


def cross(a, b):
    return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])


def dot(a, b):
    return sum(x*y for x, y in zip(a, b))


class TaperedGeometryTests(unittest.TestCase):
    def test_graded_acl_resolves_an_interface_localized_source(self):
        # A manufactured 1.5 um reaction layer at the PEM/ACL interface is
        # unresolved by uniform 2/3/4-cell midpoint sampling. Compare the
        # integrated exponential against its exact integral, independently
        # of the grading formula and without fitting a CFD current target.
        depth, reaction_length = .0129, .0015
        exact = reaction_length*(-math.expm1(-depth/reaction_length))
        previous_error = math.inf
        self.assertEqual(MESH_POLICY, 'body-fitted-fixed-topology-v3')
        for level, membrane_count in zip(('coarse', 'medium', 'fine'), (3, 5, 7)):
            m = build_geometry(geometry(), config(level))
            layers = m['layer_materials']
            dz = [b-a for a,b in zip(m['z'],m['z'][1:])]
            acl = [h for h,material in zip(dz,layers) if material == 5]
            ccl = [h for h,material in zip(dz,layers) if material == 3]
            pem = [h for h,material in zip(dz,layers) if material == 4]
            with self.subTest(level=level):
                self.assertAlmostEqual(sum(acl), depth, places=13)
                self.assertAlmostEqual(acl[-1]/acl[0], 8., places=10)
                self.assertLess(acl[0], depth/len(acl))
                self.assertLess(max(ccl)-min(ccl), 1e-14)
                self.assertEqual(len(pem), membrane_count)
                self.assertAlmostEqual(sum(pem), .108, places=13)
                self.assertAlmostEqual(pem[membrane_count//2]/pem[0], 8., places=11)
                for a,b in zip(pem,reversed(pem)):
                    self.assertAlmostEqual(a,b,places=13)
                start = 0.
                integral = 0.
                for width in acl:
                    integral += width*math.exp(-(start+width/2)/reaction_length)
                    start += width
                uniform = depth/len(acl)*sum(math.exp(-(i+.5)*depth/len(acl)/reaction_length)
                                           for i in range(len(acl)))
                error = abs(integral-exact)/exact
                self.assertLess(error,abs(uniform-exact)/exact)
                self.assertLess(error,previous_error)
                previous_error = error

    def test_symmetric_grading_has_an_explicit_positive_api(self):
        for count in (1,2,3,4,5,7):
            fractions = _fractions(count,expansion=8.,symmetric=True)
            widths = [b-a for a,b in zip(fractions,fractions[1:])]
            with self.subTest(count=count):
                self.assertEqual(fractions[0],0.)
                self.assertEqual(fractions[-1],1.)
                self.assertGreater(min(widths),0.)
                for a,b in zip(widths,reversed(widths)):
                    self.assertAlmostEqual(a,b,places=14)
        for expansion in (-8.,0.,math.nan,math.inf):
            with self.subTest(expansion=expansion),self.assertRaisesRegex(ValueError,'finite and positive'):
                _fractions(3,expansion=expansion)
        for count in (0,-1,2.5,True):
            with self.subTest(count=count),self.assertRaisesRegex(ValueError,'positive integer'):
                _fractions(count)

    def test_every_porous_layer_is_actually_refined_at_each_mesh_level(self):
        # Refining only the channel grid left the catalyst layers unchanged
        # between coarse and medium, hiding their contribution to power error.
        thicknesses = {2: .3, 3: .0129, 4: .108, 5: .0129, 6: .3}
        for widths in ((1., 1., 1., 1.), (.7, 1.3, 1.5, .8)):
            previous = {}
            for level in ('coarse', 'medium', 'fine'):
                m = build_geometry(geometry(widths), config(level))
                i, j = (m['point_shape'][0]-1)//2, (m['point_shape'][1]-1)//2
                for material, physical_thickness in thicknesses.items():
                    cells = [k for k, value in enumerate(m['layer_materials']) if value == material]
                    dz = [point(m, i, j, k+1)[2]-point(m, i, j, k)[2] for k in cells]
                    with self.subTest(widths=widths, level=level, material=material):
                        self.assertAlmostEqual(sum(dz), physical_thickness, places=13)
                        self.assertGreater(min(dz), 0.)
                        if material in previous:
                            count, smallest, largest = previous[material]
                            self.assertGreater(len(dz), count)
                            self.assertLess(min(dz), smallest)
                            self.assertLess(max(dz), largest)
                    previous[material] = len(dz), min(dz), max(dz)

    @staticmethod
    def catalyst_interface_weights(m):
        # For the square, orthogonal baseline these are the exact projected
        # face interpolation weights. Full mapped designs are also qualified
        # independently by OpenFOAM checkMesh, including all bound corners.
        dz = [b-a for a, b in zip(m['z'], m['z'][1:])]
        return [min(dz[k-1], dz[k])/(dz[k-1]+dz[k])
                for k in range(1, len(dz))
                if m['layer_materials'][k-1] != m['layer_materials'][k]
                and (m['layer_materials'][k-1] in (3, 5) or m['layer_materials'][k] in (3, 5))]

    def test_catalyst_interfaces_preserve_the_unchanged_face_weight_limit(self):
        for level in ('coarse', 'medium', 'fine'):
            m = build_geometry(geometry(), config(level))
            weights = self.catalyst_interface_weights(m)
            with self.subTest(level=level):
                self.assertEqual(len(weights), 4)
                self.assertGreater(min(weights), .1)

        # Negative controls reproduce the failed CL-only refinements: retaining
        # three GDL cells and two membrane cells makes adjacent cells too large.
        for catalyst_cells in (2, 4):
            bad = (20, 8, 2, 8, 4, 3, catalyst_cells, 2)
            with self.subTest(cl_only_cells=catalyst_cells), patch.dict(RESOLUTION, {'coarse': bad}):
                m = build_geometry(geometry(), config())
                self.assertLess(min(self.catalyst_interface_weights(m)), .1)

    def test_all_designs_share_material_and_mesh_topology(self):
        designs = ((1., 1., 1., 1.), (.7, 1.3, 1.5, .8),
                   (1/1.8, 1.8, 1.8, 1/1.8), (1.329, 1.612, .779, 1.013),
                   (1., 1.001, 1.0005, 1.002))
        for level in RESOLUTION:
            base = build_geometry(geometry(), config(level))
            for widths in designs:
                with self.subTest(level=level, widths=widths):
                    current = build_geometry(geometry(widths), config(level))
                    self.assertEqual(base['point_shape'], current['point_shape'])
                    self.assertEqual(base['cells'], current['cells'])
                    self.assertEqual(base['ids'], current['ids'])
                    self.assertEqual(base['layer_materials'], current['layer_materials'])
                    self.assertLess(max(current['approximation']['port_area_relative_errors'].values()), 1e-12)
                    self.assertLess(max(current['approximation']['channel_volume_relative_errors'].values()), 1e-10)

    def test_infinitesimal_changes_move_vertices_continuously_everywhere(self):
        # Includes the taper whose staircase material labels previously changed
        # at a 1e-8 mm perturbation, and the old knot-merge threshold.
        for widths in ((1., 1., 1., 1.), (.7, 1.3, 1.5, .8), (1., 1.002, 1., 1.)):
            for level in RESOLUTION:
                base = build_geometry(geometry(widths), config(level))
                for coordinate in range(4):
                    for delta in (-1e-8, 1e-8):
                        perturbed = list(widths)
                        perturbed[coordinate] += delta
                        with self.subTest(widths=widths, level=level, coordinate=coordinate, delta=delta):
                            changed = build_geometry(geometry(perturbed), config(level))
                            self.assertEqual(base['point_shape'], changed['point_shape'])
                            self.assertEqual(base['ids'], changed['ids'])
                            self.assertLess(max(abs(a-b) for p, q in zip(base['points_mm'], changed['points_mm'])
                                                for a, b in zip(p, q)), 8*abs(delta))

    def test_actual_channel_faces_follow_the_prescribed_continuous_walls(self):
        for widths in ((.6, 1.7, 1.329, 1.612), (.7, 1.3, 1.5, .8)):
            g = geometry(widths)
            for level in RESOLUTION:
                m = build_geometry(g, config(level))
                left, right = m['channel_band']
                for electrode, material in (('cathode', 1), ('anode', 7)):
                    layers = [k for k, value in enumerate(m['layer_materials']) if value == material]
                    lower, upper = min(layers), max(layers)+1
                    for i, x in enumerate(m['x']):
                        width, height = section(g, electrode, x)
                        self.assertAlmostEqual(point(m, i, right, lower)[1]-point(m, i, left, lower)[1], width, places=13)
                        self.assertAlmostEqual(point(m, i, left, upper)[2]-point(m, i, left, lower)[2], height, places=13)
                        for k in (lower, upper):
                            self.assertAlmostEqual(point(m, i, left, k)[1], (2-width)/2, places=13)
                            self.assertAlmostEqual(point(m, i, right, k)[1], (2+width)/2, places=13)
                    # Midpoints on wall edges obey the continuous taper too;
                    # there are no held endpoint cells or stair steps.
                    for i in range(len(m['x'])-1):
                        x = (m['x'][i]+m['x'][i+1])/2
                        width, height = section(g, electrode, x)
                        p, q = point(m, i, left, lower), point(m, i+1, left, lower)
                        self.assertAlmostEqual((p[1]+q[1])/2, (2-width)/2, places=13)
                        p1, q1 = point(m, i, left, upper), point(m, i+1, left, upper)
                        self.assertAlmostEqual((p1[2]+q1[2]-p[2]-q[2])/2, height, places=13)

    def test_continuous_section_and_exact_volume(self):
        g = geometry((.6, 1.7, 1.329, 1.612))
        for electrode in ('anode', 'cathode'):
            first, last = section(g, electrode, 0), section(g, electrode, 20)
            middle = section(g, electrode, 10)
            self.assertAlmostEqual(math.prod(first), 1.)
            self.assertAlmostEqual(math.prod(last), 1.)
            expected = 20/6*(math.prod(first)+4*math.prod(middle)+math.prod(last))*1e-9
            self.assertAlmostEqual(analytic_channel_volume(g, electrode), expected, places=18)
            self.assertGreater(expected, 20e-9)

    def test_rectangular_baseline_remains_exact_under_refinement(self):
        sizes = []
        for resolution in RESOLUTION:
            m = build_geometry(geometry(), config(resolution))
            sizes.append(len(m['ids']))
            self.assertEqual(set(m['ids']), set(range(9)))
            self.assertAlmostEqual(m['z'][-1], 3.7338)
            self.assertAlmostEqual(m['area'], 40e-6)
            for error in m['approximation']['channel_volume_relative_errors'].values():
                self.assertLess(error, 1e-11)
            for value in m['port_areas'].values():
                self.assertAlmostEqual(value, 1e-6, places=16)
        self.assertLess(sizes[0], sizes[1])
        self.assertLess(sizes[1], sizes[2])

    def test_channels_remain_connected_and_coordinate_intervals_positive(self):
        for widths in ((1/1.8, 1.8, 1.8, 1/1.8), (1.329, 1.612, 1., 1.4),
                       (1., 1.001, 1.0005, 1.002), (1.8, 1.799999999, .6, .600000001)):
            m = build_geometry(geometry(widths), config())
            self.assertGreater(min(m['approximation']['minimum_spacing_mm'].values()), 1e-5)
            nx, ny, nz = (v-1 for v in m['point_shape'])
            for material in (1, 7):
                remaining = {i for i, value in enumerate(m['ids']) if value == material}
                visited, queue = set(), [next(iter(remaining))]
                while queue:
                    cell = queue.pop()
                    if cell in visited:
                        continue
                    visited.add(cell)
                    i, j, k = m['cells'][cell]
                    for di, dj, dk in ((1,0,0), (-1,0,0), (0,1,0), (0,-1,0), (0,0,1), (0,0,-1)):
                        ii, jj, kk = i+di, j+dj, k+dk
                        if 0 <= ii < nx and 0 <= jj < ny and 0 <= kk < nz:
                            neighbor = (kk*ny+jj)*nx+ii
                            if neighbor in remaining and neighbor not in visited:
                                queue.append(neighbor)
                self.assertEqual(visited, remaining)

    def test_written_fitted_mesh_orientation_closure_and_channel_volume(self):
        for widths in ((1., 1., 1., 1.), (.7, 1.3, 1.5, .8), (1/1.8, 1.8, 1.8, 1/1.8)):
            g = geometry(widths)
            m = build_geometry(g, config())
            with self.subTest(widths=widths), tempfile.TemporaryDirectory() as temp:
                case = Path(temp)
                mesh(case, m)
                poly = case/'constant/polyMesh'
                points = [tuple(map(float, line[1:-1].split())) for line in (poly/'points').read_text().splitlines()
                          if re.fullmatch(r'\([^()]+ [^()]+ [^()]+\)', line)]
                faces = [tuple(map(int, line[2:-1].split())) for line in (poly/'faces').read_text().splitlines()
                         if line.startswith('4(')]
                owners, neighbors = scalar_list(poly/'owner'), scalar_list(poly/'neighbour')
                centers = [tuple(sum(point(m, i+a, j+b, k+c)[d] for a in (0,1) for b in (0,1) for c in (0,1))/8000
                                 for d in range(3)) for i,j,k in m['cells']]
                closure = [[0., 0., 0.] for _ in centers]
                volume = [0.]*len(centers)
                for number, (face, owner) in enumerate(zip(faces, owners)):
                    vertices = [points[p] for p in face]
                    center = tuple(sum(v[d] for v in vertices)/4 for d in range(3))
                    normal, face_volume = [0.,0.,0.], 0.
                    # Independent triangle fan integration, including warped
                    # porous-stack faces; the parallelogram shortcut is invalid.
                    for first, second in zip(vertices, vertices[1:]+vertices[:1]):
                        sf = tuple(v/2 for v in cross(subtract(first,center), subtract(second,center)))
                        tc = tuple((first[d]+second[d]+center[d])/3 for d in range(3))
                        face_volume += dot(sf,tc)/3
                        for d in range(3):
                            normal[d] += sf[d]
                    target = centers[neighbors[number]] if number < len(neighbors) else center
                    self.assertGreater(dot(normal,subtract(target,centers[owner])), 0.)
                    for d in range(3):
                        closure[owner][d] += normal[d]
                    volume[owner] += face_volume
                    if number < len(neighbors):
                        neighbor = neighbors[number]
                        for d in range(3):
                            closure[neighbor][d] -= normal[d]
                        volume[neighbor] -= face_volume
                self.assertLess(max(abs(v) for cell in closure for v in cell), 1e-17)
                self.assertTrue(all(v > 0 for v in volume))
                self.assertAlmostEqual(sum(volume), .02*.002*m['z'][-1]*1e-3, places=17)
                for electrode, material in (('cathode',1), ('anode',7)):
                    actual = sum(v for v, label in zip(volume,m['ids']) if label == material)
                    self.assertAlmostEqual(actual, analytic_channel_volume(g,electrode), places=17)
                    self.assertAlmostEqual(m['inlet_areas'][electrode+'Inlet'], 1e-6, places=16)
                for cell, material in enumerate(m['ids']):
                    if material in (1,7):
                        self.assertTrue(boundary_patch(m,cell,0).endswith('Inlet'))
                        self.assertTrue(boundary_patch(m,cell,1).endswith('Outlet'))
                        self.assertEqual(boundary_patch(m,cell,2), 'externalWalls')


if __name__ == '__main__':
    unittest.main()
