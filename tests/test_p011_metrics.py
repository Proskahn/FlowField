"""Independent geometry and manufactured-flux checks for mapped PEMFC cells."""
import itertools
from pathlib import Path
import tempfile
import unittest

import numpy as np

from flowfield.problems.level1_small_continuous.p011.metrics import (
    bounded_channel_gradient, diffusive_flux, least_squares_gradient, mesh_arrays, polyhedral_geometry,
)


def bricks(shape=(2, 2, 2), transform=lambda x: x):
    """Owner-oriented test mesh, deliberately independent of P011 meshing."""
    nx, ny, nz = shape
    points = np.array([transform(np.array([i, j, k], dtype=float))
                       for k in range(nz+1) for j in range(ny+1)
                       for i in range(nx+1)])
    def point(i, j, k):
        return (k*(ny+1)+j)*(nx+1)+i
    def cell(i, j, k):
        return (k*ny+j)*nx+i
    orientations = (
        ((-1, 0, 0), ((0,0,0), (0,0,1), (0,1,1), (0,1,0))),
        ((1, 0, 0), ((1,0,0), (1,1,0), (1,1,1), (1,0,1))),
        ((0,-1, 0), ((0,0,0), (1,0,0), (1,0,1), (0,0,1))),
        ((0, 1, 0), ((0,1,0), (0,1,1), (1,1,1), (1,1,0))),
        ((0, 0,-1), ((0,0,0), (0,1,0), (1,1,0), (1,0,0))),
        ((0, 0, 1), ((0,0,1), (1,0,1), (1,1,1), (0,1,1))),
    )
    faces, owner, neighbour = [], [], []
    for k, j, i in itertools.product(range(nz), range(ny), range(nx)):
        current = cell(i, j, k)
        for (di, dj, dk), corners in orientations:
            ii, jj, kk = i+di, j+dj, k+dk
            other = cell(ii, jj, kk) if 0 <= ii < nx and 0 <= jj < ny and 0 <= kk < nz else -1
            if 0 <= other < current:
                continue
            faces.append([point(i+a, j+b, k+c) for a, b, c in corners])
            owner.append(current); neighbour.append(other)
    o, n = np.array(owner), np.array(neighbour)
    return dict(o=o, n=n, **polyhedral_geometry(points, faces, o, n, nx*ny*nz))


class P011MappedMetricsTests(unittest.TestCase):
    def test_affine_cell_volume_centroid_and_area_closure(self):
        matrix = np.array([[.7, .1, .05], [.2, .4, .13], [-.1, .08, .3]])
        origin = np.array([2.4, -.3, 1.9])
        a = bricks(transform=lambda x: origin+matrix@x)
        expected = np.array([origin+matrix@np.array([i+.5, j+.5, k+.5])
                             for k, j, i in itertools.product(range(2), repeat=3)])
        np.testing.assert_allclose(a['centers'], expected, rtol=1e-13, atol=1e-14)
        np.testing.assert_allclose(a['volumes'], np.linalg.det(matrix), rtol=1e-13)
        o, n = a['o'], a['n']; internal = n >= 0
        closure = np.array([np.bincount(o, weights=a['area_vectors'][:, d], minlength=8)-
                            np.bincount(n[internal], weights=a['area_vectors'][internal, d], minlength=8)
                            for d in range(3)])
        np.testing.assert_allclose(closure, 0, atol=1e-15)

    def test_tapered_prism_volume_and_centroid_match_exact_integrals(self):
        # Width and height each vary linearly. The top and side faces are
        # trapezoids, whose centroids differ from their vertex averages.
        w0, dw, h0, dh, length = .8, .5, 1.4, -.4, 3.
        def mapped(x):
            t, y, z = x
            return np.array([length*t, (y-.5)*(w0+dw*t), z*(h0+dh*t)])
        a = bricks((1,1,1), mapped)
        area = np.polynomial.polynomial.polymul([w0, dw], [h0, dh])
        integral = lambda c: sum(v/(i+1) for i, v in enumerate(c))
        volume = length*integral(area)
        xc = length**2*integral(np.r_[0., area])/volume
        zc = length/2*integral(np.polynomial.polynomial.polymul(area, [h0, dh]))/volume
        np.testing.assert_allclose(a['volumes'], [volume], rtol=1e-14)
        np.testing.assert_allclose(a['centers'], [[xc, 0, zc]], rtol=1e-14, atol=1e-15)

    def test_linear_manufactured_diffusion_is_exact_on_skew_cells(self):
        matrix = np.array([[1., .2, .1], [.15, .8, .3], [.1, -.15, 1.2]])
        a = bricks(transform=lambda x: matrix@x)
        exact_gradient = np.array([.7, -1.3, 2.1])
        value = 2.4+a['centers']@exact_gradient
        boundary_value = 2.4+a['face_centers']@exact_gradient
        fixed = a['n'] < 0; active = np.ones(8, dtype=bool)
        reconstructed = least_squares_gradient(a, value, active, fixed, boundary_value)
        np.testing.assert_allclose(reconstructed, np.tile(exact_gradient, (8,1)), rtol=2e-14, atol=2e-14)
        k = np.full(8, 2.3)
        flux = diffusive_flux(a, k, value, active, fixed, boundary_value)
        expected = -2.3*a['area_vectors']@exact_gradient
        np.testing.assert_allclose(flux, expected, rtol=2e-14, atol=2e-14)
        o, n = a['o'], a['n']; internal = n >= 0
        residual = np.bincount(o, weights=flux, minlength=8)-np.bincount(n[internal], weights=flux[internal], minlength=8)
        np.testing.assert_allclose(residual, 0, atol=3e-14)
        two_point = a['area'][internal]*2.3/(a['do'][internal]+a['dn'][internal])*(value[o[internal]]-value[n[internal]])
        self.assertGreater(np.max(np.abs(two_point-expected[internal])), .1)

    def test_inactive_material_interfaces_are_sealed(self):
        a = bricks(transform=lambda x: np.array([x[0]+.2*x[2], x[1], x[2]]))
        active = np.arange(8) % 2 == 0
        value = np.where(active, 3., 1e8)
        gradient = least_squares_gradient(a, value, active)
        flux = diffusive_flux(a, np.ones(8), value, active)
        np.testing.assert_array_equal(gradient, np.zeros((8,3)))
        np.testing.assert_array_equal(flux, np.zeros(len(a['o'])))

    def test_conductivity_jump_has_exact_flux_across_a_mapping_kink(self):
        # Unweighted gradients mix the discontinuous normal derivatives and
        # produce a 1.4757% interface-flux error at every refinement level.
        # The coefficient-aware stencil must retain the exact unit flux.
        for size in (2, 4, 8, 16):
            with self.subTest(size=size):
                def mapped(p):
                    x, y, z = p/size
                    return np.array([x+.6*max(z-.5, 0), y, z])
                a = bricks((size, size, size), mapped)
                c, fc = a['centers'], a['face_centers']
                k = np.where(c[:,2] < .5, 1., 10.)
                value = np.where(c[:,2] < .5, c[:,2]-.5, (c[:,2]-.5)/10)
                bc = np.where(fc[:,2] < .5, fc[:,2]-.5, (fc[:,2]-.5)/10)
                active = np.ones(len(c), dtype=bool); fixed = a['n'] < 0
                gradient = least_squares_gradient(a, value, active, fixed, bc, k)
                expected_gradient = np.column_stack((np.zeros(len(c)), np.zeros(len(c)), 1/k))
                np.testing.assert_allclose(gradient, expected_gradient, rtol=1e-13, atol=1e-14)
                flux = diffusive_flux(a, k, value, active, fixed, bc)
                np.testing.assert_allclose(flux, -a['area_vectors'][:,2], rtol=1e-13, atol=1e-14)

    def test_single_cell_material_layers_recover_normal_and_tangential_gradients(self):
        coefficients = np.array([1., 100., .1])
        def mapped(p):
            x, y, z = p/np.array([4., 2., 3.])
            return np.array([x+.6*max(z-1/3, 0)-.8*max(z-2/3, 0), y, z])
        a = bricks((4,2,3), mapped)
        def potential(c):
            z = c[:,2]
            normal = np.minimum(z, 1/3)+np.clip(z-1/3, 0, 1/3)/100+np.maximum(z-2/3, 0)/.1
            return .3*c[:,0]-.2*c[:,1]+normal
        centers = a['centers']; layer = np.minimum((centers[:,2]*3).astype(int), 2)
        k = coefficients[layer]; active = np.ones(len(k), dtype=bool); fixed = a['n'] < 0
        value, bc = potential(centers), potential(a['face_centers'])
        expected_gradient = np.column_stack((np.full(len(k), .3), np.full(len(k), -.2), 1/k))
        gradient = least_squares_gradient(a, value, active, fixed, bc, k)
        np.testing.assert_allclose(gradient, expected_gradient, rtol=2e-12, atol=2e-13)
        flux = diffusive_flux(a, k, value, active, fixed, bc)
        expected_flux = -k[a['o']]*np.einsum('ij,ij->i', a['area_vectors'], expected_gradient[a['o']])
        np.testing.assert_allclose(flux, expected_flux, rtol=2e-12, atol=2e-13)

    def test_pressure_gradient_includes_the_inhomogeneous_driving_flux_jump(self):
        # H-k*grad(p) has a continuous unit normal component even though H,
        # conductivity and the normal pressure derivative each jump.
        for size in (2, 4, 8):
            with self.subTest(size=size):
                def mapped(p):
                    x, y, z = p/size
                    return np.array([x+.6*max(z-.5, 0), y, z])
                a = bricks((size,size,size), mapped)
                c, fc = a['centers'], a['face_centers']
                k = np.where(c[:,2] < .5, 1., 10.)
                H = np.column_stack((np.zeros(len(c)), np.zeros(len(c)), np.where(c[:,2] < .5, .3, .7)))
                def pressure(p):
                    derivative = np.where(p[:,2] < .5, -.7, -.03)
                    return .2*p[:,0]-.1*p[:,1]+derivative*(p[:,2]-.5)
                gradient = least_squares_gradient(a, pressure(c), np.ones(len(c), dtype=bool),
                    a['n'] < 0, pressure(fc), k, H)
                expected = np.column_stack((np.full(len(c), .2), np.full(len(c), -.1), (H[:,2]-1)/k))
                np.testing.assert_allclose(gradient, expected, rtol=1e-13, atol=1e-14)

    def test_channel_face_limiter_preserves_cell_inventories_and_bounds(self):
        a = bricks((3,2,2), lambda p: np.array([p[0]+.6*p[2], p[1], p[2]]))
        saturation = np.tile([0., .01, .98], 4); original = saturation.copy()
        channel = np.ones(len(saturation), dtype=bool)
        raw = least_squares_gradient(a, saturation, channel)
        limited = bounded_channel_gradient(a, saturation, channel)
        self.assertGreater(np.max(np.linalg.norm(raw-limited, axis=1)), .01)
        for side in (0,1):
            cells = a['o'] if side == 0 else a['n']
            idx = np.flatnonzero(cells >= 0); cells = cells[idx]
            delta = a['face_centers'][idx]-a['centers'][cells]
            normal = a['normal'][idx]
            tangent = delta-np.einsum('ij,ij->i', delta, normal)[:,None]*normal
            for displacement in (delta,tangent):
                face_value = saturation[cells]+np.einsum('ij,ij->i', limited[cells], displacement)
                self.assertGreaterEqual(face_value.min(), -1e-14)
                self.assertLessEqual(face_value.max(), .98+1e-14)
        np.testing.assert_array_equal(saturation, original)

    def test_written_tapered_mesh_has_exact_channel_volumes(self):
        from flowfield.problems.level1_small_continuous.p011.config import TaperedConfig, decode
        from flowfield.problems.level1_small_continuous.p011.geometry import (
            analytic_channel_volume, build_geometry, mesh,
        )
        config = TaperedConfig()
        # Opposing maximum tapers exercise the strongest transverse mapping.
        design = decode([0., 1., 1., 0.], config)
        with tempfile.TemporaryDirectory() as tmp:
            case = Path(tmp)
            mesh(case, build_geometry(design, config))
            a = mesh_arrays(case, design, config)
        for electrode, material in (('cathode', 1), ('anode', 7)):
            expected = analytic_channel_volume(design, electrode)
            actual = a['volumes'][a['material'] == material].sum()
            self.assertAlmostEqual(actual/expected, 1., places=11)
        self.assertTrue(np.all(a['do'] > 0))
        self.assertTrue(np.all(a['dn'][a['n'] >= 0] > 0))


if __name__ == '__main__':
    unittest.main()
