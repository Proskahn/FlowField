"""Independent physical checks of the diagnostic slab harness."""
import unittest
import numpy as np
from slab_resolution import parameters, reference, finite_volume


class SlabReferenceTests(unittest.TestCase):
    def test_linear_small_current_limit(self):
        p = parameters()
        actual, _ = reference(p, 1.)
        delta, sigma, length = (p[k] for k in ('linear_penetration_m','conductivity_S_m','thickness_m'))
        exact = delta/sigma/np.tanh(length/delta)
        self.assertAlmostEqual(actual['interface_loss_V']/exact, 1., delta=1e-6)

    def test_fv_convergence_and_graded_resolution(self):
        p = parameters();current = 9147.935114408465
        exact, solution = reference(p, current)
        uniform = [finite_volume(p,current,n,1.,solution) for n in (2,3,4,8,16,64)]
        errors = [row['interface_loss_V']-exact['interface_loss_V'] for row in uniform]
        self.assertTrue(all(a>b>0 for a,b in zip(errors,errors[1:])))
        self.assertLess(errors[-1]/exact['interface_loss_V'], .005)
        graded4 = finite_volume(p,current,4,8.,solution)
        self.assertLess(graded4['interface_loss_V']-exact['interface_loss_V'], .2*errors[2])
        graded64 = finite_volume(p,current,64,8.,solution)
        self.assertLess(abs(graded64['interface_loss_V']/exact['interface_loss_V']-1), .001)
        self.assertLess(abs(exact['interface_loss_V']-exact['semi_infinite_interface_loss_V']), 1e-8)
        for row in uniform+[graded4,graded64]:
            self.assertLess(abs(row['energy_balance_error_V']), 1e-10)
            self.assertAlmostEqual(row['integrated_current_A_m2']/current,1.,delta=1e-9)


if __name__ == '__main__': unittest.main()
