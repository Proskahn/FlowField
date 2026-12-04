"""Independent Darcy slab solutions and legacy mobility negative controls."""
from pathlib import Path
import shutil
import subprocess
import tempfile
from types import SimpleNamespace
import unittest


class P011DarcyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        compiler = shutil.which('c++') or shutil.which('clang++') or shutil.which('g++')
        if compiler is None:
            raise unittest.SkipTest('C++ compiler unavailable')
        root = Path(__file__).resolve().parents[1]
        cls.temporary = tempfile.TemporaryDirectory(prefix='flowfield-p011-darcy-')
        cls.addClassCleanup(cls.temporary.cleanup)
        cls.executable = Path(cls.temporary.name)/'p011-darcy'
        result = subprocess.run([compiler, '-std=c++14', '-O2', '-Wall', '-Wextra',
            '-I', str(root/'src/flowfield/problems/level1_small_continuous/p011/solver'),
            str(root/'tests/openfoam/p011_darcy.cpp'), '-o', str(cls.executable)],
            capture_output=True, text=True, timeout=120)
        if result.returncode:
            raise AssertionError('Darcy slab test did not compile:\n'+result.stdout+result.stderr)

    def scenario(self, name):
        result = subprocess.run([str(self.executable), name], capture_output=True,
                                text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
        self.assertIn(name+': passed', result.stdout)

    def test_gas_slab_flux_obeys_darcy_law_at_fixed_permeability_for_each_porosity(self):
        self.scenario('gas')

    def test_liquid_slab_flux_obeys_relative_permeability_darcy_law(self):
        self.scenario('liquid')

    def test_layered_slab_flux_matches_analytic_series_resistance(self):
        self.scenario('layered')

    def test_explicit_legacy_mode_exposes_the_previous_flux_error(self):
        self.scenario('legacy')

    def test_invalid_material_porosity_is_rejected(self):
        self.scenario('invalid')

    def test_independent_saved_field_audit_uses_superficial_liquid_mobility(self):
        import numpy as np
        from flowfield.problems.level1_small_continuous.p011.metrics import porous_base_mobility
        permeability = np.array([1.76e-11, 1.76e-11, 1.76e-11])
        porosity = np.array([.2, .4, .7])
        viscosity = .000404
        config = SimpleNamespace(porous_mobility_model='darcy_superficial')
        mobility = porous_base_mobility(permeability, porosity, viscosity, config)
        # A supplied pressure gradient acts over total area: no eps factor.
        observed_flux = mobility * .2**3 * 2e-6 * 15/.01
        expected_flux = 1.76e-11*.2**3*2e-6*15/(viscosity*.01)
        np.testing.assert_allclose(observed_flux, expected_flux, rtol=2e-15, atol=0.)
        old = porous_base_mobility(permeability, porosity, viscosity, SimpleNamespace())
        np.testing.assert_allclose(old/mobility, 1/porosity**2, rtol=2e-15, atol=0.)
        explicit = SimpleNamespace(porous_mobility_model='legacy_porosity_squared')
        np.testing.assert_array_equal(old, porous_base_mobility(permeability, porosity, viscosity, explicit))


if __name__ == '__main__':
    unittest.main()
