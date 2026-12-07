"""Conservation and dry-cell tests for production liquid-face coefficients."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class P011LiquidTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        compiler = shutil.which('c++') or shutil.which('clang++') or shutil.which('g++')
        if compiler is None:
            raise unittest.SkipTest('C++ compiler unavailable')
        root = Path(__file__).resolve().parents[1]
        cls.temporary = tempfile.TemporaryDirectory(prefix='flowfield-p011-liquid-')
        cls.addClassCleanup(cls.temporary.cleanup)
        cls.executable = Path(cls.temporary.name)/'p011-liquid'
        built = subprocess.run([compiler, '-std=c++14', '-O2', '-Wall', '-Wextra',
            '-I', str(root/'src/flowfield/problems/level1_small_continuous/p011/solver'),
            str(root/'tests/openfoam/p011_liquid.cpp'), '-o', str(cls.executable)],
            capture_output=True, text=True, timeout=120)
        if built.returncode:
            raise AssertionError('Liquid test did not compile:\n'+built.stdout+built.stderr)

    def scenario(self, name):
        result = subprocess.run([str(self.executable), name], capture_output=True,
                                text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
        self.assertIn(name+': passed', result.stdout)

    def test_dry_cells_accept_water_without_stalling_and_preserve_total_inventory(self):
        self.scenario('dry')

    def test_unlimited_affine_dispersion_reproduces_corrected_flux(self):
        self.scenario('affine')

    def test_bounded_face_values_and_scale_free_coefficients(self):
        self.scenario('bounds')

    def test_darcy_picard_coefficients_retain_the_nonlinear_fixed_point(self):
        self.scenario('darcy')

    def test_stiff_nonlinear_capillary_pair_converges_without_a_donor_picard_cycle(self):
        self.scenario('stiff')


if __name__ == '__main__':
    unittest.main()
