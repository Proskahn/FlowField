"""Standalone barycentric face identities and momentum/enthalpy invariants."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class P011MixtureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        compiler = shutil.which('c++') or shutil.which('clang++') or shutil.which('g++')
        if compiler is None:
            raise unittest.SkipTest('C++ compiler unavailable')
        root = Path(__file__).resolve().parents[1]
        cls.temporary = tempfile.TemporaryDirectory(prefix='flowfield-p011-mixture-')
        cls.addClassCleanup(cls.temporary.cleanup)
        cls.executable = Path(cls.temporary.name)/'p011-mixture'
        result = subprocess.run([compiler, '-std=c++14', '-O2', '-Wall', '-Wextra',
            '-I', str(root/'src/flowfield/problems/level1_small_continuous/p011/solver'),
            str(root/'tests/openfoam/p011_mixture.cpp'), '-o', str(cls.executable)],
            capture_output=True, text=True, timeout=120)
        if result.returncode:
            raise AssertionError('Mixture identity test did not compile:\n'+result.stdout+result.stderr)

    def scenario(self, name):
        result = subprocess.run([str(self.executable), name], capture_output=True,
                                text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
        self.assertIn(name+': passed', result.stdout)

    def test_binary_diffusion_has_zero_mass_frame_weighted_sum(self):
        self.scenario('binary')

    def test_ternary_dependent_species_preserves_mass_and_molar_fluxes(self):
        self.scenario('ternary')

    def test_counterdiffusion_permits_opposing_mass_and_molar_directions(self):
        self.scenario('counterdiffusion')

    def test_uniform_composition_recovers_unmodified_advection(self):
        self.scenario('uniform')

    def test_paired_reaction_and_crossover_sources_conserve_total_mass(self):
        self.scenario('sources')

    def test_comoving_source_preserves_constant_velocity_and_matrix_signs(self):
        self.scenario('comoving')

    def test_diffusive_sensible_heat_and_reference_shift_identity(self):
        self.scenario('enthalpy')

    def test_legacy_mass_and_heat_formulas_are_preserved(self):
        self.scenario('legacy')

    def test_invalid_mixture_mass_and_unclosed_diffusion_are_rejected(self):
        self.scenario('invalid')


if __name__ == '__main__':
    unittest.main()
