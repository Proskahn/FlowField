"""Manufactured diffusion checks for the production skew-mesh reconstruction."""
from importlib.metadata import distribution, PackageNotFoundError
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class P011NonOrthTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        compiler = shutil.which('c++') or shutil.which('clang++') or shutil.which('g++')
        if compiler is None:
            raise unittest.SkipTest('C++ compiler unavailable')
        try:
            eigen = Path(distribution('cmeel-eigen').locate_file('cmeel.prefix/include/eigen3'))
        except PackageNotFoundError as exc:
            raise unittest.SkipTest('Optional cmeel-eigen headers unavailable') from exc
        root = Path(__file__).resolve().parents[1]
        cls.temporary = tempfile.TemporaryDirectory(prefix='flowfield-p011-nonorth-')
        cls.addClassCleanup(cls.temporary.cleanup)
        cls.executable = Path(cls.temporary.name)/'p011-nonorth'
        built = subprocess.run([compiler, '-std=c++14', '-O2', '-Wall', '-Wextra',
            '-I', str(eigen), '-I', str(root/'src/flowfield/problems/level1_small_continuous/p011/solver'),
            str(root/'tests/openfoam/p011_nonorth.cpp'), '-o', str(cls.executable)],
            capture_output=True, text=True, timeout=120)
        if built.returncode:
            raise AssertionError('Manufactured test did not compile:\n'+built.stdout+built.stderr)

    def test_manufactured_solution_and_conservative_face_flux(self):
        for name in ('skew', 'constant', 'orthogonal', 'jacobian', 'heterogeneous'):
            with self.subTest(scenario=name):
                result = subprocess.run([str(self.executable), name], capture_output=True,
                                        text=True, timeout=20)
                self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
                self.assertIn(name+': passed', result.stdout)


if __name__ == '__main__':
    unittest.main()
