"""P011 entry points must work without importing another problem's package."""
import os
from pathlib import Path
import subprocess
import sys
import unittest


class P011StartupTests(unittest.TestCase):
    def test_direct_checkout_entry_points_do_not_import_p006(self):
        source = Path(__file__).resolve().parents[1] / 'src'
        script = r'''
import contextlib
import importlib.abc
import io
import json
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

class NoP006(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if 'p006' in fullname.split('.'):
            raise AssertionError('P011 imported unrelated package: ' + fullname)

sys.meta_path.insert(0, NoP006())
from flowfield.registry import create_problem
from flowfield.optimization.cli import main as optimize
from flowfield.benchmarking.runner import main as benchmark
from flowfield.problems.level1_small_continuous.p011 import runtime
from flowfield.problems.level1_small_continuous.p010 import runtime as p010_runtime
from flowfield.runtime import _run_command
assert runtime._run_command is p010_runtime._run_command is _run_command
problem = create_problem('P011')
# Eigen availability has its own installation check; preserve real preflight
# imports so a dry-run alone cannot conceal the missing problem dependency.
with patch.object(runtime, 'eigen_headers', return_value=(Path('.'), {})) as eigen:
    problem.preflight()
    eigen.assert_called_once()
assert problem.case_definition.name == 'P011'
from flowfield.stability.profiles import experiments
jobs, unsupported = experiments('P011', problem.config, ['mesh', 'numerics'])
assert len(jobs) == 4 and not unsupported
with tempfile.TemporaryDirectory() as tmp:
    output = Path(tmp) / 'unused'
    for regime, methods in (
        ('single', ['turbo', 'cmaes', 'random', 'bo', 'lqcmaes', 'pso', 'de']),
        ('multi', ['random', 'nsga2', 'qlognehvi', 'qlognparego']),
    ):
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream):
            assert benchmark(['--problem', 'P011', '--regime', regime,
                '--optimizers', *methods, '--seeds', '42', '43', '44', '45', '46',
                '--budget', '100', '--population', '10', '--dry-run',
                '--output', str(output)]) == 0
        plan = json.loads(stream.getvalue())
        assert plan['run_count'] == 5 * len(methods)
        assert plan['budget'] == 100
    for mesh in ('coarse', 'medium', 'fine'):
        with contextlib.redirect_stdout(io.StringIO()):
            assert optimize(['--problem', 'P011', '--optimizer', 'cmaes',
                '--mesh', mesh, '--budget', '100', '--dry-run',
                '--output', str(output)]) == 0
    assert not output.exists()
'''
        result = subprocess.run([sys.executable, '-c', script],
            env=dict(os.environ, PYTHONPATH=str(source)), capture_output=True,
            text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == '__main__':
    unittest.main()
