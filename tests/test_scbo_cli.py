"""SCBO tuning through CLI planning, execution and saved-option resume; no CFD."""

import argparse
import contextlib
import copy
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from flowfield import P003Problem
from flowfield.benchmarking.planning import plan_benchmark
from flowfield.benchmarking.runner import main as benchmark_main
from flowfield.optimization.cli import main, _saved_options
from flowfield.optimization.constrained import constrained_settings


TUNING = dict(scbo_length_initial=.02, scbo_length_min=.0001,
              scbo_length_max=.08, scbo_failure_tolerance=3)
FLAGS = [word for key, value in TUNING.items() for word in ('--'+key.replace('_', '-'), str(value))]
AVAILABLE = all(importlib.util.find_spec(name) for name in ('numpy', 'torch', 'botorch', 'gpytorch'))


class SCBOCLIPlanningTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def plan(self, entry, arguments):
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream):
            self.assertEqual(entry(arguments), 0)
        return json.loads(stream.getvalue())

    def test_both_clis_describe_resolved_tuning_before_any_cfd(self):
        with patch.object(P003Problem, 'preflight', side_effect=AssertionError('No preflight')), \
                patch.object(P003Problem, 'evaluate_raw', side_effect=AssertionError('No CFD')):
            plan = self.plan(main, ['--problem', 'P003', '--optimizer', 'scbo', '--budget', '100',
                '--output', str(self.root/'optimize'), '--dry-run', *FLAGS])
            settings = plan['problems'][0]['optimizer_settings']
            self.assertEqual(settings, constrained_settings('scbo', **TUNING))
            plan = self.plan(benchmark_main, ['--problem', 'P003', '--optimizers', 'scbo',
                '--seeds', '42', '43', '44', '45', '46', '--budget', '100',
                '--output', str(self.root/'benchmark'), '--dry-run', *FLAGS])
            self.assertEqual(plan['instances'][0]['dimension'], 2145)
            self.assertEqual(plan['run_count'], 5)
            self.assertEqual(plan['instances'][0]['optimizer_settings']['scbo'], settings)
            self.assertEqual({key: plan['optimizer_options']['scbo'][key] for key in TUNING}, TUNING)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_mixed_campaign_routes_scbo_controls_only_to_scbo(self):
        plan = self.plan(benchmark_main, ['--problem', 'P003', '--optimizers', 'sres', 'scbo',
            '--seeds', '42', '43', '44', '45', '46', '--budget', '100',
            '--population', '4', '--sigma', '.003', '--initialization', 'p003-local',
            '--output', str(self.root/'mixed'), '--dry-run', *FLAGS])
        self.assertEqual(plan['run_count'], 10)
        self.assertEqual(plan['maximum_attempts'], 1000)
        selected = plan['optimizer_options']
        self.assertEqual(selected['sres']['sigma'], .003)
        self.assertFalse(set(TUNING) & selected['sres'].keys())
        self.assertNotIn('sigma', selected['scbo'])
        self.assertEqual({key: selected['scbo'][key] for key in TUNING}, TUNING)
        settings = plan['instances'][0]['optimizer_settings']
        self.assertEqual(settings['sres']['sigma_initial'], .003)
        self.assertEqual(settings['scbo']['length_initial'], .02)
        self.assertEqual(settings['scbo']['failure_tolerance'], 3)
        self.assertEqual(settings['sres']['shared_initialization'], settings['scbo']['shared_initialization'])

    def test_non_scbo_and_invalid_controls_fail_before_output(self):
        for entry, selection in ((main, ['--optimizer', 'sres']),
                                 (main, ['--optimizer', 'qnei']),
                                 (benchmark_main, ['--optimizers', 'sres', '--seeds', '42']),
                                 (benchmark_main, ['--optimizers', 'qnei', '--seeds', '42'])):
            with self.subTest(entry=entry, selection=selection), contextlib.redirect_stderr(io.StringIO()), \
                    self.assertRaises(SystemExit) as error:
                entry(['--problem', 'P003', *selection, '--output', str(self.root/'wrong'),
                       '--scbo-length-initial', '.02', '--dry-run'])
            self.assertEqual(error.exception.code, 1)
        for options in (['--scbo-length-initial', 'nan'], ['--scbo-failure-tolerance', '0'],
                        ['--scbo-length-initial', '.02', '--scbo-length-min', '.03']):
            with self.subTest(options=options), contextlib.redirect_stderr(io.StringIO()), \
                    self.assertRaises(SystemExit) as error:
                main(['--problem', 'P003', '--optimizer', 'scbo', '--output', str(self.root/'invalid'),
                      '--dry-run', *options])
            self.assertEqual(error.exception.code, 1)
        with self.assertRaises(ValueError):
            plan_benchmark(problems=['P003'], optimizers=['sres'], seeds=[42], budget=100,
                           optimizer_options={'sres': TUNING})
        self.assertEqual(list(self.root.iterdir()), [])

    def test_unspecified_controls_preserve_native_plan_and_saved_schema(self):
        plan = self.plan(benchmark_main, ['--problem', 'P003', '--optimizers', 'scbo',
            '--seeds', '42', '--output', str(self.root/'native'), '--dry-run'])
        self.assertNotIn('optimizer_settings', plan['instances'][0])
        self.assertFalse(set(TUNING) & plan['optimizer_options']['scbo'].keys())
        captured = {}
        def capture(args):
            captured.update(vars(args))
            return 0
        with patch('flowfield.optimization.cli._run_suite', side_effect=capture):
            self.assertEqual(main(['--problem', 'P003', '--optimizer', 'scbo',
                                   '--output', str(self.root/'native')]), 0)
        args = argparse.Namespace(**captured)
        native = _saved_options(args)
        self.assertFalse(set(TUNING) & native.keys())
        tuned = copy.deepcopy(args)
        for key, value in TUNING.items():
            setattr(tuned, key, value)
        self.assertEqual(_saved_options(tuned), native | TUNING)

    def test_tuned_planning_does_not_import_optional_packages(self):
        source = str(Path(__file__).resolve().parents[1]/'src')
        code = '''
import contextlib, io, sys
sys.path.insert(0, sys.argv[1])
from flowfield.optimization.cli import main
from flowfield.benchmarking.runner import main as benchmark
flags=['--scbo-length-initial','.02','--scbo-length-min','.0001',
       '--scbo-length-max','.08','--scbo-failure-tolerance','3']
with contextlib.redirect_stdout(io.StringIO()):
    main(['--problem','P003','--optimizer','scbo','--output',sys.argv[2], '--dry-run',*flags])
    benchmark(['--problem','P003','--optimizers','sres','scbo','--seeds','42',
               '--initialization','p003-local','--output',sys.argv[2],'--dry-run',*flags])
assert not {'numpy','torch','botorch','gpytorch','cma'} & set(sys.modules)
'''
        child = subprocess.run([sys.executable, '-S', '-c', code, source, str(self.root/'no-imports')],
                               capture_output=True, text=True)
        self.assertEqual(child.returncode, 0, child.stderr)
        self.assertFalse((self.root/'no-imports').exists())


@unittest.skipUnless(AVAILABLE, 'optional constrained BO dependencies unavailable')
class SCBOCLIResumeTests(unittest.TestCase):
    def test_real_preflight_execution_and_resume_restore_tuning(self):
        from test_local_initialization_runner import SyntheticP003
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            before, after, reference = SyntheticP003(), SyntheticP003(), SyntheticP003()
            controls = ['--problem', 'P003', '--optimizer', 'scbo', '--initialization', 'p003-local',
                '--initialization-points', '4', '--cbo-initial-points', '4', '--cbo-candidates', '16',
                '--cbo-batch-size', '2', '--cbo-mc-samples', '16', *FLAGS]
            def execute(problem, arguments):
                with patch('flowfield.optimization.cli._make_problem', return_value=problem), \
                        patch('flowfield.optimization.cli.Runtime.resolve', return_value={}), \
                        contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    self.assertEqual(main(arguments), 0)
            execute(before, [*controls, '--budget', '5', '--output', str(root/'resumed')])
            options = json.loads((root/'resumed/run-options.json').read_text())
            self.assertEqual({key: options[key] for key in TUNING}, TUNING)
            execute(after, ['--resume', '--extend-budget', '8', '--output', str(root/'resumed')])
            execute(reference, [*controls, '--budget', '8', '--output', str(root/'reference')])
            self.assertEqual(before.calls+after.calls, reference.calls)
            manifest = json.loads((root/'resumed/P003/experiment.json').read_text())
            self.assertEqual(manifest['optimizer_settings']['length_initial'], .02)
            self.assertEqual(manifest['optimizer_settings']['length_min'], .0001)
            self.assertEqual(manifest['optimizer_settings']['length_max'], .08)
            self.assertEqual(manifest['optimizer_settings']['failure_tolerance'], 3)
            rejected = SyntheticP003()
            with patch('flowfield.optimization.cli._make_problem', return_value=rejected), \
                    contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main(['--resume', '--extend-budget', '9', '--scbo-length-initial', '.01',
                      '--output', str(root/'resumed')])
            self.assertEqual(rejected.calls, [])


if __name__ == '__main__':
    unittest.main()
