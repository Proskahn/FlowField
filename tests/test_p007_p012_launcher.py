"""Check campaign forwarding and fail-fast behavior without evaluating CFD."""

import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest


class P007P012LauncherTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.script = Path(__file__).resolve().parents[1] / 'scripts/p007_p012_constrained.sh'
        self.venv, self.foam, self.mpi = (self.root / name for name in ('venv', 'foam', 'mpi'))
        for directory in (self.venv / 'bin', self.foam / 'bin', self.mpi):
            directory.mkdir(parents=True)
        (self.venv / 'bin/activate').write_text(
            'export PATH="$FLOWFIELD_VENV/bin:$_OLD_VIRTUAL_PATH"\n')
        self.bashrc = self.foam / 'bashrc'
        self.bashrc.write_text('''[[ $# == 0 ]] || return 21
[[ $PATH == "$FLOWFIELD_TEST_MPI:$FLOWFIELD_VENV/bin:"* ]] || return 22
export WM_PROJECT_VERSION="${FLOWFIELD_TEST_VERSION:-v2312}"
export PATH="$FLOWFIELD_TEST_FOAM/bin:$PATH"
''')
        self.record = self.root / 'invocations.jsonl'
        self.output = self.root / 'output with spaces'
        code = '''import json, os, sys
from pathlib import Path
stage = ('cores' if '--physical-cores' in sys.argv else 'preflight') if sys.argv[1] == '-' else ('plan' if '--dry-run' in sys.argv else 'campaign')
with Path(os.environ['FLOWFIELD_TEST_RECORD']).open('a') as log:
    log.write(json.dumps({'stage': stage, 'args': sys.argv[1:], 'cpu': os.environ.get('FLOWFIELD_TEST_CPU'),
        'threads': {name: os.environ.get(name) for name in
            ['PYTHONUNBUFFERED', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
             'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS']}})+'\\n')
if stage == 'cores':
    print('2 4 6 8 10')
sys.exit(int(os.environ.get('FLOWFIELD_TEST_'+stage.upper()+'_EXIT', '0')))
'''
        self.executable(self.venv / 'bin/python',
            f'exec {shlex.quote(sys.executable)} -c {shlex.quote(code)} "$@"')
        self.executable(self.foam / 'bin/wmake', 'exit 0')
        self.executable(self.foam / 'bin/checkMesh', 'exit 0')
        self.executable(self.foam / 'bin/flock', 'exit 0')
        self.executable(self.foam / 'bin/taskset',
            '[[ "$1" == -c ]] || exit 31\nexport FLOWFIELD_TEST_CPU=$2\nshift 2\nexec "$@"')
        self.env = dict(os.environ, FLOWFIELD_VENV=str(self.venv),
            FLOWFIELD_OPENFOAM_BASHRC=str(self.bashrc), FLOWFIELD_TEST_MPI=str(self.mpi),
            FLOWFIELD_TEST_FOAM=str(self.foam), FLOWFIELD_TEST_RECORD=str(self.record),
            FLOWFIELD_MPI_MODULE='test/mpi', _OLD_VIRTUAL_PATH='/usr/bin:/bin')

    def tearDown(self):
        self.tmp.cleanup()

    def executable(self, path, body):
        path.write_text('#!/bin/bash\n' + body + '\n')
        path.chmod(0o755)

    def launch(self, *args, **env):
        setup = '''module() {
    [[ "$2" == test/mpi ]] || return 23
    if [[ "$1" == load ]]; then export PATH="$FLOWFIELD_TEST_MPI:$PATH"; fi
}
export -f module
exec bash "$@"
'''
        return subprocess.run(['bash', '-c', setup, 'bash', str(self.script),
            '--output', str(self.output), *args], env=dict(self.env, **env),
            capture_output=True, text=True, timeout=10)

    def records(self):
        return [json.loads(line) for line in self.record.read_text().splitlines()]

    def test_native_setup_matrix_and_campaign_exit_code(self):
        result = self.launch(FLOWFIELD_TEST_CAMPAIGN_EXIT='7')
        self.assertEqual(result.returncode, 7, result.stdout + result.stderr)
        records = self.records()
        self.assertEqual([item['stage'] for item in records], ['plan', 'preflight', 'campaign'])
        expected = ['-m', 'flowfield', 'benchmark', '--problems', 'P007', 'P012',
            '--optimizers', 'alcmaes', 'furbo', 'qnei', 'scbo', 'sres', '--regime', 'single',
            '--budget', '100', '--seeds', '42', '--backend', 'native', '--timeout', '1800',
            '--output', str(self.output)]
        self.assertEqual(records[0]['args'], expected + ['--dry-run'])
        self.assertEqual(records[2]['args'], expected)
        self.assertTrue(all(value == '1' for item in records for value in item['threads'].values()))

    def test_check_only_with_docker_skips_native_setup_and_campaign(self):
        self.bashrc.unlink()
        (self.foam / 'bin/checkMesh').unlink()
        result = self.launch('--backend', 'docker', '--check-only', '--budget', '20',
            '--seeds', '3', '5', '--problems', 'P012', '--no-ioh', '--cbo-batch-size', '2')
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        records = self.records()
        self.assertEqual([item['stage'] for item in records], ['plan', 'preflight'])
        self.assertEqual(records[1]['args'], ['-', 'docker', '1800', 'false', 'P012'])
        self.assertIn('--no-ioh', records[0]['args'])
        self.assertIn('No CFD or campaign directory was created', result.stdout)
        self.assertFalse(self.output.exists())

    def test_preflight_failure_stops_before_campaign(self):
        result = self.launch(FLOWFIELD_TEST_PREFLIGHT_EXIT='9')
        self.assertEqual(result.returncode, 9)
        self.assertEqual([item['stage'] for item in self.records()], ['plan', 'preflight'])
        self.assertFalse(self.output.exists())

    def test_plan_failure_stops_before_dependency_check(self):
        result = self.launch(FLOWFIELD_TEST_PLAN_EXIT='8')
        self.assertEqual(result.returncode, 8)
        self.assertEqual([item['stage'] for item in self.records()], ['plan'])
        self.assertFalse(self.output.exists())

    def test_existing_output_is_rejected_before_python(self):
        self.output.mkdir()
        result = self.launch('--check-only')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('Output already exists', result.stderr)
        self.assertFalse(self.record.exists())

    def test_missing_native_tool_stops_before_python(self):
        (self.foam / 'bin/wmake').unlink()
        result = self.launch()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('Missing wmake', result.stderr)
        self.assertFalse(self.record.exists())

    def test_unknown_option_is_rejected_before_python(self):
        result = self.launch('--optimizers', 'random')
        self.assertEqual(result.returncode, 2)
        self.assertIn('Unknown option', result.stderr)
        self.assertFalse(self.record.exists())

    def test_parallel_assigns_distinct_cores_and_forwards_individual_runs(self):
        result = self.launch('--parallel', '--budget', '200', '--seeds', '42', '43',
            '--timeout', '14400', '--failure-penalty', '1000000')
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        records = [item for item in self.records() if item['stage'] == 'campaign']
        self.assertEqual(len(records), 20)
        methods = ['alcmaes', 'furbo', 'qnei', 'scbo', 'sres']
        for method, cpu in zip(methods, ['2', '4', '6', '8', '10']):
            runs = [item for item in records if method in item['args']]
            self.assertEqual(len(runs), 4)
            self.assertTrue(all(item['cpu'] == cpu for item in runs))
            expected_order = [('P007', '42'), ('P007', '43'), ('P012', '42'), ('P012', '43')]
            actual_order = [(item['args'][item['args'].index('--problem')+1],
                             item['args'][item['args'].index('--seed')+1]) for item in runs]
            self.assertEqual(actual_order, expected_order)
            for item in runs:
                self.assertEqual(item['args'][:3], ['-m', 'flowfield', 'optimize'])
                self.assertIn('--ioh', item['args'])
                self.assertEqual(item['args'][item['args'].index('--budget')+1], '200')
                self.assertEqual(item['args'][item['args'].index('--timeout')+1], '14400')
                self.assertEqual(item['args'][item['args'].index('--failure-penalty')+1], '1000000')
            self.assertTrue((self.output / method / 'campaign.pid').read_text().strip().isdigit())
            self.assertIn('finished, exit 0', (self.output / method / 'campaign.log').read_text())
            self.assertTrue((self.output / method / f'p012-{method}-43.log').exists())

    def test_parallel_continues_after_failure_and_aggregates_exit(self):
        result = self.launch('--parallel', '--seeds', '42', '43', '--no-ioh',
            FLOWFIELD_TEST_CAMPAIGN_EXIT='7')
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        runs = [item for item in self.records() if item['stage'] == 'campaign']
        self.assertEqual(len(runs), 20)
        self.assertTrue(all('--ioh' not in item['args'] and '--no-ioh' not in item['args'] for item in runs))

    def test_parallel_check_only_discovers_cores_without_artifacts(self):
        result = self.launch('--parallel', '--check-only')
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual([item['stage'] for item in self.records()], ['plan', 'preflight', 'cores'])
        self.assertFalse(self.output.exists())
        self.assertFalse(Path(str(self.output) + '.lock').exists())

    def test_parallel_rejects_docker_before_python(self):
        result = self.launch('--parallel', '--backend', 'docker')
        self.assertEqual(result.returncode, 2)
        self.assertIn('Linux/native', result.stderr)
        self.assertFalse(self.record.exists())

    def test_preloaded_openfoam_needs_no_bashrc(self):
        self.bashrc.unlink()
        self.env.pop('FLOWFIELD_OPENFOAM_BASHRC')
        result = self.launch('--check-only', WM_PROJECT_VERSION='v2312',
            _OLD_VIRTUAL_PATH=f'{self.foam / "bin"}:/usr/bin:/bin')
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertFalse(self.output.exists())

    def test_parallel_cpu_preflight_failure_creates_no_artifacts(self):
        result = self.launch('--parallel', FLOWFIELD_TEST_CORES_EXIT='1')
        self.assertEqual(result.returncode, 1)
        self.assertFalse(self.output.exists())
        self.assertFalse(Path(str(self.output) + '.lock').exists())


if __name__ == '__main__':
    unittest.main()
