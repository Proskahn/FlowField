"""Exercise the Linux campaign launcher with fake tools; never run CFD."""

import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import time
import unittest


class P003ConstrainedLauncherTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.script = Path(__file__).resolve().parents[1] / 'scripts/p003_constrained_local.sh'
        self.venv, self.foam, self.mpi, self.bin = [self.root / name for name in ('venv', 'foam', 'mpi', 'bin')]
        self.records, self.runs = self.root / 'records', self.root / 'runs with spaces'
        for directory in (self.venv / 'bin', self.foam / 'bin', self.mpi, self.bin, self.records):
            directory.mkdir(parents=True)
        (self.venv / 'bin/activate').write_text(
            'export PATH="$FLOWFIELD_VENV/bin:$FLOWFIELD_TEST_BIN:/usr/bin:/bin"\n')
        self.bashrc = self.foam / 'bashrc'
        self.bashrc.write_text('''[[ $# == 0 ]] || return 21
[[ $- != *e* && $- != *u* ]] || return 22
[[ $PATH == "$FLOWFIELD_TEST_MPI:$FLOWFIELD_VENV/bin:"* ]] || return 23
export WM_PROJECT_VERSION="${FLOWFIELD_TEST_VERSION:-v2312}"
export PATH="$FLOWFIELD_TEST_FOAM/bin:$PATH"
''')
        # Execute the launcher's real CPU selector against a simulated Linux
        # topology, including affinity and sibling-thread rejection.
        self.python_executable(self.venv / 'bin/python', '''
import os, re, sys
from pathlib import Path
code = int(os.environ.get('FLOWFIELD_TEST_CORE_EXIT', '0'))
if code:
    sys.exit(code)
os.sched_getaffinity = lambda pid: {int(cpu) for cpu in
    os.environ.get('FLOWFIELD_TEST_ALLOWED_CPUS', '2 4 6 8 10').split()}
original_read_text = Path.read_text
def read_text(path, *args, **kwargs):
    if str(path).startswith('/sys/devices/system/cpu/'):
        cpu = int(re.search(r'/cpu([0-9]+)/', str(path)).group(1))
        return '0' if path.name == 'physical_package_id' else str(cpu//2)
    return original_read_text(path, *args, **kwargs)
Path.read_text = read_text
sys.argv = sys.argv[1:]
exec(compile(sys.stdin.read(), '<launcher CPU selector>', 'exec'))
''')
        self.executable(self.foam / 'bin/wmake', 'exit 0')
        self.executable(self.foam / 'bin/checkMesh', 'exit "${FLOWFIELD_TEST_CHECK_EXIT:-0}"')
        self.executable(self.bin / 'taskset', '''[[ $1 == -c ]] || exit 24
export FLOWFIELD_TEST_PINNED_CPU="$2"
shift 2
exec "$@"
''')
        self.python_executable(self.venv / 'bin/flowfield-benchmark', '''
import json, os, sys
from pathlib import Path
args = sys.argv[1:]
assert os.environ.get('WM_PROJECT_VERSION') in ('2312', 'v2312')
records = Path(os.environ['FLOWFIELD_TEST_RECORDS'])
dry = '--dry-run' in args
method = args[args.index('--optimizers')+1]
payload = dict(args=args, cpu=os.environ.get('FLOWFIELD_TEST_PINNED_CPU'),
               threads={k:os.environ.get(k) for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')})
if dry:
    with (records/'plans.jsonl').open('a') as f:
        f.write(json.dumps(payload)+'\\n')
    print(json.dumps(dict(run_count=5, maximum_attempts=500)))
    sys.exit(int(os.environ.get('FLOWFIELD_TEST_PLAN_EXIT', '0')))
assert (records/'smoke.json').is_file(), 'optimizer started before baseline check'
assert int(os.environ.get('FLOWFIELD_TEST_SMOKE_EXIT', '0')) == 0
(records/(method+'.json')).write_text(json.dumps(payload))
print(method+' launched')
''')
        self.python_executable(self.venv / 'bin/flowfield-p003', '''
import json, os, sys
from pathlib import Path
args = sys.argv[1:]
assert os.environ.get('WM_PROJECT_VERSION') in ('2312', 'v2312')
records = Path(os.environ['FLOWFIELD_TEST_RECORDS'])
(records/'smoke.json').write_text(json.dumps(args))
output = Path(args[args.index('--output')+1])
output.mkdir(parents=True)
code = int(os.environ.get('FLOWFIELD_TEST_SMOKE_EXIT', '0'))
(output/'smoke.json').write_text(json.dumps(dict(status='passed' if code == 0 else 'failed')))
print('synthetic baseline '+('passed' if code == 0 else 'failed'))
sys.exit(code)
''')
        self.env = dict(os.environ, FLOWFIELD_VENV=str(self.venv),
            FLOWFIELD_OPENFOAM_BASHRC=str(self.bashrc), FLOWFIELD_MPI_MODULE='test/mpi',
            FLOWFIELD_RUNS_DIR=str(self.runs), FLOWFIELD_TEST_BIN=str(self.bin),
            FLOWFIELD_TEST_MPI=str(self.mpi), FLOWFIELD_TEST_FOAM=str(self.foam),
            FLOWFIELD_TEST_RECORDS=str(self.records), PATH='/usr/bin:/bin')

    def executable(self, path, body):
        path.write_text('#!/bin/bash\n'+body+'\n')
        path.chmod(0o755)

    def python_executable(self, path, code):
        self.executable(path, f'exec {shlex.quote(sys.executable)} -c {shlex.quote(code)} "$@"')

    def launch(self, *args, **env):
        # An already defined module command is inherited, like an HPC login shell.
        setup = '''module() {
    [[ "$2" == test/mpi ]] || return 25
    if [[ "$1" == load ]]; then export PATH="$FLOWFIELD_TEST_MPI:$PATH"; fi
}
export -f module
exec bash "$@"
'''
        return subprocess.run(['bash', '-c', setup, 'bash', str(self.script), *args],
            env=dict(self.env, **env), capture_output=True, text=True, timeout=15)

    def assert_no_evaluations(self):
        self.assertFalse((self.records / 'smoke.json').exists())
        for method in ('alcmaes', 'sres', 'furbo', 'scbo', 'qnei'):
            self.assertFalse((self.records / (method+'.json')).exists())

    def test_help_and_sourcing_do_not_run_setup_or_close_parent(self):
        result = self.launch('--help', FLOWFIELD_OPENFOAM_BASHRC='/missing/openfoam/bashrc')
        self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
        self.assertIn('--check-only', result.stdout)
        parent = subprocess.run(['bash', '-euc',
            'source "$1"; printf "PARENT_SURVIVED\\n"', 'bash', str(self.script)],
            env=self.env, capture_output=True, text=True, timeout=5)
        self.assertEqual(parent.returncode, 0, parent.stdout+parent.stderr)
        self.assertIn('Run with bash', parent.stdout+parent.stderr)
        self.assertIn('PARENT_SURVIVED', parent.stdout)
        self.assert_no_evaluations()

    def test_missing_openfoam_stops_child_and_keeps_parent_open(self):
        parent = subprocess.run(['bash', '-euc',
            'if bash "$1"; then exit 31; else printf "PARENT_SURVIVED\\n"; fi',
            'bash', str(self.script)],
            env=dict(self.env, FLOWFIELD_OPENFOAM_BASHRC='/missing/openfoam/bashrc'),
            capture_output=True, text=True, timeout=5)
        self.assertEqual(parent.returncode, 0, parent.stdout+parent.stderr)
        self.assertIn('/missing/openfoam/bashrc', parent.stdout+parent.stderr)
        self.assertIn('PARENT_SURVIVED', parent.stdout)
        self.assert_no_evaluations()
        self.assertFalse(self.runs.exists())

    def test_check_only_validates_environment_and_plan_without_cfd(self):
        result = self.launch('--check-only')
        self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
        self.assertTrue((self.records / 'plans.jsonl').exists())
        self.assert_no_evaluations()
        self.assertFalse(self.runs.exists())

    def test_tuned_check_only_accepts_both_flag_orders_and_only_two_cores(self):
        for args in (('--tuned-sres-scbo', '--check-only'), ('--check-only', '--tuned-sres-scbo')):
            with self.subTest(args=args):
                result = self.launch(*args, FLOWFIELD_TEST_ALLOWED_CPUS='2 4')
                self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
                plan = json.loads((self.records/'plans.jsonl').read_text().splitlines()[-1])['args']
                start = plan.index('--optimizers')+1
                self.assertEqual(plan[start:start+2], ['sres', 'scbo'])
                self.assertEqual(plan[plan.index('--sigma')+1], '0.003')
                self.assertEqual(plan[plan.index('--scbo-failure-tolerance')+1], '3')
                self.assert_no_evaluations()
                self.assertFalse(self.runs.exists())

    def test_alcmaes_check_only_accepts_one_core_and_default_or_custom_sigma(self):
        cases = (
            (('--alcmaes-only', '--check-only'), '0.003'),
            (('--check-only', '--alcmaes-only'), '0.003'),
            (('--alcmaes-only', '--sigma', '0.005', '--check-only'), '0.005'),
            (('--sigma', '0.005', '--check-only', '--alcmaes-only'), '0.005'),
        )
        for args, sigma in cases:
            with self.subTest(args=args):
                result = self.launch(*args, FLOWFIELD_TEST_ALLOWED_CPUS='8')
                self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
                plan = json.loads((self.records/'plans.jsonl').read_text().splitlines()[-1])['args']
                start = plan.index('--optimizers')+1
                stop = next((i for i in range(start, len(plan)) if plan[i].startswith('--')), len(plan))
                self.assertEqual(plan[start:stop], ['alcmaes'])
                self.assertEqual(plan[plan.index('--sigma')+1], sigma)
                self.assertEqual(plan[plan.index('--population')+1], '4')
                self.assertFalse(any(arg.startswith('--scbo-') for arg in plan))
                self.assert_no_evaluations()
                self.assertFalse(self.runs.exists())

    def test_alcmaes_invalid_profile_or_missing_sigma_fails_before_setup(self):
        cases = (
            ('--sigma', '0.005'),
            ('--tuned-sres-scbo', '--sigma', '0.005'),
            ('--alcmaes-only', '--tuned-sres-scbo'),
            ('--tuned-sres-scbo', '--alcmaes-only'),
            ('--sigma',),
            ('--alcmaes-only', '--sigma'),
            ('--alcmaes-only', '--sigma', '--check-only'),
        )
        for args in cases:
            with self.subTest(args=args):
                result = self.launch(*args, FLOWFIELD_OPENFOAM_BASHRC='/missing/openfoam/bashrc')
                self.assertNotEqual(result.returncode, 0, result.stdout+result.stderr)
                self.assertNotIn('/missing/openfoam/bashrc', result.stdout+result.stderr)
                self.assertIn('--sigma' if '--sigma' in args else '--alcmaes-only', result.stderr)
                self.assertFalse((self.records/'plans.jsonl').exists())
                self.assert_no_evaluations()
                self.assertFalse(self.runs.exists())

    def test_cpu_overrides_reject_wrong_count_disallowed_and_sibling_cpus(self):
        for cpus in ('2', '2 2', '2 4 6', '2 99', '2 3', '2 x', ''):
            with self.subTest(cpus=cpus):
                result = self.launch('--tuned-sres-scbo', FLOWFIELD_CPUS=cpus,
                                     FLOWFIELD_TEST_ALLOWED_CPUS='2 3 4 6 8 10')
                self.assertNotEqual(result.returncode, 0, result.stdout+result.stderr)
                self.assertIn('FLOWFIELD_CPUS', result.stderr)
                self.assert_no_evaluations()
                self.assertFalse(self.runs.exists())

    def test_bad_runtime_core_selection_or_plan_stops_before_cfd(self):
        for options in ({'FLOWFIELD_TEST_VERSION': 'v2406'},
                        {'FLOWFIELD_TEST_CHECK_EXIT': '127'},
                        {'FLOWFIELD_TEST_CORE_EXIT': '1'},
                        {'FLOWFIELD_TEST_PLAN_EXIT': '2'}):
            with self.subTest(options=options):
                result = self.launch(**options)
                self.assertNotEqual(result.returncode, 0, result.stdout+result.stderr)
                self.assert_no_evaluations()

    def test_missing_wmake_stops_before_any_evaluation(self):
        (self.foam / 'bin/wmake').unlink()
        result = self.launch()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('wmake', result.stdout+result.stderr)
        self.assert_no_evaluations()

    def test_failed_baseline_never_launches_optimizers(self):
        result = self.launch(FLOWFIELD_TEST_SMOKE_EXIT='9')
        self.assertNotEqual(result.returncode, 0)
        self.assertTrue((self.records / 'smoke.json').exists())
        for method in ('alcmaes', 'sres', 'furbo', 'scbo', 'qnei'):
            self.assertFalse((self.records / (method+'.json')).exists())

    def test_success_launches_five_separate_pinned_jobs_with_exact_budget(self):
        result = self.launch()
        self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
        methods = ('alcmaes', 'sres', 'furbo', 'scbo', 'qnei')
        deadline = time.monotonic()+5
        while not all((self.records / (method+'.json')).is_file() for method in methods):
            if time.monotonic() >= deadline:
                self.fail('Background fake jobs did not all start: '+result.stdout+result.stderr)
            time.sleep(.02)
        folders = list(self.runs.iterdir())
        self.assertEqual(len(folders), 1)
        campaign = folders[0]
        cpus = set()
        for method in methods:
            payload = json.loads((self.records / (method+'.json')).read_text())
            args = payload['args']
            cpus.add(payload['cpu'])
            self.assertEqual(payload['threads'], dict(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1'))
            for flag, value in (('--problem', 'P003'), ('--budget', '100'), ('--initialization', 'p003-local'),
                                ('--initialization-points', '10'), ('--initialization-radius', '0.003'),
                                ('--initialization-offset', '0.001'), ('--backend', 'native'),
                                ('--failure-penalty', '1000000'), ('--cbo-initial-points', '10')):
                self.assertEqual(args[args.index(flag)+1], value, (method, flag))
            self.assertEqual(args[args.index('--seeds')+1:args.index('--seeds')+6], ['42', '43', '44', '45', '46'])
            self.assertEqual(Path(args[args.index('--output')+1]), campaign/method)
            self.assertNotIn('--dimension', args)
            if method in ('alcmaes', 'sres'):
                self.assertEqual(args[args.index('--population')+1], '4')
                self.assertEqual(args[args.index('--sigma')+1], '0.1')
            else:
                self.assertNotIn('--population', args)
                self.assertNotIn('--sigma', args)
            self.assertTrue((campaign/(method+'.log')).exists())
            self.assertGreater(int((campaign/(method+'.pid')).read_text()), 0)
        self.assertEqual(cpus, {'2', '4', '6', '8', '10'})
        self.assertTrue((campaign/'cpu-map.tsv').is_file())

    def test_tuned_launches_only_sres_scbo_with_separate_controls_and_cpu_override(self):
        result = self.launch('--tuned-sres-scbo', FLOWFIELD_CPUS='8 10')
        self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
        deadline = time.monotonic()+5
        while not all((self.records/(method+'.json')).is_file() for method in ('sres', 'scbo')):
            if time.monotonic() >= deadline:
                self.fail('Tuned background fake jobs did not start: '+result.stdout+result.stderr)
            time.sleep(.02)
        campaign, = self.runs.iterdir()
        self.assertTrue(campaign.name.startswith('constrained-local-tuned-'))
        for method in ('alcmaes', 'furbo', 'qnei'):
            self.assertFalse((self.records/(method+'.json')).exists())
            self.assertFalse((campaign/(method+'.pid')).exists())
        for method, cpu in (('sres', '8'), ('scbo', '10')):
            payload = json.loads((self.records/(method+'.json')).read_text())
            args = payload['args']
            self.assertEqual(payload['cpu'], cpu)
            for flag, value in (('--problem', 'P003'), ('--budget', '100'), ('--initialization', 'p003-local'),
                                ('--initialization-points', '10'), ('--initialization-radius', '0.003'),
                                ('--initialization-offset', '0.001'), ('--failure-penalty', '1000000')):
                self.assertEqual(args[args.index(flag)+1], value)
            self.assertEqual(args[args.index('--seeds')+1:args.index('--seeds')+6], ['42', '43', '44', '45', '46'])
            self.assertEqual(Path(args[args.index('--output')+1]), campaign/method)
            self.assertTrue((campaign/(method+'.log')).exists())
            self.assertGreater(int((campaign/(method+'.pid')).read_text()), 0)
            if method == 'sres':
                self.assertEqual(args[args.index('--population')+1], '4')
                self.assertEqual(args[args.index('--sigma')+1], '0.003')
                self.assertFalse(any(arg.startswith('--scbo-') for arg in args))
            else:
                self.assertNotIn('--sigma', args)
                self.assertNotIn('--population', args)
                for flag, value in (('--scbo-length-initial', '0.02'), ('--scbo-length-min', '0.0001'),
                                    ('--scbo-length-max', '0.08'), ('--scbo-failure-tolerance', '3')):
                    self.assertEqual(args[args.index(flag)+1], value)
        self.assertEqual(len((campaign/'cpu-map.tsv').read_text().splitlines()), 3)

    def assert_alcmaes_launch(self, result, sigma, cpu):
        self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
        record = self.records/'alcmaes.json'
        deadline = time.monotonic()+5
        while not record.is_file():
            if time.monotonic() >= deadline:
                self.fail('AL-CMA-ES background fake job did not start: '+result.stdout+result.stderr)
            time.sleep(.02)
        campaign, = self.runs.iterdir()
        self.assertTrue(campaign.name.startswith('constrained-local-alcmaes-'))
        for method in ('sres', 'furbo', 'scbo', 'qnei'):
            self.assertFalse((self.records/(method+'.json')).exists())
            self.assertFalse((campaign/(method+'.pid')).exists())
        payload = json.loads(record.read_text())
        args = payload['args']
        self.assertEqual(payload['cpu'], cpu)
        self.assertEqual(payload['threads'], dict(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1'))
        for flag, value in (('--problem', 'P003'), ('--budget', '100'), ('--initialization', 'p003-local'),
                            ('--initialization-points', '10'), ('--initialization-radius', '0.003'),
                            ('--initialization-offset', '0.001'), ('--backend', 'native'),
                            ('--failure-penalty', '1000000'), ('--population', '4'), ('--sigma', sigma)):
            self.assertEqual(args[args.index(flag)+1], value, flag)
        self.assertEqual(args[args.index('--seeds')+1:args.index('--seeds')+6], ['42', '43', '44', '45', '46'])
        self.assertEqual(Path(args[args.index('--output')+1]), campaign/'alcmaes')
        self.assertNotIn('--dimension', args)
        self.assertFalse(any(arg.startswith('--scbo-') for arg in args))
        plan = json.loads((self.records/'plans.jsonl').read_text().splitlines()[-1])['args']
        self.assertEqual(plan[plan.index('--sigma')+1], sigma)
        self.assertEqual(plan[plan.index('--optimizers')+1], 'alcmaes')
        self.assertTrue((campaign/'alcmaes.log').exists())
        self.assertGreater(int((campaign/'alcmaes.pid').read_text()), 0)
        self.assertEqual(len((campaign/'cpu-map.tsv').read_text().splitlines()), 2)

    def test_alcmaes_launches_only_one_job_with_default_local_sigma(self):
        result = self.launch('--alcmaes-only', FLOWFIELD_TEST_ALLOWED_CPUS='8')
        self.assert_alcmaes_launch(result, '0.003', '8')

    def test_alcmaes_custom_sigma_reaches_plan_and_single_pinned_job(self):
        result = self.launch('--sigma', '0.005', '--alcmaes-only', FLOWFIELD_CPUS='10')
        self.assert_alcmaes_launch(result, '0.005', '10')


if __name__ == '__main__':
    unittest.main()
