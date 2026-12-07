"""Exercise command execution and cleanup without an OpenFOAM installation."""

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest

from flowfield.runtime import _run_command


@unittest.skipUnless(hasattr(os, 'killpg'), 'POSIX process groups required')
class RuntimeProcessTests(unittest.TestCase):
    def test_success_preserves_working_directory_environment_and_log(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            log = root / 'command.log'
            code = (
                'import json, os, sys\n'
                'print(json.dumps([os.getcwd(), os.environ["FLOWFIELD_TEST_VALUE"]]), flush=True)\n'
                'print("stderr diagnostic", file=sys.stderr, flush=True)\n'
            )
            with log.open('w') as stream:
                _run_command([sys.executable, '-c', code], cwd=root,
                             env=dict(os.environ, FLOWFIELD_TEST_VALUE='case-specific value'),
                             stdout=stream, timeout=5)
            lines = log.read_text().splitlines()
            self.assertEqual(json.loads(lines[0]), [str(root.resolve()), 'case-specific value'])
            self.assertEqual(lines[1:], ['stderr diagnostic'])

    def test_nonzero_exit_retains_status_command_and_diagnostics(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            log = root / 'command.log'
            argv = [sys.executable, '-c',
                    'import sys; print("solver failed", file=sys.stderr); sys.exit(7)']
            with log.open('w') as stream:
                with self.assertRaises(subprocess.CalledProcessError) as caught:
                    _run_command(argv, cwd=root, env=os.environ.copy(), stdout=stream, timeout=5)
            self.assertEqual(caught.exception.returncode, 7)
            self.assertEqual(caught.exception.cmd, argv)
            self.assertEqual(log.read_text().strip(), 'solver failed')

    def test_timeout_kills_stubborn_child_after_wrapper_exits_on_sigterm(self):
        import fcntl

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            child_pid = root / 'child.pid'
            wrapper_pid = root / 'wrapper.pid'
            terminated = root / 'wrapper-terminated'
            lockfile = root / 'child.lock'
            child_code = (
                'import fcntl, os, signal, time\n'
                'from pathlib import Path\n'
                'signal.signal(signal.SIGTERM, signal.SIG_IGN)\n'
                f'lock = open({str(lockfile)!r}, "w")\n'
                'fcntl.flock(lock, fcntl.LOCK_EX)\n'
                f'Path({str(child_pid)!r}).write_text(str(os.getpid()))\n'
                'time.sleep(60)\n'
            )
            wrapper_code = (
                'import os, signal, subprocess, sys\n'
                'from pathlib import Path\n'
                'def stop(signum, frame):\n'
                f'    Path({str(terminated)!r}).write_text("SIGTERM")\n'
                '    os._exit(0)\n'
                'signal.signal(signal.SIGTERM, stop)\n'
                f'Path({str(wrapper_pid)!r}).write_text(str(os.getpid()))\n'
                f'child = subprocess.Popen([sys.executable, "-c", {child_code!r}])\n'
                'child.wait()\n'
            )
            argv = [sys.executable, '-c', wrapper_code]
            try:
                with (root / 'command.log').open('w') as stream:
                    with self.assertRaises(subprocess.TimeoutExpired) as caught:
                        _run_command(argv, cwd=root, env=os.environ.copy(), stdout=stream, timeout=2)
                self.assertEqual(caught.exception.cmd, argv)
                self.assertTrue(child_pid.is_file(), 'Child must start before the timeout')
                self.assertEqual(terminated.read_text(), 'SIGTERM')
                with self.assertRaises(ProcessLookupError):
                    os.kill(int(wrapper_pid.read_text()), 0)

                # A lock is released on exit even if an orphaned child remains
                # a zombie briefly. PID existence alone would misclassify that.
                with lockfile.open('r+') as lock:
                    deadline = time.monotonic() + 2
                    while True:
                        try:
                            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                            break
                        except BlockingIOError:
                            if time.monotonic() >= deadline:
                                self.fail('Child survived timeout after its wrapper exited')
                            time.sleep(.01)
            finally:
                # Keep the regression test from leaking its own child if the
                # cleanup behavior under test is broken.
                for pidfile in (child_pid, wrapper_pid):
                    if pidfile.is_file():
                        try:
                            os.kill(int(pidfile.read_text()), signal.SIGKILL)
                        except ProcessLookupError:
                            pass


if __name__ == '__main__':
    unittest.main()
