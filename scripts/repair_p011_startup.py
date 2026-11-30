"""Idempotent source-only repair for checkouts with the deleted P006 package."""
from pathlib import Path

root = Path('src/flowfield')
updates = {}


def edit(name, old, new):
    path = root / name
    text = updates.get(path, path.read_text())
    if old in text:
        if text.count(old) != 1:
            raise SystemExit(f'Ambiguous source in {path}; no files changed')
        text = text.replace(old, new, 1)
    elif new not in text:
        raise SystemExit(f'Unexpected source in {path}; no files changed')
    updates[path] = text


helper = '''def _run_command(argv, *, cwd, env, stdout, timeout):
    """Bound a command and clean up its private process group on failure."""
    process = subprocess.Popen(argv, cwd=cwd, env=env, stdout=stdout,
                               stderr=subprocess.STDOUT, start_new_session=True)
    try:
        code = process.wait(timeout=timeout)
        if code:
            raise subprocess.CalledProcessError(code, argv)
    except BaseException:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            pass
        # The wrapper can exit before its children; clean the whole group even
        # when waiting for the wrapper has already returned.
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()
        raise
'''
runtime = (root / 'runtime.py').read_text()
if '\ndef _run_command(' not in runtime:
    if '\nimport signal\n' not in runtime:
        edit('runtime.py', 'import shutil\n', 'import shutil\nimport signal\n')
    edit('runtime.py', 'class SimulationError(RuntimeError):',
         helper + '\n\nclass SimulationError(RuntimeError):')
elif helper not in runtime:
    raise SystemExit('Shared runner already differs; no files changed')

for problem in ('p010', 'p011'):
    edit(f'problems/level1_small_continuous/{problem}/runtime.py',
         'from ..p006.runtime import _run_command\nimport uuid\nfrom ....runtime import SimulationError',
         'import uuid\nfrom ....runtime import SimulationError, _run_command')

edit('optimization/cli.py',
     'from ..problems.level1_small_continuous.p006.config import DEFAULT_TIMEOUT_S as P006_TIMEOUT_S, MESH_LEVELS as P006_MESH_LEVELS\n', '')
policy = ("# CLI choices/defaults must not require an unrelated problem package to import.\n"
          "MESH_LEVELS = ('screening-coarse', 'screening', 'coarse', 'medium', 'fine')\n"
          "LONG_COMMAND_TIMEOUT_S = 14400\n")
if policy not in updates[root / 'optimization/cli.py']:
    edit('optimization/cli.py', '_save = save_json\n', '_save = save_json\n' + policy)
edit('optimization/cli.py', 'P006_TIMEOUT_S if', 'LONG_COMMAND_TIMEOUT_S if')
edit('optimization/cli.py', 'choices=P006_MESH_LEVELS', 'choices=MESH_LEVELS')
edit('stability/profiles.py',
     '        from ..problems.level1_small_continuous.p006.config import ManifoldConfig, MESH_LEVELS\n'
     "        levels=MESH_LEVELS if isinstance(c,ManifoldConfig) else ('coarse','medium','fine')",
     "        levels=('screening-coarse','screening','coarse','medium','fine')")

for path, text in updates.items():
    compile(text, str(path), 'exec')
for path, text in updates.items():
    if text != path.read_text():
        backup = path.with_suffix(path.suffix + '.before-p011-startup-fix')
        if not backup.exists():
            backup.write_bytes(path.read_bytes())
        path.write_text(text)
        print('Fixed', path)
print('P011 source repair complete.')
