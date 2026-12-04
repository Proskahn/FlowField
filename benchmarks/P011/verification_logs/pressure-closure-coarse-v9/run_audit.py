#!/usr/bin/env python3
"""Reproduce the archived eight-case diagnostics without launching CFD."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
cases = json.loads((HERE / 'cases.json').read_text())
cmd = [sys.executable, str(HERE / 'reconstruct.py'), '--output', str(HERE), '--replace-report']
for case in cases:
    cmd.extend(['--case', case['label'] + '=' + case['case_directory']])
with (HERE / 'extraction.log').open('w') as stream:
    subprocess.run(cmd, check=True, stdout=stream, stderr=subprocess.STDOUT)
with (HERE / 'extrema-audit.log').open('w') as stream:
    subprocess.run([sys.executable, str(HERE / 'extrema_audit.py')], check=True,
                   stdout=stream, stderr=subprocess.STDOUT)
print((HERE / 'extrema-audit.log').read_text())
files = {str(path.relative_to(HERE)): dict(bytes=path.stat().st_size,
          sha256=hashlib.sha256(path.read_bytes()).hexdigest())
         for path in sorted(HERE.rglob('*'))
         if path.is_file() and path.name != 'inventory.json' and '__pycache__' not in path.parts}
(HERE / 'inventory.json').write_text(json.dumps(dict(files=files,
    file_count=len(files), total_bytes=sum(row['bytes'] for row in files.values())), indent=2)+'\n')
