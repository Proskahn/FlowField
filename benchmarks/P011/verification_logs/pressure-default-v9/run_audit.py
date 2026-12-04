#!/usr/bin/env python3
"""Require seven successful default reference cases before reading any fields."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
EXPECTED = {'default-' + geom + '-' + mesh for geom in ('CFC', 'IGA')
            for mesh in ('coarse', 'medium', 'fine')} | {'default-GA-medium'}
cases = json.loads((HERE / 'cases.json').read_text())
assert len(cases) == 7 and {row['label'] for row in cases} == EXPECTED
gate = []
for case in cases:
    root = Path(case['case_directory'])
    result_path = root / 'result.json'
    status_path = root / 'postProcessing/p011/status.json'
    result = json.loads(result_path.read_text())
    status = json.loads(status_path.read_text())
    assert result['status'] == 'ok' and status['converged'] is True, case['label']
    assert result['model_revision'] == 'tapered-pemfc-two-phase-v9', case['label']
    assert result['config']['membrane_conductivity_model'] == 'saturated_vapor', case['label']
    assert result['config']['water_transport_model'] == 'conservative_multiphase', case['label']
    gate.append(dict(label=case['label'], iteration=status['iteration'], status=result['status'],
        converged=status['converged'], model_revision=result['model_revision'],
        result_sha256=hashlib.sha256(result_path.read_bytes()).hexdigest(),
        status_sha256=hashlib.sha256(status_path.read_bytes()).hexdigest()))
(HERE / 'success-gate.json').write_text(json.dumps(dict(cases=gate), indent=2)+'\n')
cmd = [sys.executable, str(HERE / 'reconstruct.py'), '--output', str(HERE), '--replace-report']
for case in cases:
    cmd.extend(['--case', case['label'] + '=' + case['case_directory']])
with (HERE / 'extraction.log').open('w') as stream:
    subprocess.run(cmd, check=True, stdout=stream, stderr=subprocess.STDOUT)
for script, logfile in [('extrema_audit.py','extrema-audit.log'), ('water_flow_audit.py','water-flow-audit.log'),
                        ('summarize.py','summary.log')]:
    with (HERE / logfile).open('w') as stream:
        subprocess.run([sys.executable, str(HERE / script)], check=True,
                       stdout=stream, stderr=subprocess.STDOUT)
    print((HERE / logfile).read_text())
files = {str(path.relative_to(HERE)): dict(bytes=path.stat().st_size,
          sha256=hashlib.sha256(path.read_bytes()).hexdigest())
         for path in sorted(HERE.rglob('*'))
         if path.is_file() and path.name != 'inventory.json' and '__pycache__' not in path.parts}
(HERE / 'inventory.json').write_text(json.dumps(dict(files=files,
    file_count=len(files), total_bytes=sum(row['bytes'] for row in files.values())), indent=2)+'\n')
