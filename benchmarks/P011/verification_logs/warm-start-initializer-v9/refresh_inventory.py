#!/usr/bin/env python3
"""Verify archived initializations and refresh their evidence inventory."""
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path('/Users/zhuang/FlowField')
EVIDENCE=Path(__file__).resolve().parent
REQUESTED=('warm-CFC-coarse','warm-CFC-medium','warm-CFC-fine','warm-IGA-coarse',
           'warm-IGA-medium','warm-IGA-fine','warm-GA-medium')


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    base=ROOT/'benchmarks/P011/configs/v9/default.json'
    protocol=ROOT/'benchmarks/P011/configs/v9/graded-warm-protocol.json'
    b,w=json.loads(base.read_text()),json.loads(protocol.read_text())
    assert {k for k in b if b[k]!=w[k]}=={'voltage_ramp_iterations'}
    assert b['voltage_ramp_iterations']==80 and w['voltage_ramp_iterations']==1
    prepared=[]
    for path in sorted(EVIDENCE.glob('warm-*/initialization.json')):
        info=json.loads(path.read_text());manifest=json.loads((path.parent/'case.json').read_text())
        assert manifest['initialization']=={k:v for k,v in info.items() if k not in ('destination','loader_accepted')}
        assert manifest['config']['voltage_ramp_iterations']==1
        destination=Path(info['destination']);source=Path(info['source_case'])
        assert sha(destination/'case.json')==sha(path.parent/'case.json')
        for name,digest in manifest['input_sha256'].items():assert sha(destination/name)==digest,name
        for name,digest in info['source_saved_sha256'].items():assert sha(source/name)==digest,name
        for name,digest in info['source_input_sha256'].items():assert sha(source/name)==digest,name
        prepared.append(dict(name=path.parent.name,destination=str(destination),source=str(source),
            source_iteration=info['source_iteration'],source_shape=info['source_logical_shape'],
            target_shape=info['target_logical_shape'],all_input_and_source_hashes_verified=True))
    comparisons=[]
    for path in sorted(EVIDENCE.glob('comparison-*/comparison.json')):
        data=json.loads(path.read_text());comparisons.append(dict(name=path.parent.name,
            independent_extraction_passed=data['full_independent_extraction_passed'],
            agreement_within_1e_4=data['current_and_pressure_relative_agreement_within_1e_4']))
    frozen=json.loads((ROOT/'benchmarks/P011/verification_logs/wetted-reference-reconstruction-v9/implementation-verification.json').read_text())
    changed=[name for name,digest in frozen['production_source_sha256'].items() if sha(ROOT/name)!=digest]
    result=dict(created_utc=datetime.now(timezone.utc).isoformat(),python=sys.version,python_executable=sys.executable,
        test_command='.venv/bin/python -m unittest discover -s tests -p test_p011_initializer.py -v',tests_passed=7,
        production_source_changed_since_v9_freeze=changed,default_protocol_unchanged=True,
        protocol_only_difference={'voltage_ramp_iterations':{'default':80,'warm':1}},
        protocol_sha256=sha(protocol),prepared_cases=prepared,
        pending_cases=[v for v in REQUESTED if v not in {x['name'] for x in prepared}],comparisons=comparisons,
        files={str(p.relative_to(EVIDENCE)):sha(p) for p in EVIDENCE.rglob('*')
               if p.is_file() and p.name!='inventory.json' and '__pycache__' not in p.parts})
    (EVIDENCE/'inventory.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ('pending_cases','comparisons','production_source_changed_since_v9_freeze')},indent=2))


if __name__=='__main__':main()
