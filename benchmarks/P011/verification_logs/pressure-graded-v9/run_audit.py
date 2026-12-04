#!/usr/bin/env python3
"""Gate seven graded warm results, verify provenance, then read saved fields."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_hashes(root, expected):
    observed = {name:sha(root/name) for name in expected}
    mismatches = {name:dict(expected=expected[name],observed=observed[name])
                  for name in expected if expected[name] != observed[name]}
    if mismatches:
        raise ValueError(f'Input provenance changed in {root}: {mismatches}')
    return observed


def main():
    cases=json.loads((HERE/'cases.json').read_text())
    study=json.loads((HERE/'source/graded-reconstruction-study.json').read_text())
    declared_config_path=HERE/'source/graded-warm-protocol.json'
    declared_config=json.loads(declared_config_path.read_text())
    assert sha(declared_config_path)==study['configurations']['graded-warm']['sha256']
    expected={'warm-'+geom+'-'+mesh for geom in ('CFC','IGA')
              for mesh in ('coarse','medium','fine')} | {'warm-GA-medium'}
    assert len(cases)==7 and {row['label'] for row in cases}==expected
    gate=[]
    # Check every completion before any final field extraction or hashing.
    for row in cases:
        root=Path(row['case_directory'])
        result=json.loads((root/'result.json').read_text())
        status=json.loads((root/'postProcessing/p011/status.json').read_text())
        manifest=json.loads((root/'case.json').read_text())
        assert row['variant']=='graded-warm'
        assert result['status']=='ok' and status['converged'] is True, row['label']
        assert result['model_revision']==manifest['model_revision'], row['label']
        assert result['config']['voltage_ramp_iterations']==1, row['label']
        assert result['initialization']==manifest['initialization'], row['label']
        gate.append((row,root,result,status,manifest))
    provenance=[]
    for row,root,result,status,manifest in gate:
        init=manifest['initialization']
        source=Path(init['source_case'])
        source_status=json.loads((source/'postProcessing/p011/status.json').read_text())
        assert source_status['converged'] is True and source_status['iteration']==init['source_iteration']
        source_saved=verify_hashes(source,init['source_saved_sha256'])
        source_input=verify_hashes(source,init['source_input_sha256'])
        target_initial=verify_hashes(root,init['target_initial_sha256'])
        target_input=verify_hashes(root,manifest['input_sha256'])
        assert sha(root/'bin/flowfieldP011Foam')==result['solver_binary_sha256'], row['label']
        saved=HERE/'cases'/row['label']; saved.mkdir(parents=True,exist_ok=True)
        for name,path in [('case.json',root/'case.json'),('result.json',root/'result.json'),
                          ('status.json',root/'postProcessing/p011/status.json')]:
            shutil.copy2(path,saved/name)
        provenance.append(dict(label=row['label'],design=row['design'],mesh=row['mesh'],
            case_directory=str(root), iteration=status['iteration'], status=result['status'],
            actual_model_revision=manifest['model_revision'],
            actual_mesh_policy=manifest['geometry_diagnostics']['mesh_policy'],
            actual_config_sha256=manifest['config_sha256'],
            actual_voltage_ramp_iterations=manifest['config']['voltage_ramp_iterations'],
            actual_geometry_source_sha256=manifest['geometry_source_sha256'],
            actual_solver_binary_sha256=sha(root/'bin/flowfieldP011Foam'),
            recorded_config_differences_from_study_template={key:dict(study=declared_config.get(key),actual=manifest['config'].get(key))
                for key in sorted(set(declared_config)|set(manifest['config']))
                if declared_config.get(key)!=manifest['config'].get(key)},
            initialization=init,
            observed_verified_source_saved_sha256=source_saved,
            observed_verified_source_input_sha256=source_input,
            observed_verified_target_initial_sha256=target_initial,
            observed_verified_target_input_sha256=target_input,
            result_sha256=sha(root/'result.json'), status_sha256=sha(root/'postProcessing/p011/status.json'),
            case_sha256=sha(root/'case.json')))
    report=dict(scope='Actual seven graded-warm run protocols and source/target provenance; no relabeling to a later production revision.',
        all_successful_before_extraction=True, all_recorded_hashes_verified=True,
        study_sha256=sha(HERE/'source/graded-reconstruction-study.json'),
        declared_protocol_sha256=sha(declared_config_path),
        script_sha256=sha(Path(__file__)),cases=provenance)
    (HERE/'protocol-audit.json').write_text(json.dumps(report,indent=2)+'\n')
    cmd=[sys.executable,str(HERE/'reconstruct.py'),'--output',str(HERE),'--replace-report']
    for row in cases: cmd+=['--case',row['label']+'='+row['case_directory']]
    with (HERE/'extraction.log').open('w') as stream:
        subprocess.run(cmd,check=True,stdout=stream,stderr=subprocess.STDOUT)
    for script,logfile in [('extrema_audit.py','extrema-audit.log'),('summarize.py','summary.log')]:
        with (HERE/logfile).open('w') as stream:
            subprocess.run([sys.executable,str(HERE/script)],check=True,stdout=stream,stderr=subprocess.STDOUT)
        print((HERE/logfile).read_text())
    files={str(path.relative_to(HERE)):dict(bytes=path.stat().st_size,sha256=sha(path))
           for path in sorted(HERE.rglob('*')) if path.is_file() and path.name!='inventory.json' and '__pycache__' not in path.parts}
    (HERE/'inventory.json').write_text(json.dumps(dict(files=files,file_count=len(files),
        total_bytes=sum(row['bytes'] for row in files.values())),indent=2)+'\n')


if __name__=='__main__':
    main()
