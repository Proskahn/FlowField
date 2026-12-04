#!/usr/bin/env python3
"""Re-extract qualified cold/warm cases with the immutable graded snapshot."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

from flowfield.evaluation import CaseEvaluator
from flowfield.problems.level1_small_continuous.p011 import config as conf
from flowfield.problems.level1_small_continuous.p011.evaluation import CASE

ROOT=Path('/Users/zhuang/FlowField')
EVIDENCE=ROOT/'benchmarks/P011/verification_logs/warm-start-initializer-v9'


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(case,label,out):
    result=json.loads((case/'result.json').read_text())
    if result.get('status')!='ok':raise ValueError(f'Unqualified {label} result')
    if sha(case/'bin/flowfieldP011Foam')!=result['solver_binary_sha256']:
        raise ValueError(f'Changed {label} binary')
    evaluator=CaseEvaluator(CASE)
    manifest,_=evaluator._load_case(case)
    # This runs all saved-field constitutive/balance and last-five-iteration
    # checks, rather than merely trusting the saved result's scalar values.
    extracted=evaluator.extract_results(case)
    latest=case/str(extracted['metrics']['iteration'])
    hashes={str(p.relative_to(case)):sha(p) for p in latest.iterdir() if p.is_file()}
    for name in ('case.json','result.json','log.checkMesh','log.flowfieldP011Foam',
                 'postProcessing/p011/history.csv','postProcessing/p011/status.json'):
        hashes[name]=sha(case/name)
    for key in ('current_density_A_cm2','pressure_drop_Pa','output_power_W','pumping_power_W'):
        if abs(extracted['metrics'][key]-result['metrics'][key])>1e-12*max(abs(result['metrics'][key]),1):
            raise ValueError(f'Saved result differs from independent extraction: {label}/{key}')
    data=dict(case_directory=str(case),full_independent_extraction=extracted,
              input_sha256=manifest['input_sha256'],saved_output_sha256=hashes,
              solver_binary_sha256=result['solver_binary_sha256'],wall_time_s=result['wall_time_s'])
    (out/f'{label}-independent-extraction.json').write_text(json.dumps(data,indent=2)+'\n')
    shutil.copyfile(case/'case.json',out/f'{label}-case.json')
    return manifest,data


def compare(design,mesh):
    if conf.MODEL_REVISION!='tapered-pemfc-two-phase-v9-graded-probe':raise ValueError('Use the immutable graded snapshot')
    root=ROOT/'runs/p011-graded-cl-probe-v9-20261204'
    candidates=[]
    for p in (root/f'{design}-{mesh}').glob('P011-*/result.json'):
        if json.loads(p.read_text()).get('status')=='ok':candidates.append(p.parent)
    if len(candidates)!=1:raise ValueError(f'Expected one qualified cold case: {candidates}')
    warm=root/f'warm-{design}-{mesh}'/f'P011-warm-{design}-{mesh}'
    out=EVIDENCE/f'comparison-{design}-{mesh}';out.mkdir(exist_ok=True)
    cm,cold=audit(candidates[0],'cold',out);wm,hot=audit(warm,'warm',out)
    if cm['design_geometry']!=wm['design_geometry'] or cm['geometry_source_sha256']!=wm['geometry_source_sha256']:
        raise ValueError('Cold and warm meshes/designs differ')
    differences={k:dict(cold=cm['config'].get(k),warm=wm['config'].get(k))
                 for k in cm['config'].keys()|wm['config'].keys() if cm['config'].get(k)!=wm['config'].get(k)}
    if differences!={'voltage_ramp_iterations':{'cold':80,'warm':1}}:
        raise ValueError(f'Unexpected protocol difference: {differences}')
    c,h=cold['full_independent_extraction']['metrics'],hot['full_independent_extraction']['metrics']
    quantities={k:dict(cold=c[k],warm=h[k],relative_difference=h[k]/c[k]-1)
                for k in ('current_density_A_cm2','pressure_drop_Pa','output_power_W','pumping_power_W','paper_objective')}
    summary=dict(design=design,mesh=mesh,config_differences=differences,
        cold_iteration=c['iteration'],warm_iteration=h['iteration'],quantities=quantities,
        full_independent_extraction_passed=True,
        current_and_pressure_relative_agreement_within_1e_4=all(abs(quantities[k]['relative_difference'])<=1e-4
            for k in ('current_density_A_cm2','pressure_drop_Pa')),
        interpretation='Agreement tests initialization/protocol sensitivity at solver tolerances; it does not establish mesh independence or agreement with the paper.',
        initializer_sha256=sha(ROOT/'scripts/initialize_p011_from_case.py'),
        snapshot_config_source_sha256=sha(Path(conf.__file__)))
    (out/'comparison.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('design');parser.add_argument('mesh')
    args=parser.parse_args();compare(args.design,args.mesh)
