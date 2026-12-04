#!/usr/bin/env python3
"""Audit the separate uniform-PEM control with its own immutable snapshot."""
import hashlib
import json
from pathlib import Path
import shutil

import flowfield
from flowfield.evaluation import CaseEvaluator
from flowfield.problems.level1_small_continuous.p011 import config as conf
from flowfield.problems.level1_small_continuous.p011.evaluation import CASE

ROOT=Path('/Users/zhuang/FlowField')
ARCHIVE=Path(__file__).resolve().parent


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    expected='tapered-pemfc-two-phase-v9-graded-probe-uniform-membrane'
    if conf.MODEL_REVISION!=expected:raise ValueError('Use the separate uniform-membrane snapshot')
    paths=list((ROOT/'runs/p011-graded-cl-probe-v9-20261204/CFC-coarse-uniform-PEM').glob('P011-*/result.json'))
    if len(paths)!=1:raise ValueError('Expected exactly one completed control')
    case=paths[0].parent;recorded=json.loads(paths[0].read_text())
    if recorded['status']!='ok' or sha(case/'bin/flowfieldP011Foam')!=recorded['solver_binary_sha256']:
        raise ValueError('Control result/binary not qualified')
    evaluator=CaseEvaluator(CASE);manifest,_=evaluator._load_case(case)
    extracted=evaluator.extract_results(case)
    for key in ('current_density_A_cm2','pressure_drop_Pa','output_power_W','pumping_power_W'):
        assert abs(extracted['metrics'][key]-recorded['metrics'][key])<1e-12*max(abs(recorded['metrics'][key]),1)
    base_dir=ROOT/'benchmarks/P011/verification_logs/warm-start-initializer-v9/comparison-CFC-coarse'
    base=json.loads((base_dir/'cold-independent-extraction.json').read_text())
    bm=json.loads((base_dir/'cold-case.json').read_text());base_case=Path(base['case_directory'])
    for name,digest in base['saved_output_sha256'].items():assert sha(base_case/name)==digest,name
    for name,digest in base['input_sha256'].items():assert sha(base_case/name)==digest,name
    assert manifest['config']==bm['config']
    assert manifest['design_geometry']==bm['design_geometry']
    assert {k:v for k,v in manifest['input_sha256'].items() if k.startswith('solver/')}=={
        k:v for k,v in bm['input_sha256'].items() if k.startswith('solver/')}
    latest=case/str(extracted['metrics']['iteration'])
    field_hashes={p.name:sha(p) for p in latest.iterdir() if p.is_file()}
    b,c=base['full_independent_extraction']['metrics'],extracted['metrics']
    quantities={key:dict(graded_3_cells=b[key],uniform_9_cells=c[key],relative_change=c[key]/b[key]-1)
        for key in ('current_density_A_cm2','pressure_drop_Pa','paper_objective','mean_membrane_water')}
    report=dict(control_case=str(case),control_revision=manifest['model_revision'],
        control_cells=manifest['cells'],graded_reference_case=str(base_case),
        graded_reference_revision=bm['model_revision'],graded_reference_cells=bm['cells'],
        all_physical_and_numerical_parameters_identical=True,solver_sources_identical=True,
        difference='PEM mesh only: 3 symmetric graded cells versus 9 uniform cells; ACL grading unchanged.',
        full_independent_extraction_passed=True,control_independent_extraction=extracted,
        reference_independent_extraction=base['full_independent_extraction'],quantities=quantities,
        saved_field_sha256=field_hashes,solver_binary_sha256=recorded['solver_binary_sha256'],
        interpretation='A coarse CFC control of membrane-discretization sensitivity; not global mesh independence, other-design validation, or paper validation.',
        included_in_nine_case_graded_study=False)
    shutil.copytree(Path(flowfield.__file__).resolve().parent,ARCHIVE/'python-source'/'flowfield',
        ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    for name in ('case.json','design.json','result.json','log.checkMesh','log.flowfieldP011Foam','log.wmake'):
        shutil.copyfile(case/name,ARCHIVE/name)
    shutil.copytree(case/'postProcessing/p011',ARCHIVE/'postProcessing')
    shutil.copyfile(base_dir/'cold-independent-extraction.json',ARCHIVE/'graded-reference-independent-extraction.json')
    (ARCHIVE/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    inventory={str(p.relative_to(ARCHIVE)):sha(p) for p in ARCHIVE.rglob('*') if p.is_file() and p.name!='inventory.json'}
    (ARCHIVE/'inventory.json').write_text(json.dumps(inventory,indent=2)+'\n')
    print(json.dumps(dict(quantities=quantities,control_cells=manifest['cells'],graded_reference_cells=bm['cells']),indent=2))


if __name__=='__main__':main()
