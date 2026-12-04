#!/usr/bin/env python3
"""Prepare one explicitly requested fresh graded warm case; never run CFD."""
import argparse
import importlib.util
import json
from pathlib import Path
import shutil

from flowfield.problems.level1_small_continuous.p011 import config as conf
from flowfield.problems.level1_small_continuous.p011.case import generate_case
from flowfield.problems.level1_small_continuous.p011.evaluation import CASE
from flowfield.evaluation import CaseEvaluator


ROOT=Path('/Users/zhuang/FlowField')
EVIDENCE=ROOT/'benchmarks/P011/verification_logs/warm-start-initializer-v9'


def prepare(design,mesh):
    if conf.MODEL_REVISION!='tapered-pemfc-two-phase-v9-graded-probe':
        raise ValueError('Set PYTHONPATH to the immutable graded-model snapshot')
    candidates=[]
    source_root=ROOT/'runs/p011-wet-reconstruction-v9-20261204'/f'default-{design}-{mesh}'
    for path in source_root.glob('P011-*/result.json'):
        if json.loads(path.read_text()).get('status')=='ok':candidates.append(path.parent)
    if len(candidates)!=1:
        raise ValueError(f'Expected exactly one completed matching source: {candidates}')
    source=candidates[0]
    configuration=json.loads((ROOT/'benchmarks/P011/configs/v9/graded-warm-protocol.json').read_text())
    configuration['mesh']=mesh;config=conf.TaperedConfig(**configuration)
    geometry=json.loads((source/'design.json').read_text())
    parent=ROOT/'runs/p011-graded-cl-probe-v9-20261204'/f'warm-{design}-{mesh}'
    parent.mkdir(parents=True,exist_ok=True)
    destination=parent/f'P011-warm-{design}-{mesh}'
    generate_case(destination,geometry,config)
    spec=importlib.util.spec_from_file_location('initialize_p011_from_case',ROOT/'scripts/initialize_p011_from_case.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    initialization=module.initialize(source,destination)
    CaseEvaluator(CASE)._load_case(destination)
    out=EVIDENCE/f'warm-{design}-{mesh}';out.mkdir(exist_ok=False)
    shutil.copyfile(destination/'case.json',out/'case.json')
    shutil.copyfile(destination/'design.json',out/'design.json')
    (out/'initialization.json').write_text(json.dumps(dict(destination=str(destination),loader_accepted=True,**initialization),indent=2)+'\n')
    print(destination,flush=True)
    return destination


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('design',choices=('CFC','IGA','GA'))
    parser.add_argument('mesh',choices=('coarse','medium','fine'));args=parser.parse_args()
    prepare(args.design,args.mesh)
