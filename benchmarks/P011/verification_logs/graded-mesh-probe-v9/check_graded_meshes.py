#!/usr/bin/env python3
"""Check isolated graded meshes using at most two local Docker utilities.

Run with PYTHONPATH=/private/tmp/p011-graded-model-snapshot/src. This generates
only new corner cases under /private/tmp, runs checkMesh (never CFD), and saves
quality/provenance evidence. Existing production/active CFD cases are untouched.
"""
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import re
import shutil

import numpy as np
from flowfield.runtime import Runtime
from flowfield.problems.level1_small_continuous.p011 import config as conf
from flowfield.problems.level1_small_continuous.p011 import geometry, metrics
from flowfield.problems.level1_small_continuous.p011.case import generate_case


ARCHIVE = Path('/Users/zhuang/FlowField/benchmarks/P011/verification_logs/graded-mesh-probe-v9')
MESH_ROOT = Path('/private/tmp/p011-graded-mesh-quality')
EXPECTED_SNAPSHOT = Path('/private/tmp/p011-graded-model-snapshot/src').resolve()


def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def check_one(case, runtime, info, phase='extended'):
    manifest = json.loads((case/'case.json').read_text())
    before = {name: sha(case/name) for name in manifest['input_sha256']}
    if before != manifest['input_sha256']:
        raise ValueError(f'Input checksum mismatch before checkMesh: {case}')
    config = conf.TaperedConfig(**manifest['config'])
    a = metrics.mesh_arrays(case, manifest['design_geometry'], config)
    interior = a['n'] >= 0
    weights = np.minimum(a['do'][interior], a['dn'][interior])/(a['do'][interior]+a['dn'][interior])
    out = ARCHIVE/case.name
    out.mkdir(exist_ok=True)
    for name in ('case.json', 'design.json'):
        shutil.copyfile(case/name, out/name)
    shutil.copyfile(case/'system/meshQualityDict', out/'meshQualityDict')
    error = None
    args = ('-allTopology','-meshQuality') if phase=='production' else ('-allTopology','-allGeometry','-meshQuality')
    old_log = case/'log.checkMesh'
    if old_log.exists():
        preserved = case/'log.checkMesh.extended'
        if preserved.exists(): raise ValueError(f'Refusing to overwrite an existing diagnostic: {preserved}')
        old_log.rename(preserved)
    try:
        log = runtime.run(case, 'checkMesh', args, info=info)
    except Exception as exc:
        error = str(exc)
        log = case/'log.checkMesh'
    text = log.read_text()
    shutil.copyfile(log, out/('log.checkMesh' if phase=='production' else 'log.checkMesh.extended'))
    def number(pattern):
        match = re.search(pattern, text, re.I)
        return float(match[1]) if match else None
    result = dict(name=case.name, case_directory=str(case), model_revision=manifest['model_revision'],
        mesh=manifest['config']['mesh'], normalized_design=manifest['design_geometry']['normalized_design'],
        cells=int(number(r'\bcells:\s*(\d+)') or 0),
        maximum_nonorthogonality_deg=number(r'non-orthogonality Max:\s*([\d.eE+-]+)'),
        average_nonorthogonality_deg=number(r'non-orthogonality Max:\s*[\d.eE+-]+ average:\s*([\d.eE+-]+)'),
        maximum_skewness=number(r'Max skewness\s*=\s*([\d.eE+-]+)'),
        minimum_face_weight_independent=float(weights.min()),
        minimum_face_weight_checkmesh=number(r'Face interpolation weight\s*:\s*minimum:\s*([\d.eE+-]+)'),
        mesh_ok='Mesh OK.' in text and 'Failed' not in text and error is None,
        error=error, input_sha256=before, mesh_quality_sha256=sha(case/'system/meshQualityDict'),
        geometry_source_sha256=manifest['geometry_source_sha256'], log_sha256=sha(log),
        command=['checkMesh',*args], phase=phase)
    after = {name: sha(case/name) for name in before}
    result['input_files_unchanged'] = before == after
    if not result['input_files_unchanged']:
        raise ValueError(f'Input changed by checkMesh: {case}')
    (out/('quality.json' if phase=='production' else 'quality-extended.json')).write_text(json.dumps(result, indent=2)+'\n')
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase', choices=('extended','production'), default='extended')
    parser.add_argument('--existing', action='store_true')
    args = parser.parse_args()
    if EXPECTED_SNAPSHOT not in Path(conf.__file__).resolve().parents:
        raise RuntimeError(f'Wrong source tree: {conf.__file__}')
    if conf.MODEL_REVISION != 'tapered-pemfc-two-phase-v9-graded-probe':
        raise RuntimeError(f'Wrong revision: {conf.MODEL_REVISION}')
    source = Path(geometry.__file__).parent
    source_hashes = {str(p.relative_to(EXPECTED_SNAPSHOT)):sha(p)
                     for p in source.rglob('*') if p.is_file() and '__pycache__' not in p.parts}
    ARCHIVE.mkdir(exist_ok=True)
    (ARCHIVE/'source').mkdir(exist_ok=True)
    for name in ('geometry.py','config.py','case.py'):
        shutil.copyfile(source/name, ARCHIVE/'source'/name)
    cases = [MESH_ROOT/f'{design}-{mesh}' for design in ('CFC','IGA') for mesh in ('coarse','medium','fine')]
    config = conf.TaperedConfig(mesh='coarse')
    for bits in itertools.product((0.,1.), repeat=4):
        case = MESH_ROOT/('corner-'+''.join(str(int(v)) for v in bits))
        if case.exists():
            if not args.existing: raise ValueError(f'Refusing to overwrite corner: {case}')
        else: generate_case(case, conf.decode(bits, config), config)
        cases.append(case)
    runtime = Runtime(backend='docker',timeout_s=600)
    info = runtime.resolve({'checkMesh'})
    results = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        tasks = {pool.submit(check_one, case, runtime, info, args.phase):case for case in cases}
        for task in as_completed(tasks):
            result = task.result();results.append(result)
            print(f'{result["name"]}: {"PASS" if result["mesh_ok"] else "FAIL"}; cells={result["cells"]}; '
                  f'weight={result["minimum_face_weight_independent"]:.6g}; '
                  f'nonorth={result["maximum_nonorthogonality_deg"]}; skew={result["maximum_skewness"]}', flush=True)
    unchanged = all(sha(EXPECTED_SNAPSHOT/name)==value for name,value in source_hashes.items())
    summary = dict(created_at_utc=datetime.now(timezone.utc).isoformat(), runtime=info,
        snapshot=str(EXPECTED_SNAPSHOT), source_sha256=source_hashes, source_files_unchanged=unchanged,
        maximum_concurrent_checkmesh_jobs=2, quality_thresholds_changed=False,
        production_edited=False, cfd_solves_launched=False,
        all_passed=all(r['mesh_ok'] and r['input_files_unchanged'] for r in results),
        phase=args.phase, cases=sorted(results,key=lambda r:r['name']))
    (ARCHIVE/('summary.json' if args.phase=='production' else 'summary-extended.json')).write_text(json.dumps(summary,indent=2)+'\n')
    if not summary['all_passed'] or not unchanged: raise SystemExit(1)


if __name__ == '__main__': main()
