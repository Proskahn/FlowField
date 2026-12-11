#!/usr/bin/env python3
"""Re-extract actual P012 runs and reject corrupt saved fields in temporary copies.

No CFD is launched and source cases are never modified. The supplied cases
must be complete, independently qualified runs of the current implementation.
"""

import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import tempfile

import numpy as np

from flowfield.evaluation import CaseEvaluator, write_json
from flowfield.problems.level4_high_dimensional_topology.p012.config import TopologyConfig
from flowfield.problems.level4_high_dimensional_topology.p012.evaluation import CASE
from flowfield.problems.level4_high_dimensional_topology.p012.mesh import mesh_description
from flowfield.problems.level4_high_dimensional_topology.p012.metrics import block, extract_metrics, values
from flowfield.problems.level1_small_continuous.p009.verification import mesh_list


def encoded(array):
    if array.ndim == 1:
        kind = 'scalar'
        lines = [f'{v:.16g}' for v in array]
    else:
        kind = 'vector'
        lines = ['('+' '.join(f'{v:.16g}' for v in row)+')' for row in array]
    return f'nonuniform List<{kind}> {len(array)}\n(\n'+'\n'.join(lines)+'\n)'


def replace_internal(path, array):
    text = path.read_text()
    updated, count = re.subn(r'\binternalField\s+.*?;', lambda _: 'internalField '+encoded(array)+';', text, count=1, flags=re.S)
    if count != 1:
        raise ValueError('Missing internal field in mutation fixture')
    path.write_text(updated)


def replace_patch(path, patch, array):
    text = path.read_text()
    match = re.search(r'\b'+re.escape(patch)+r'\s*\{(.*?)\}', text, re.S)
    if not match:
        raise ValueError('Missing patch in mutation fixture')
    updated, count = re.subn(r'\bvalue\s+.*?;', lambda _: 'value '+encoded(array)+';', match[1], count=1, flags=re.S)
    if count != 1:
        raise ValueError('Missing patch value in mutation fixture')
    path.write_text(text[:match.start(1)]+updated+text[match.end(1):])


def patch_range(case, patch):
    body = block((case/'constant/polyMesh/boundary').read_text(), patch)
    return int(re.search(r'startFace\s+(\d+)', body)[1]), int(re.search(r'nFaces\s+(\d+)', body)[1])


def mutate(case, config, step, kind):
    latest = case/str(step)
    geometry = json.loads((case/'design.json').read_text())
    n = len(geometry['indicator'])
    if kind == 'interior_pressure':
        field = latest/'p'
        array = values(field.read_text(), 'internalField', n)
        m = mesh_description(config)
        middle = m['stub_cells']+config.mesh_cells//2
        array[m['cells'].index((middle, middle, 0))] += 1.
        replace_internal(field, array)
    elif kind == 'stub_wall_velocity':
        field = latest/'U'
        start, count = patch_range(case, 'walls')
        owner = mesh_list(case/'constant/polyMesh/owner', int)[start:start+count]
        index = next(i for i, cell in enumerate(owner) if not geometry['design_mask'][cell])
        array = values(block(field.read_text(), 'walls'), 'value', count, 3)
        array[index] = (.123, 0., 0.)
        replace_patch(field, 'walls', array)
    elif kind == 'inlet_temperature':
        field = latest/'T'
        _, count = patch_range(case, 'inlet')
        array = values(block(field.read_text(), 'inlet'), 'value', count)
        array += .25
        replace_patch(field, 'inlet', array)
    elif kind == 'outlet_backflow':
        field = latest/'phi'
        _, count = patch_range(case, 'outlet')
        array = values(block(field.read_text(), 'outlet'), 'value', count)
        previous = float(array[0])
        array[0] = -abs(previous)
        array[1] += previous-array[0]  # Preserve the global outlet flow.
        replace_patch(field, 'outlet', array)
    elif kind == 'pressure_dimensions':
        field = latest/'p'
        text, count = re.subn(r'dimensions\s*\[[^]]+\]', 'dimensions [1 -1 -2 0 0 0 0]', field.read_text(), count=1)
        if count != 1:
            raise ValueError('Missing field dimensions in mutation fixture')
        field.write_text(text)
    else:
        raise ValueError('Unknown mutation')


def audit_case(case):
    case = Path(case).resolve()
    baseline = CaseEvaluator(CASE).extract_results(case)
    manifest = json.loads((case/'case.json').read_text())
    config = TopologyConfig(**manifest['config'])
    step = baseline['metrics']['iteration']
    observed = {}
    for kind in ('interior_pressure', 'stub_wall_velocity', 'inlet_temperature', 'outlet_backflow', 'pressure_dimensions'):
        with tempfile.TemporaryDirectory(prefix='p012-field-audit-') as tmp:
            copy = Path(tmp)/'case'
            shutil.copytree(case, copy, ignore=shutil.ignore_patterns('bin'))
            mutate(copy, config, step, kind)
            try:
                extract_metrics(copy, config)
            except ValueError as exc:
                observed[kind] = dict(rejected=True, reason=str(exc))
            else:
                raise AssertionError(f'Corrupt {kind} passed qualification in {case}')
    return dict(case=str(case), config_sha256=config.fingerprint,
                objective=baseline['objective'], baseline_checks=baseline['metrics']['checks'],
                final_field_sha256={name: hashlib.sha256((case/str(step)/name).read_bytes()).hexdigest()
                                    for name in ('p', 'U', 'T', 'phi')}, mutations=observed)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cases', nargs='+', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error('Output already exists; choose a fresh report path')
    results = [audit_case(case) for case in args.cases]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, dict(status='passed', scope='Saved-field qualification and corruption rejection; no CFD rerun', cases=results))
    print(f'Passed {len(results)} baseline re-extractions and {5*len(results)} corrupted-field rejections: {args.output}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
