#!/usr/bin/env python3
"""Read immutable P011 final fields and compare pressure/velocity observables.

No CFD is executed and no case is changed. Port area means, local extrema,
and whole-electrode extrema are reported separately; this tool does not
replace the optimization objective or establish agreement with the paper.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
from types import SimpleNamespace

import numpy as np
from flowfield.problems.level1_small_continuous.p011.geometry import LENGTH_MM, RESOLUTION
from flowfield.problems.level1_small_continuous.p011.metrics import mesh_arrays, values, block

MATERIALS = ('cathode_plate', 'cathode_channel', 'cathode_gdl', 'cathode_cl',
             'membrane', 'anode_cl', 'anode_gdl', 'anode_channel', 'anode_plate')


def inspect_case(label, case, output):
    case = case.resolve()
    manifest = json.loads((case/'case.json').read_text())
    # Read historical input literally. Do not apply current default values to
    # a previously executed configuration while reporting its field meaning.
    recorded = manifest['config']
    config = SimpleNamespace(**recorded)
    design = json.loads((case/'design.json').read_text())
    status = json.loads((case/'postProcessing/p011/status.json').read_text())
    if status.get('converged') is not True:
        raise ValueError(f'{label}: case has not finished converged')
    iteration = int(status['iteration']); latest = case/str(iteration)
    geometry = mesh_arrays(case, design, config)
    material = geometry['material']; volume = geometry['volumes']
    centers = geometry['centers']; count = len(material)
    ptext = (latest/'p').read_text()
    pressure = values(ptext, 'internalField', count)
    velocity = values((latest/'U').read_text(), 'internalField', count, 3)
    speed = np.linalg.norm(velocity, axis=1)
    if not np.isfinite(pressure).all() or not np.isfinite(velocity).all():
        raise ValueError(f'{label}: nonfinite pressure/velocity field')
    result = dict(label=label, case_directory=str(case), iteration=iteration,
        model_revision=manifest['model_revision'], recorded_config=recorded,
        pressure_field='Gas mechanical pressure p in Pa, gauge zero at outlets.',
        materials={}, ports={}, physical_gas_aggregates={},
        axial_channel_planes_file=f'{label}-pressure-planes.csv')
    for mat, name in enumerate(MATERIALS):
        mask = material == mat
        data = dict(min_Pa=float(pressure[mask].min()),
            volume_mean_Pa=float(np.average(pressure[mask], weights=volume[mask])),
            max_Pa=float(pressure[mask].max()), range_Pa=float(np.ptp(pressure[mask])),
            physical_gas_pressure=mat in (1, 2, 3, 5, 6, 7))
        if data['physical_gas_pressure']:
            indices = np.flatnonzero(mask)
            imax = indices[np.argmax(pressure[mask])]
            imin = indices[np.argmin(pressure[mask])]
            umax = indices[np.argmax(speed[mask])]
            data.update(max_pressure_location_m=centers[imax].tolist(),
                        min_pressure_location_m=centers[imin].tolist(),
                        max_speed_m_s=float(speed[umax]),
                        max_speed_location_m=centers[umax].tolist())
        result['materials'][name] = data
    for name in ('cathodeInlet', 'cathodeOutlet', 'anodeInlet', 'anodeOutlet'):
        indices = geometry['patches'][name]
        face_pressure = values(block(ptext, name), 'value', len(indices))
        result['ports'][name] = dict(min_Pa=float(face_pressure.min()),
            area_mean_Pa=float(np.average(face_pressure, weights=geometry['area'][indices])),
            max_Pa=float(face_pressure.max()), area_m2=float(geometry['area'][indices].sum()))
    for name, ids in (('cathode', (1, 2, 3)), ('anode', (5, 6, 7)), ('both', (1, 2, 3, 5, 6, 7))):
        mask = np.isin(material, ids)
        lower = float(pressure[mask].min()); upper = float(pressure[mask].max())
        ports = [p for p in result['ports'] if name == 'both' or p.startswith(name)]
        boundary_lower = min(result['ports'][p]['min_Pa'] for p in ports)
        boundary_upper = max(result['ports'][p]['max_Pa'] for p in ports)
        result['physical_gas_aggregates'][name] = dict(internal_min_Pa=lower,
            internal_max_Pa=upper, internal_range_Pa=upper-lower,
            with_port_min_Pa=min(lower, boundary_lower),
            with_port_max_Pa=max(upper, boundary_upper),
            with_port_range_Pa=max(upper, boundary_upper)-min(lower, boundary_lower))
    result['cathode_port_area_mean_drop_Pa'] = (result['ports']['cathodeInlet']['area_mean_Pa']
        - result['ports']['cathodeOutlet']['area_mean_Pa'])
    with (case/'postProcessing/p011/history.csv').open() as stream:
        history = list(csv.DictReader(stream))
    final = history[-1]
    if int(float(final['iteration'])) != iteration:
        raise ValueError(f'{label}: final history and status iterations differ')
    result['final_history'] = {key: float(value) for key, value in final.items()}
    result['port_drop_matches_history'] = bool(np.isclose(result['cathode_port_area_mean_drop_Pa'],
        float(final['pressure_drop_Pa']), rtol=1e-10, atol=1e-10))
    if not result['port_drop_matches_history']:
        raise ValueError(f'{label}: saved port pressure disagrees with reported objective pressure')
    # For tapered mapped cells, centres in a logical axial slab need not have
    # identical x. Bin by the prescribed logical plane index instead.
    nx = RESOLUTION[config.mesh][0]; length = LENGTH_MM*1e-3
    axial_index = np.minimum(nx-1, np.floor(centers[:, 0]/length*nx).astype(int))
    rows = []
    for mat, electrode in ((1, 'cathode'), (7, 'anode')):
        for ix in range(nx):
            mask = (material == mat) & (axial_index == ix)
            rows.append(dict(electrode=electrode, axial_index=ix,
                x_volume_mean_m=float(np.average(centers[mask, 0], weights=volume[mask])),
                p_volume_mean_Pa=float(np.average(pressure[mask], weights=volume[mask])),
                p_min_Pa=float(pressure[mask].min()), p_max_Pa=float(pressure[mask].max()),
                speed_volume_mean_m_s=float(np.average(speed[mask], weights=volume[mask])),
                speed_max_m_s=float(speed[mask].max())))
    with (output/result['axial_channel_planes_file']).open('x') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0]); writer.writeheader(); writer.writerows(rows)
    inputs = [case/'case.json', case/'design.json', latest/'p', latest/'U',
        case/'postProcessing/p011/status.json', case/'postProcessing/p011/history.csv']
    inputs += [case/'constant/polyMesh'/name for name in ('points', 'faces', 'owner', 'neighbour', 'boundary')]
    result['input_sha256'] = {str(path.relative_to(case)): hashlib.sha256(path.read_bytes()).hexdigest()
                             for path in inputs}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', action='append', required=True, metavar='LABEL=PATH')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite diagnostic evidence: {output}')
    cases = []
    for specification in args.case:
        label, separator, path = specification.partition('=')
        if not separator or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', label):
            raise ValueError('--case must use LABEL=PATH with a simple filename-safe label')
        if label in {previous for previous, _ in cases}:
            raise ValueError(f'Duplicate case label: {label}')
        cases.append((label, Path(path)))
    output.mkdir(parents=True)
    report = dict(scope='Read-only immutable final-field diagnostics, not paper validation.',
        distinctions=['Port area mean pressure is the existing optimization observable.',
            'Local/global max-minus-min pressure is a different observable and may be mesh/corner sensitive.',
            'Solid/membrane pressure entries are inactive placeholders and excluded from gas aggregates.',
            'Axial CSV rows are channel cell-volume means in logical slabs, not sampled boundary-face pressures.'],
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        cases=[inspect_case(label, case, output) for label, case in cases])
    (output/'pressure-diagnostic.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(output/'pressure-diagnostic.json')
    for result in report['cases']:
        print(result['label'], 'port dp=', result['cathode_port_area_mean_drop_Pa'],
              'cathode range=', result['physical_gas_aggregates']['cathode']['with_port_range_Pa'],
              'channel max U=', result['materials']['cathode_channel']['max_speed_m_s'])


if __name__ == '__main__':
    main()
