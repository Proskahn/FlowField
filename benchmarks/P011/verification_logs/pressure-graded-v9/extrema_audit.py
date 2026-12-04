#!/usr/bin/env python3
"""Locate pressure extrema; keep disconnected-electrode ranges diagnostic only."""
import csv
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from reconstruct import block, read_mesh, values

HERE = Path(__file__).resolve().parent
NAMES = {1: 'cathode_channel', 2: 'cathode_GDL', 3: 'cathode_CL',
         5: 'anode_CL', 6: 'anode_GDL', 7: 'anode_channel'}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(case):
    root = Path(case['case_directory'])
    manifest = json.loads((root / 'case.json').read_text())
    design = json.loads((root / 'design.json').read_text())
    final = root / str(case['iteration'])
    nc = int(manifest['cells'])
    mesh = read_mesh(root, nc)
    text = (final / 'p').read_text()
    p = values(text, 'internalField', nc)
    mat = values((final / 'material').read_text(), 'internalField', nc).astype(int)
    regions = {}
    for region_id, name in NAMES.items():
        idx = np.flatnonzero(mat == region_id)
        small, large = idx[np.argmin(p[idx])], idx[np.argmax(p[idx])]
        regions[name] = dict(min_Pa=float(p[small]), max_Pa=float(p[large]),
            min_cell=int(small), max_cell=int(large),
            min_location_m=mesh['centers'][small].tolist(),
            max_location_m=mesh['centers'][large].tolist())
    points = []
    for name, row in regions.items():
        points.extend([dict(p_Pa=row['min_Pa'], region=name, support='cell_center',
                            location_m=row['min_location_m']),
                       dict(p_Pa=row['max_Pa'], region=name, support='cell_center',
                            location_m=row['max_location_m'])])
    for patch in ('cathodeInlet', 'cathodeOutlet', 'anodeInlet', 'anodeOutlet'):
        idx = mesh['patches'][patch]
        patchtext = block(text, patch)
        if re.search(r'\bvalue\s', patchtext):
            pb = values(patchtext, 'value', len(idx))
        else:
            assert re.search(r'\btype\s+zeroGradient\s*;', patchtext)
            pb = p[mesh['o'][idx]]
        for i in (np.argmin(pb), np.argmax(pb)):
            points.append(dict(p_Pa=float(pb[i]), region=patch, support='boundary_face',
                               location_m=mesh['face_centers'][idx[i]].tolist()))
    combined = {}
    for name, prefix in [('cathode', 'cathode'), ('anode', 'anode'), ('both_electrodes', '')]:
        selected = [q for q in points if q['region'].startswith(prefix)]
        low, high = min(selected, key=lambda q:q['p_Pa']), max(selected, key=lambda q:q['p_Pa'])
        combined[name] = dict(minimum=low, maximum=high, range_Pa=high['p_Pa']-low['p_Pa'])
    previous_range = case['pressure_definitions']['both_electrodes_gas_range_including_ports_Pa']
    with (root / 'postProcessing/p011/history.csv').open() as stream:
        history = list(csv.DictReader(stream))[-1]
    j = float(history['current_cathode_A']) / design['active_area_m2'] / 1e4
    geom = re.search(r'-(CFC|IGA|GA)-', case['label'])[1]
    paper = dict(CFC=dict(j_A_cm2=1.2021, dp_Pa=14.23), IGA=dict(j_A_cm2=1.4307, dp_Pa=16.05), GA=dict(j_A_cm2=1.3729, dp_Pa=15.88))[geom]
    both = combined['both_electrodes']['range_Pa']
    return dict(label=case['label'], iteration=case['iteration'], geometry=geom,
        model_revision=case['model_revision'], configuration={key:manifest['config'][key] for key in (
            'membrane_conductivity_model', 'water_transport_model', 'net_water_transport_coefficient')},
        current_density_A_cm2=j, paper_reference=paper,
        current_error_percent=100*(j/paper['j_A_cm2']-1),
        valid_cathode_port_drop_Pa=case['pressure_definitions']['static_area_drop_Pa'],
        both_electrode_range_error_against_paper_cathode_drop_percent=100*(both/paper['dp_Pa']-1),
        field_regions=regions, range_observables=combined,
        extraction_note='The generic diagnostic included both electrode cell values and cathode ports. This audit explicitly also includes both anode ports.',
        added_anode_ports_change_range_Pa=both-previous_range,
        input_sha256={'case.json':sha(root/'case.json'), 'design.json':sha(root/'design.json'),
            'history.csv':sha(root/'postProcessing/p011/history.csv'),
            'p':sha(final/'p'), 'material':sha(final/'material')})


def main():
    source = HERE / 'pressure-reconstruction.json'
    reconstruction = json.loads(source.read_text())
    rows = [audit(case) for case in reconstruction['cases']]
    report = dict(scope='Read-only graded warm-start v9 pressure-observable audit; not a new CFD run.',
        production_changes=False, paper_validated=False,
        source_definitions='Li2026 Eq19 explicitly uses cathode pressure drop in pressure times inlet volume flow. Fig6 writes Delta-p-c. Xia2021 Eq28 likewise uses cathode pressure difference times cathode inlet flow.',
        interpretation='A pressure range mixing the cathode maximum and anode minimum spans separate gas domains. It is an observable hypothesis for undocumented postprocessing, not cathode inlet-to-outlet pumping loss, and is not adopted as the objective.',
        gauge_caveat='A common pressure offset cancels in a range; however, cathode and anode gas pressure solves are disconnected and each has its own outlet reference. Cross-electrode ranges depend on their relative reference. Separate port pressure differences are invariant under independent constant offsets to either gas domain.',
        parser_note='The original generic range omitted anode ports but retained all anode gas cells. This supplement checks all four ports explicitly; numerical changes are reported per case.',
        input_sha256={'pressure-reconstruction.json':sha(source)}, script_sha256=sha(Path(__file__)),
        cases=rows)
    (HERE/'extrema-audit.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    for row in rows:
        r=row['range_observables']['both_electrodes']
        print(row['label'], 'j=',row['current_density_A_cm2'], 'cathode_port=',row['valid_cathode_port_drop_Pa'],
              'both_range=',r['range_Pa'], 'minimum=',r['minimum']['region'],r['minimum']['p_Pa'],
              'maximum=',r['maximum']['region'],r['maximum']['p_Pa'],
              'error%=',row['both_electrode_range_error_against_paper_cathode_drop_percent'],
              'anode_ports_delta=',row['added_anode_ports_change_range_Pa'])


if __name__ == '__main__':
    main()
