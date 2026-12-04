#!/usr/bin/env python3
"""Summarize graded warm-start pressure observables without changing the model."""
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
pressure_path=HERE/'pressure-reconstruction.json'
extrema_path=HERE/'extrema-audit.json'
protocol_path=HERE/'protocol-audit.json'
previous_path=HERE.parent/'pressure-default-v9/pressure-reconstruction.json'
pressure=json.loads(pressure_path.read_text())
extrema={row['label']:row for row in json.loads(extrema_path.read_text())['cases']}
protocol={row['label']:row for row in json.loads(protocol_path.read_text())['cases']}
previous={row['label']:row for row in json.loads(previous_path.read_text())['cases']}
rows=[]
for case in pressure['cases']:
    label=case['label']; e=extrema[label]; init=protocol[label]
    d=case['pressure_definitions']; old=previous[label.replace('warm-','default-',1)]['pressure_definitions']
    cath=e['range_observables']['cathode']; both=e['range_observables']['both_electrodes']
    rows.append(dict(label=label,design=init['design'],mesh=init['mesh'],iteration=case['iteration'],
        actual_model_revision=init['actual_model_revision'],actual_mesh_policy=init['actual_mesh_policy'],
        actual_voltage_ramp_iterations=init['actual_voltage_ramp_iterations'],
        source_case=init['initialization']['source_case'],source_iteration=init['initialization']['source_iteration'],
        source_revision=init['initialization']['source_revision'],
        current_density_A_cm2=e['current_density_A_cm2'],
        cathode_static_port_drop_Pa=d['static_area_drop_Pa'],
        cathode_total_volume_weighted_port_drop_Pa=d['total_volume_flow_drop_Pa'],
        total_minus_static_Pa=d['total_volume_flow_drop_Pa']-d['static_area_drop_Pa'],
        cathode_only_gas_range=cath,both_electrode_gas_range=both,
        paper_cathode_pressure_drop_Pa=e['paper_reference']['dp_Pa'],
        static_port_drop_error_vs_paper_percent=100*(d['static_area_drop_Pa']/e['paper_reference']['dp_Pa']-1),
        both_electrode_range_error_vs_paper_cathode_drop_percent=e['both_electrode_range_error_against_paper_cathode_drop_percent'],
        global_cathode_channel_cell_center_max_speed_m_s=case['cathode_peak_speed_m_s'],
        cathode_inlet_Q_m3_s=case['ports']['cathodeInlet']['volume_flow_from_conserved_molar_flux_m3_s'],
        cathode_outlet_Q_m3_s=case['ports']['cathodeOutlet']['volume_flow_from_conserved_molar_flux_m3_s'],
        previous_ungraded_v9_comparison=dict(
            cathode_static_port_drop_change_Pa=d['static_area_drop_Pa']-old['static_area_drop_Pa'],
            cathode_static_port_drop_change_percent=100*(d['static_area_drop_Pa']/old['static_area_drop_Pa']-1),
            cathode_gas_range_change_Pa=cath['range_Pa']-old['all_cathode_gas_range_including_ports_Pa'],
            both_electrode_gas_range_change_Pa=both['range_Pa']-old['both_electrodes_gas_range_including_ports_Pa'])))
mesh_changes=[]
for geom in ('CFC','IGA'):
    by_mesh={row['mesh']:row for row in rows if row['design']==geom}
    for level in ('coarse','medium'):
        a,b=by_mesh[level],by_mesh['fine']
        mesh_changes.append(dict(design=geom,from_mesh=level,to_mesh='fine',
            current_change_percent=100*(b['current_density_A_cm2']/a['current_density_A_cm2']-1),
            static_port_drop_change_percent=100*(b['cathode_static_port_drop_Pa']/a['cathode_static_port_drop_Pa']-1),
            both_electrode_range_change_percent=100*(b['both_electrode_gas_range']['range_Pa']/a['both_electrode_gas_range']['range_Pa']-1)))
maximum_dynamic_bound=max(case['rigorous_saved_port_dynamic_pressure_bound_Pa'] for case in pressure['cases'])
summary=dict(scope='Independent pressure-observable extraction of seven successful graded-warm cases.',
    production_or_case_changes=False,new_CFD_runs=False,paper_validated=False,
    actual_protocol='Recorded warm interpolation from converged v9 fields; voltage ramp1. These runs are not relabeled as cold ramp80 production runs.',
    source_and_target_hashes_verified=True,
    warning='Both-electrode ranges mix separate cathode and anode gas circuits. Numerical proximity to a published cathode pressure drop is an observable hypothesis, not pressure-drop agreement.',
    cases=rows,mesh_changes=mesh_changes,
    maximum_saved_state_normalized_total_static_bound_Pa=maximum_dynamic_bound,
    input_sha256={str(path):hashlib.sha256(path.read_bytes()).hexdigest()
                  for path in (pressure_path,extrema_path,protocol_path,previous_path)},
    script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
(HERE/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
lines=['# Graded v9 warm-start pressure audit','',
    'All seven `graded-warm` cases passed saved-result and convergence gates before field extraction. No CFD run, case edit, physical-parameter change, or production edit was made by this audit. Actual revisions and initialization records are preserved; these diagnostics do not establish paper agreement.','',
    '| Design / mesh | Static cathode port Δp Pa | Total cathode port Δp Pa | Cathode-only gas range Pa | Both-electrode gas range Pa |',
    '|---|---:|---:|---:|---:|']
for row in rows:
    lines.append(f"| {row['design']} / {row['mesh']} | {row['cathode_static_port_drop_Pa']:.6f} | {row['cathode_total_volume_weighted_port_drop_Pa']:.6f} | {row['cathode_only_gas_range']['range_Pa']:.6f} | {row['both_electrode_gas_range']['range_Pa']:.6f} |")
lines += ['', 'Static Δp is the area-mean cathode inlet pressure minus outlet pressure. Total Δp uses positive conserved volume-flow weighting of p + ρ|U|²/2. All computed static area/volume/mass averages and the inlet-normalized static pressure-work expression agree for the uniform inlet/zero-gauge outlet states.', '',
    f'The largest saved-state dynamic-pressure bound for any of the positive normalized port weightings is {maximum_dynamic_bound:.6f} Pa. Static versus total pressure cannot supply the approximately 9–10 Pa remaining gap to the paper’s cathode drops (CFC 14.23 Pa, IGA 16.05 Pa, GA 15.88 Pa).', '',
    'The cathode-only range additionally samples porous GDL/CL values; the both-electrode range also crosses into the separate anode circuit. Neither is cathode inlet-to-outlet pumping loss. A whole-cell range close to a printed number remains an undocumented-observable hypothesis. Li2026 Eq19/Fig6 and Xia2021 Eq28 specify cathode pressure difference times cathode inlet flow; they do not justify subtracting an anode CL minimum from a cathode CL maximum.', '',
    '| Design / mesh | Cathode-only minimum / maximum region | Both-electrode minimum / maximum region |',
    '|---|---|---|']
for row in rows:
    c,b=row['cathode_only_gas_range'],row['both_electrode_gas_range']
    lines.append(f"| {row['design']} / {row['mesh']} | {c['minimum']['region']} / {c['maximum']['region']} | {b['minimum']['region']} / {b['maximum']['region']} |")
lines += ['', 'All extrema values, cell-center/boundary support, and exact three-dimensional coordinates are in `extrema-audit.json` and `summary.json`. Fine-case both-electrode extrema are:','']
for row in rows:
    if row['mesh']!='fine': continue
    b=row['both_electrode_gas_range']; low,high=b['minimum'],b['maximum']
    fmt=lambda point:'('+', '.join(f'{v*1000:.6f}' for v in point)+') mm'
    lines.append(f"- {row['design']}: minimum {low['p_Pa']:.6f} Pa in {low['region']} at {fmt(low['location_m'])}; maximum {high['p_Pa']:.6f} Pa in {high['region']} at {fmt(high['location_m'])}.")
revisions=sorted({row['actual_model_revision'] for row in rows})
policies=sorted({row['actual_mesh_policy'] for row in rows})
lines += ['', 'The actual recorded model revision(s) are '+', '.join('`'+value+'`' for value in revisions)+', and mesh policy/policies '+', '.join('`'+value+'`' for value in policies)+'. Warm fields were linearly interpolated in z within matching logical i,j/material columns, with recorded endpoint extrapolation and shared convex weights; destination boundaries were retained. All seven use voltage ramp **1 iteration**. They are not represented as cold-start ramp80 runs. Cold-start controls belong to the separate study audit.', '',
    '`protocol-audit.json` preserves each complete initialization record and verifies the recorded source saved-field/input hashes, target initial-field hashes, target input hashes, actual binary, geometry/configuration identities, and successful final result/status. Source and target case paths and source iteration/revision remain explicit. Compact copies of each actual case/result/status are under `cases/`. Final pressure/flow/mesh hashes are in `pressure-reconstruction.json`.', '',
    'The [ungraded v9 investigation](../pressure-default-v9/README.md) provides the quantitative pressure-definition, feed/current consistency, global water-budget, and velocity-frame discussion. The [primary-source pressure audit](../pressure-definition-reconstruction-v9/README.md) preserves Eq19/Fig6 and cited-source evidence. The reported CFC velocity provides an approximately 4.5 Pa laminar hydraulic scale compatible with approximately 5 Pa port losses, only as a conditional scale check; it is not an exact inlet-flow inference. The [velocity-frame audit](../velocity-frame-v9/assessment.txt) and unspecified spatial selection of the paper’s plotted maxima remain limitations.', '',
    'Same-mesh differences from the previous ungraded v9 states and refinement changes are recorded in `summary.json`; no output scaling or observable substitution was applied.', '',
    'Reproduce after retaining all source and target cases and the neighboring prior audit:', '',
    '```bash', '.venv/bin/python benchmarks/P011/verification_logs/pressure-graded-v9/run_audit.py', '```', '',
    'The runner refuses unsuccessful/inconsistent runs or changed recorded provenance, rebuilds this archive’s reports, and updates `inventory.json`. Parsers are frozen local copies; no mutable production defaults are imported.']
(HERE/'README.md').write_text('\n'.join(lines)+'\n')
print('Created graded pressure summary for',len(rows),'successful warm cases.')
for row in rows:
    print(row['label'],'static=',row['cathode_static_port_drop_Pa'],
          'total=',row['cathode_total_volume_weighted_port_drop_Pa'],
          'cathode range=',row['cathode_only_gas_range']['range_Pa'],
          'both range=',row['both_electrode_gas_range']['range_Pa'])
