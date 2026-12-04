#!/usr/bin/env python3
"""Summarize the completed pressure and port-inventory audits."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
pressure_path = HERE / 'pressure-reconstruction.json'
extrema_path = HERE / 'extrema-audit.json'
water_path = HERE / 'water-flow-audit.json'
old_path = HERE.parent / 'pressure-definition-reconstruction-v9/pressure-reconstruction.json'
reference_path = HERE.parent.parent / 'reference.json'
frame_audit_path = HERE.parent / 'velocity-frame-v9/assessment.txt'
pressure = json.loads(pressure_path.read_text())
extrema = {row['label']:row for row in json.loads(extrema_path.read_text())['cases']}
water = {row['label']:row for row in json.loads(water_path.read_text())['cases']}
old = {row['label']:row for row in json.loads(old_path.read_text())['cases']}
reference = json.loads(reference_path.read_text())
(HERE/'source/reference-observable-notes.json').write_text(json.dumps(dict(
    source_path=str(reference_path), source_sha256=hashlib.sha256(reference_path.read_bytes()).hexdigest(),
    mesh_test=reference['mesh_test'], comparison_warning=reference['comparison_warning']),indent=2)+'\n')
rows = []
for case in pressure['cases']:
    label=case['label']; e=extrema[label]; w=water[label]; v8=old[label]
    d=case['pressure_definitions']; previous=v8['pressure_definitions']
    cfg=json.loads((Path(case['case_directory'])/'case.json').read_text())['config']
    oldcfg=json.loads((Path(v8['case_directory'])/'case.json').read_text())['config']
    rows.append(dict(label=label, geometry=e['geometry'], mesh=label.rsplit('-',1)[-1],
        current_density_A_cm2=e['current_density_A_cm2'], current_error_percent=e['current_error_percent'],
        cathode_static_port_drop_Pa=d['static_area_drop_Pa'],
        cathode_total_volume_weighted_port_drop_Pa=d['total_volume_flow_drop_Pa'],
        total_minus_static_Pa=d['total_volume_flow_drop_Pa']-d['static_area_drop_Pa'],
        both_electrode_range_Pa=e['range_observables']['both_electrodes']['range_Pa'],
        both_electrode_range_minimum=e['range_observables']['both_electrodes']['minimum'],
        both_electrode_range_maximum=e['range_observables']['both_electrodes']['maximum'],
        cathode_static_error_vs_paper_percent=100*(d['static_area_drop_Pa']/e['paper_reference']['dp_Pa']-1),
        both_electrode_range_error_vs_paper_cathode_drop_percent=e['both_electrode_range_error_against_paper_cathode_drop_percent'],
        peak_cathode_speed_m_s=case['cathode_peak_speed_m_s'],
        cathode_inlet_Q_m3_s=w['cathode_inlet_volume_m3_s'], cathode_outlet_Q_m3_s=w['cathode_outlet_volume_m3_s'],
        cathode_outlet_to_inlet_molar_ratio=w['cathode_outlet_to_inlet_molar_ratio'],
        net_water_per_proton=w['net_water_per_proton_from_anode_inventory'],
        global_water_inventory_relative_residual=w['global_water_inventory_relative_residual'],
        v8_to_v9=dict(static_drop_change_Pa=d['static_area_drop_Pa']-previous['static_area_drop_Pa'],
            static_drop_change_percent=100*(d['static_area_drop_Pa']/previous['static_area_drop_Pa']-1),
            both_electrode_range_change_Pa=e['range_observables']['both_electrodes']['range_Pa']-previous['both_electrodes_gas_range_including_ports_Pa'],
            peak_speed_change_m_s=case['cathode_peak_speed_m_s']-v8['cathode_peak_speed_m_s'],
            recorded_configuration_differences={key:dict(v8=oldcfg.get(key),v9=cfg.get(key))
                for key in sorted(set(oldcfg)|set(cfg)) if oldcfg.get(key)!=cfg.get(key)})))
mesh_changes=[]
for geom in ('CFC','IGA'):
    indexed={row['mesh']:row for row in rows if row['geometry']==geom}
    for level in ('coarse','medium'):
        a,b=indexed[level],indexed['fine']
        mesh_changes.append(dict(geometry=geom, from_mesh=level, to_mesh='fine',
            current_change_percent=100*(b['current_density_A_cm2']/a['current_density_A_cm2']-1),
            static_drop_change_percent=100*(b['cathode_static_port_drop_Pa']/a['cathode_static_port_drop_Pa']-1),
            both_electrode_range_change_percent=100*(b['both_electrode_range_Pa']/a['both_electrode_range_Pa']-1),
            peak_speed_change_percent=100*(b['peak_cathode_speed_m_s']/a['peak_cathode_speed_m_s']-1)))
summary=dict(scope='Seven successful default v9 reference cases; pressure definitions and conserved water-flow audit.',
    paper_validated=False, production_changes=False, cases=rows, mesh_changes=mesh_changes,
    caveats=['Whole both-electrode extrema mix cathode and anode gas domains and cannot replace cathode port pumping loss.',
        'The source does not establish that its reported maximum velocity has the same spatial selection as the global saved cathode-channel cell-center maximum.',
        'No separately measured or tabulated outlet water/gas flow is available in the target paper; water-flow comparisons are conservation and conditional-budget checks.',
        'Mesh sensitivity of a diagnostic or an apparent pressure-range match does not establish paper replication.'],
    input_sha256={str(path):hashlib.sha256(path.read_bytes()).hexdigest()
                  for path in (pressure_path,extrema_path,water_path,old_path,reference_path,frame_audit_path)},
    script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
(HERE/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
lines=['# Default v9 pressure and water-flow audit','',
    'All seven cases passed their saved successful-result and convergence gates before any field extraction. No CFD was launched or production/case file changed by this audit. These diagnostics do not establish paper validation.','',
    '| Design / mesh | j A/cm² | Cathode static port Δp Pa | Cathode total port Δp Pa | Both-electrode gas range Pa | Global cathode max speed m/s | Cathode outlet Q m³/s |',
    '|---|---:|---:|---:|---:|---:|---:|']
for row in rows:
    lines.append(f"| {row['geometry']} / {row['mesh']} | {row['current_density_A_cm2']:.6f} | {row['cathode_static_port_drop_Pa']:.6f} | {row['cathode_total_volume_weighted_port_drop_Pa']:.6f} | {row['both_electrode_range_Pa']:.6f} | {row['peak_cathode_speed_m_s']:.6f} | {row['cathode_outlet_Q_m3_s']:.8e} |")
maximum_total_change=max(abs(row['total_minus_static_Pa']) for row in rows)
maximum_dynamic_bound=max(row['rigorous_saved_port_dynamic_pressure_bound_Pa'] for row in pressure['cases'])
lines += ['', 'Paper reference values: CFC j = 1.2021 A/cm², Δp = 14.23 Pa, reported maximum velocity = 0.824 m/s; IGA j = 1.4307 A/cm², Δp = 16.05 Pa, reported maximum velocity = 0.909 m/s; GA j = 1.3729 A/cm² and Δp = 15.88 Pa.', '',
    'The static port difference is the area-mean cathode inlet pressure minus the outlet mean. Area, conserved volume-flow, conserved mass-flow static means and inlet-normalized static pressure work agree for the uniform inlet/zero-gauge outlet states. Total pressure uses p + ρ|U|²/2 and positive conserved volume-flow weights. It remains a separate diagnostic.', '',
    f'Across these seven cases, changing from static to total pressure changes the volume-weighted port drop by at most {maximum_total_change:.6f} Pa. The rigorous saved-state dynamic-pressure bound for any of the positive normalized area/volume/mass weightings is at most {maximum_dynamic_bound:.6f} Pa. This change cannot supply the roughly 9–10 Pa missing from the cathode port comparison.', '',
    'The whole-electrode range combines the maximum and minimum across both disconnected gas domains. Exact extrema and their coordinates are in `extrema-audit.json`. Even an apparent match to the paper would be an undocumented-observable hypothesis, not a match of cathode pumping work. Li2026 Eq19 and Fig6 specify the cathode pressure drop; Xia2021 Eq28 likewise uses cathode pressure difference times cathode inlet flow. Neither justifies adding an anode CL pressure excursion. Source evidence is in the neighboring `pressure-definition-reconstruction-v9` archive.', '',
    'Li Fig9 shows selected transverse sections and separate channel/GDL interface plots. Its text does not state the selection/domain used for its reported maxima or the exact section coordinates. The maximum here includes all saved cathode-channel cell centers. Their spatial supports are unestablished; the numerical velocity comparison is a scale check, and peak velocity cannot be inverted into an exact recovered inlet flow.', '',
    'The paper fitness, power density and pressure imply Q/A = f·PD/(10⁵·Δp). At the reconstructed 40 mm² active area, GA implies Q = 4.31153×10⁻⁷ m³/s and IGA implies 4.23209×10⁻⁷ m³/s, differing by 1.88% beyond printed rounding; the configured feed is 4.01035×10⁻⁷ m³/s. These values cannot recover one exact common author feed or justify tripling it. The ideal square-duct peak/mean factor is 2.096256, so the 0.824 m/s reported CFC peak would imply Q ≈ 3.93082×10⁻⁷ m³/s and Δp ≈ 4.47 Pa only under a fully developed square-profile interpretation. That inverse is a conditional scale check, not an exact flow identification. See the [primary source/definition reconstruction](../pressure-definition-reconstruction-v9/README.md).', '',
    'That roughly 4.5 Pa laminar hydraulic scale is compatible with the computed approximately 5 Pa CFC port loss. The reported 14.23 Pa remains unrecovered by ordinary static/total reporting; viscosity and feed have not been fitted to force agreement. Separately, Fig4a reads approximately 1.099 A/cm² at 0.4 V, while Fig7f CFC power implies 1.2021 A/cm². The former is a visual approximation, not an exact digitized target. Unreported setup differences are possible; this observation does not establish a paper error. The source notes are frozen in `source/reference-observable-notes.json` and the [reference specification](../../reference.json).', '',
    'A separate constitutive limitation is the velocity frame. This reduced model applies Newtonian/Darcy bulk closures to a molar-average velocity. Its species-weighted flux conserves gas mass, but it does not retain every frame correction needed for the paper’s ordinary mass-average momentum system. The [velocity-frame audit](../velocity-frame-v9/assessment.txt) finds small channel corrections and zero direct diffusive-mass contribution at the audited ports, but much larger relative differences inside CLs. Those frozen-field scales do not support a factor-three port correction; they are not a rigorous bound on a coupled re-solve. This limitation also weakens interpretations based on porous-layer point extrema.', '',
    '| Design / mesh | Outlet/inlet gas molar flow | Net water per proton, anode→cathode | Global water relative residual |',
    '|---|---:|---:|---:|']
for row in rows:
    lines.append(f"| {row['geometry']} / {row['mesh']} | {row['cathode_outlet_to_inlet_molar_ratio']:.8f} | {row['net_water_per_proton']:.8f} | {row['global_water_inventory_relative_residual']:.3e} |")
lines += ['', 'Water quantities use conserved molar port fluxes. Net crossover follows minus the total outward anode water flux; a separate cathode balance subtracts ORR product I/(2F). The global residual is total outward water flux minus I/(2F), normalized by the larger of product flow and total inlet water. The gas outlet bound Nc,out ≤ Nc,in + I/(4F) + Wa,in generously allows all incoming water from both electrodes and all ORR product to exit the cathode as vapor. It assumes steady inventory and no external reservoir or inward water at the nominal outlets. The bound is on integrated outlet flow, not on pressure loss with unknown liquid blockage, capillary forces, or internal phase-circulation loops.', '',
    'The paper supplies no independently measured/tabulated cathode outlet gas or water flow. These are conservation and budget checks, not outlet-flow validation against experimental data. Bounds at both the model current and the published current are recorded in `water-flow-audit.json`; the earlier source-derived bounds are in `pressure-definition-reconstruction-v9/water-flow-bounds.md`.', '',
    'At the published CFC/IGA currents, this global inventory bound permits at most 1.2164/1.2330 times the inlet gas molar flow. Under the additional one-pass, no-internal-water-loop, fixed-viscosity local-Poiseuille approximation, applying that maximum flow along the entire channel gives 5.55/7.15 Pa. It cannot close the pressure gap through simple net gas/water routing. This is not a bound on every conservative two-phase model: liquid slugs, contact lines, capillary resistance, and evaporation/condensation with return liquid may alter local resistance or flow without comparable net outlet-flow changes. See the [water-budget derivation and limitations](../pressure-definition-reconstruction-v9/water-flow-bounds.md).', '',
    '| Design | Mesh change | j change | Static Δp change | Both-electrode range change |',
    '|---|---|---:|---:|---:|']
for row in mesh_changes:
    lines.append(f"| {row['geometry']} | {row['from_mesh']} → fine | {row['current_change_percent']:+.3f}% | {row['static_drop_change_percent']:+.3f}% | {row['both_electrode_range_change_percent']:+.3f}% |")
lines += ['', 'The full v8-to-v9 comparison and recorded configuration differences are in `summary.json`. The v8 manifests predate the explicit water-model fields; the v9 recorded net-water coefficient 0.2 is inactive in conservative-multiphase mode and is not the measured net crossover shown above. These comparisons preserve the old archived fields; they do not reinterpret a different pressure observable as a model correction.', '',
    'Reproduce from the repository root, retaining the raw cases in `cases.json` and the previous audit archive:', '',
    '```bash', '.venv/bin/python benchmarks/P011/verification_logs/pressure-default-v9/run_audit.py', '```', '',
    'The runner checks all seven successful results before extraction, re-creates the reports/logs, and updates `inventory.json`. Parsers are frozen local copies, with provenance in `source/extractor-provenance.json`; they import no mutable production defaults. Raw final fields, mesh, status, history and case configuration are hashed in the reports.']
(HERE/'README.md').write_text('\n'.join(lines)+'\n')
print('Created summary.json and README.md for',len(rows),'completed cases.')
