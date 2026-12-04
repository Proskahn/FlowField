#!/usr/bin/env python3
"""Read conserved saved port fluxes only after all reference runs succeeded."""
import csv
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from reconstruct import F, R, block, read_mesh, values

HERE = Path(__file__).resolve().parent
PAPER = dict(CFC=dict(j_A_cm2=1.2021, dp_Pa=14.23, maxU_m_s=.824),
             IGA=dict(j_A_cm2=1.4307, dp_Pa=16.05, maxU_m_s=.909),
             GA=dict(j_A_cm2=1.3729, dp_Pa=15.88))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(case):
    root = Path(case['case_directory'])
    cfg = json.loads((root / 'case.json').read_text())
    design = json.loads((root / 'design.json').read_text())
    final = root / str(case['iteration'])
    nc = int(cfg['cells'])
    mesh = read_mesh(root, nc)
    ports = {}
    for kind in ('Gas', 'React', 'Vapor', 'Liquid'):
        text = (final / ('phi' + kind)).read_text()
        for patch in ('cathodeInlet', 'cathodeOutlet', 'anodeInlet', 'anodeOutlet'):
            flux = values(block(text, patch), 'value', len(mesh['patches'][patch]))
            ports.setdefault(patch, {})[kind + '_outward_mol_s'] = float(flux.sum())
    for row in ports.values():
        row['Water_total_outward_mol_s'] = row['Vapor_outward_mol_s'] + row['Liquid_outward_mol_s']
    with (root / 'postProcessing/p011/history.csv').open() as stream:
        history = list(csv.DictReader(stream))[-1]
    current = float(history['current_cathode_A'])
    reaction_water = current / (2 * F)
    oxygen_sink = current / (4 * F)
    anode_net_water = sum(row['Water_total_outward_mol_s'] for name, row in ports.items() if name.startswith('anode'))
    cathode_net_water = sum(row['Water_total_outward_mol_s'] for name, row in ports.items() if name.startswith('cathode'))
    gas_in = -ports['cathodeInlet']['Gas_outward_mol_s']
    gas_out = ports['cathodeOutlet']['Gas_outward_mol_s']
    water_cathode_in = -ports['cathodeInlet']['Water_total_outward_mol_s']
    water_anode_in = -ports['anodeInlet']['Water_total_outward_mol_s']
    vapor_change = ports['cathodeOutlet']['Vapor_outward_mol_s'] + ports['cathodeInlet']['Vapor_outward_mol_s']
    qin = case['ports']['cathodeInlet']['volume_flow_from_conserved_molar_flux_m3_s']
    qout = case['ports']['cathodeOutlet']['volume_flow_from_conserved_molar_flux_m3_s']
    geom = re.search(r'-(CFC|IGA|GA)-', case['label'])[1]
    paper = PAPER[geom]
    paper_current = paper['j_A_cm2'] * design['active_area_m2'] * 1e4
    molar_to_volume = R * cfg['config']['temperature_K'] / cfg['config']['outlet_pressure']
    actual_upper = gas_in + oxygen_sink + water_anode_in
    paper_upper = gas_in + paper_current / (4 * F) + water_anode_in
    total_water_in = water_cathode_in + water_anode_in
    balance_scale = max(reaction_water, total_water_in)
    velocity = dict(saved_global_cathode_channel_cell_center_max_m_s=case['cathode_peak_speed_m_s'],
        paper_reported_maximum_m_s=paper.get('maxU_m_s'),
        caveat='Li Fig9 shows selected transverse sections and separate channel/GDL interfaces. The published maximum selection/domain and section locations are not stated. Its equivalence to the all-channel cell-center maximum here is unestablished; this comparison is a scale check, not exact velocity validation.')
    if 'maxU_m_s' in paper:
        velocity['relative_difference_percent_unmatched_spatial_support'] = 100 * (case['cathode_peak_speed_m_s'] / paper['maxU_m_s'] - 1)
    return dict(label=case['label'], geometry=geom, iteration=case['iteration'],
        current_A=current, current_density_A_cm2=current / design['active_area_m2'] / 1e4,
        paper_reference=paper, velocity=velocity, signed_port_fluxes=ports,
        cathode_inlet_gas_mol_s=gas_in, cathode_outlet_gas_mol_s=gas_out,
        cathode_outlet_to_inlet_molar_ratio=gas_out/gas_in,
        cathode_inlet_volume_m3_s=qin, cathode_outlet_volume_m3_s=qout,
        cathode_outlet_to_inlet_volume_ratio=qout/qin,
        ORR_product_water_mol_s=reaction_water, ORR_oxygen_sink_mol_s=oxygen_sink,
        net_water_anode_to_cathode_from_anode_port_inventory_mol_s=-anode_net_water,
        net_water_anode_to_cathode_from_cathode_port_inventory_mol_s=cathode_net_water-reaction_water,
        net_water_per_proton_from_anode_inventory=-anode_net_water*F/current,
        global_water_inventory_residual_mol_s=anode_net_water+cathode_net_water-reaction_water,
        global_water_inventory_relative_residual=(anode_net_water+cathode_net_water-reaction_water)/balance_scale,
        cathode_gas_species_identity_residual_mol_s=gas_out-gas_in+oxygen_sink-vapor_change,
        conservative_global_upper_bound=dict(
            formula='Nc,out <= Nc,in + I/(4F) + Wa,in; all both-side inlet water and ORR product allowed in cathode outlet vapor, after subtracting consumed oxygen.',
            actual_current_outlet_molar_upper_mol_s=actual_upper,
            actual_current_outlet_over_inlet_upper=actual_upper/gas_in,
            actual_current_outlet_Q_upper_if_Tin_m3_s=actual_upper*molar_to_volume,
            paper_current_outlet_molar_upper_mol_s=paper_upper,
            paper_current_outlet_over_inlet_upper=paper_upper/gas_in,
            paper_current_outlet_Q_upper_if_Tin_m3_s=paper_upper*molar_to_volume,
            observed_outlet_molar_minus_upper_mol_s=gas_out-actual_upper,
            assumptions='Steady global water inventory; no external reservoir or liquid inlet, no inward water through nominal outlets, no crossover reactions. Volumetric equivalent uses inlet T; actual outlet volume also includes its temperature.',
            limitation='This is an integrated outlet inventory bound, not a local pressure bound. Liquid blockage, capillary forces, or internal evaporation/condensation with return liquid can change local hydraulic resistance or local flow.'),
        input_sha256={'case.json':sha(root/'case.json'),'design.json':sha(root/'design.json'),
            'history.csv':sha(root/'postProcessing/p011/history.csv'),
            **{name:sha(final/name) for name in ('phiGas','phiReact','phiVapor','phiLiquid')}})


def main():
    input_path=HERE/'pressure-reconstruction.json'
    data=json.loads(input_path.read_text())
    rows=[audit(case) for case in data['cases']]
    report=dict(scope='Conserved port water/gas inventory and velocity scale comparison from converged saved v9 fields; no CFD launch or production changes.',
        paper_validated=False,
        water_reference_caveat='The target paper provides no measured or separately tabulated cathode outlet gas/water flow. Comparison is to source stoichiometry, conservation, and the conditional global water budget, not an observed outlet-flow validation target.',
        velocity_reference_caveat=rows[0]['velocity']['caveat'],
        input_sha256=sha(input_path),script_sha256=sha(Path(__file__)),cases=rows)
    (HERE/'water-flow-audit.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    for row in rows:
        print(row['label'], 'Qin=',row['cathode_inlet_volume_m3_s'], 'Qout=',row['cathode_outlet_volume_m3_s'],
              'Nout/Nin=',row['cathode_outlet_to_inlet_molar_ratio'],
              'net_water/proton=',row['net_water_per_proton_from_anode_inventory'],
              'water_balance=',row['global_water_inventory_relative_residual'])


if __name__ == '__main__':
    main()
