#!/usr/bin/env python3
"""Read-only field/loss audit of the completed v8 CFC and IGA fine cases.

Run from the repository root with .venv/bin/python. This does not execute CFD
or change any model parameter. The output is a diagnostic, not validation of
the published target or of an alternative conductivity/sorption closure.
"""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from flowfield.problems.level1_small_continuous.p011 import metrics as m

F = 96485.33212
R = 8.314462618


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def equilibrium(activity):
    return np.where(activity <= 1,
                    .043 + 17.81*activity - 39.85*activity**2 + 36*activity**3,
                    14.003 + 1.4*(activity-1))


def stats(field, selected, volume):
    x, w = field[selected], volume[selected]
    return dict(mean=float(np.average(x, weights=w)), minimum=float(x.min()),
                maximum=float(x.max()))


def audit(case):
    manifest = json.loads((case/'case.json').read_text())
    cfg = SimpleNamespace(**manifest['config'])
    if manifest['model_revision'] != 'tapered-pemfc-two-phase-v8':
        raise ValueError('This archive audits v8 cases only')
    if cfg.membrane_conductivity_model != 'local_hydration':
        raise ValueError('Expected the historical local-hydration default')
    for name, digest in manifest['input_sha256'].items():
        if sha(case/name) != digest:
            raise ValueError(f'Changed case input: {name}')
    geometry_source = Path(m.__file__).with_name('geometry.py')
    if sha(geometry_source) != manifest['geometry_source_sha256']:
        raise ValueError('Mesher source differs from the original case')
    status = json.loads((case/'postProcessing/p011/status.json').read_text())
    if status['converged'] is not True:
        raise ValueError('Not a completed case')
    latest = case/str(status['iteration'])
    a = m.mesh_arrays(case, manifest['design_geometry'], cfg)
    mat, vol, owner, neighbour = a['material'], a['volumes'], a['o'], a['n']
    interior = neighbour >= 0
    nc, nf = len(mat), len(owner)
    names = ('material', 'T', 'lambda', 's', 'yr', 'yw', 'phiS', 'phiE',
             'iVol', 'srcMembrane')
    fields = {name: m.values((latest/name).read_text(), 'internalField', nc)
              for name in names}
    if not np.array_equal(mat, fields['material']):
        raise ValueError('Saved material does not match the mesh')
    cathode, anode = mat == 3, mat == 5
    current_c = -float(vol[cathode]@fields['iVol'][cathode])
    current_a = float(vol[anode]@fields['iVol'][anode])
    if min(current_c, current_a) <= 0 or abs(current_c/current_a-1) > 1e-8:
        raise ValueError('Anode/cathode current imbalance')
    temperature, hydration, saturation = fields['T'], fields['lambda'], fields['s']
    celsius = temperature-273.15
    psat = 101325*10**(-2.1794+.02953*celsius-9.1837e-5*celsius**2+1.4454e-7*celsius**3)
    total_molar = cfg.outlet_pressure/(R*temperature)
    gas_activity = cfg.outlet_pressure*fields['yw']/psat
    combined_activity = gas_activity+2*saturation
    lambda_eq = equilibrium(combined_activity)
    water_source = float(vol[anode]@fields['srcMembrane'][anode])
    # Positive means transfer from the anode CL into the membrane.
    water_flux = m.values((latest/'phiWater').read_text(), 'internalField', a['ni'])
    oi, ni = owner[interior], neighbour[interior]
    from_anode = (mat[oi] == 5) & (mat[ni] == 4)
    into_anode = (mat[oi] == 4) & (mat[ni] == 5)
    interface_flux = float(water_flux[from_anode].sum()-water_flux[into_anode].sum())
    result = dict(
        case_directory=str(case.resolve()), model_revision=manifest['model_revision'],
        configuration=manifest['config'], current_A=current_c,
        current_density_A_cm2=current_c/manifest['design_geometry']['active_area_m2']/1e4,
        anode_CL_integrated_membrane_source_mol_s=water_source,
        anode_CL_to_PEM_interface_water_flux_mol_s=interface_flux,
        net_water_coefficient_from_source=water_source*F/current_a,
        net_water_coefficient_from_interface=interface_flux*F/current_a,
        membrane_hydration=stats(hydration, mat == 4, vol),
        maximum_temperature_K=float(temperature.max()), catalyst_layers={})
    for label, selected in (('cathode', cathode), ('anode', anode)):
        delta = hydration-lambda_eq
        result['catalyst_layers'][label] = dict(
            transported_lambda=stats(hydration, selected, vol),
            equilibrium_lambda_from_gas_plus_2s=stats(lambda_eq, selected, vol),
            equilibrium_lambda_from_gas_only=stats(equilibrium(gas_activity), selected, vol),
            gas_relative_humidity_fraction=stats(gas_activity, selected, vol),
            gas_activity_plus_2s=stats(combined_activity, selected, vol),
            transported_minus_equilibrium_lambda=stats(delta, selected, vol),
            max_absolute_lambda_disequilibrium=float(np.abs(delta[selected]).max()),
            rms_lambda_disequilibrium=float(np.sqrt(np.average(delta[selected]**2, weights=vol[selected]))))
    result['regional_concentrations'] = {}
    for name, selected in (('cathode_channel', mat == 1), ('cathode_GDL', mat == 2),
                           ('cathode_CL', cathode)):
        result['regional_concentrations'][name] = dict(
            oxygen_mol_m3=stats(total_molar*fields['yr'], selected, vol),
            water_vapor_mol_m3=stats(total_molar*fields['yw'], selected, vol),
            liquid_saturation=stats(saturation, selected, vol))
    result['charge_losses_V'] = {}
    for label in ('electronic', 'ionic'):
        electronic = label == 'electronic'
        active = ~np.isin(mat, (1, 4, 7)) if electronic else np.isin(mat, (3, 4, 5))
        value = fields['phiS' if electronic else 'phiE']
        sigma = (np.where(np.isin(mat, (0, 8)), cfg.electronic_conductivity_bp,
                          np.where(np.isin(mat, (3, 5)), cfg.electronic_conductivity_cl,
                                   cfg.electronic_conductivity_gdl)) if electronic else
                 (.5139*hydration-.326)*np.exp(1268*(1/303-1/temperature))
                 *np.where(mat == 4, 1, cfg.ionomer_fraction**1.5))
        fixed, boundary = np.zeros(nf, dtype=bool), np.zeros(nf)
        if electronic:
            for patch, potential in (('cathodeTerminal', cfg.cell_voltage), ('anodeTerminal', 0)):
                indices = a['patches'][patch]
                fixed[indices] = True
                boundary[indices] = potential
        flux = m.diffusive_flux(a, sigma, value, active, fixed, boundary)
        power = flux[interior]*(value[oi]-value[ni])
        cells = (np.bincount(oi, weights=power/2, minlength=nc)
                 + np.bincount(ni, weights=power/2, minlength=nc))
        indices = np.flatnonzero(fixed)
        cells += np.bincount(owner[indices], weights=flux[indices]*(value[owner[indices]]-boundary[indices]), minlength=nc)
        result['charge_losses_V'][label] = dict(total=float(cells.sum()/current_c),
            by_material={str(k): float(cells[mat == k].sum()/current_c)
                         for k in sorted(set(mat[active].tolist()))})
    files = [case/'case.json', case/'result.json', case/'bin/flowfieldP011Foam',
             case/'postProcessing/p011/status.json', case/'postProcessing/p011/history.csv']
    files += [latest/name for name in (*names, 'phiWater')]
    result['case_evidence_sha256'] = {str(path.relative_to(case)): sha(path) for path in files}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('runs/p011-corrected-v8-20261204'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError('Use a new output file; evidence is immutable')
    rows = {}
    for design in ('CFC', 'IGA'):
        cases = list(args.root.glob(f'default-{design}-fine/P011-*/case.json'))
        if len(cases) != 1:
            raise ValueError('Expected exactly one completed fine case per design')
        rows[design] = audit(cases[0].parent)
    result = dict(scope='Read-only local hydration and charge-loss diagnostics from qualified v8 fine fields.',
                  calibration_performed=False, paper_validated=False,
                  source_model='Local gas activity plus 2s; Springer polynomial as implemented in v8.',
                  loss_allocation='Conservative face electrical power split equally between neighboring cells; interface allocation is conventional.',
                  observations=rows,
                  python_dependency_sha256={str(Path(m.__file__).resolve()): sha(Path(m.__file__)),
                                            str(Path(m.__file__).with_name('geometry.py').resolve()): sha(Path(m.__file__).with_name('geometry.py'))})
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(json.dumps({design: dict(net_water_coefficient=row['net_water_coefficient_from_source'],
                                  anode_lambda=row['catalyst_layers']['anode']['transported_lambda']['mean'],
                                  anode_lambda_eq=row['catalyst_layers']['anode']['equilibrium_lambda_from_gas_plus_2s']['mean'])
                      for design, row in rows.items()}, indent=2))


if __name__ == '__main__':
    main()
