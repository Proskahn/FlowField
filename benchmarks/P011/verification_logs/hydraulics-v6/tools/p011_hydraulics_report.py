#!/usr/bin/env python3
"""Independently audit saved fields and summarize the isolated duct studies."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import shutil

import numpy as np
from flowfield.problems.level4_high_dimensional_topology.p007.metrics import values, block


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit_case(directory, specification, manifest):
    result = json.loads((directory/'hydraulics-result.json').read_text())
    nx, n = specification['nx'], specification['transverse_cells']
    config = specification['config']
    length, side, mu = config['hydraulic_length'], config['hydraulic_side'], config['air_viscosity']
    shape = 12/(1-192/math.pi**5*sum(math.tanh(k*math.pi/2)/k**5 for k in range(1, 10000, 2)))
    temp = config['temperature_K']
    t = temp-273.15
    vapor_pressure = 101325*10**(-2.1794+.02953*t-9.1837e-5*t*t+1.4454e-7*t*t*t)
    oxygen_fraction = .21*(1-config['humidity_percent']*.01*vapor_pressure/config['outlet_pressure'])
    concentration = config['outlet_pressure']/(8.314462618*temp)
    flow = config['reference_current_density']*config['reactionArea']*config['cathode_stoichiometry']/(4*96485.33212*oxygen_fraction*concentration)
    exact_gradient = shape*mu*flow/side**4
    final = directory/str(result['iterations'])
    p = values((final/'p').read_text(), 'internalField', nx*n*n).reshape(n, n, nx)
    velocity = values((final/'U').read_text(), 'internalField', nx*n*n, 3).reshape(n, n, nx, 3)
    x = (np.arange(nx)+.5)*length/nx
    interior = (x > .3*length) & (x < .7*length)
    gradient = -float(np.polyfit(x[interior], p.mean(axis=(0, 1))[interior], 1)[0])
    y = (np.arange(n)+.5)*side/n
    z = y.copy()
    exact_velocity = np.zeros((n, n))
    for k in range(1, 200, 2):
        exact_velocity += ((1-np.cosh(k*math.pi*(y/side-.5))/math.cosh(k*math.pi/2))[None, :]
                           * np.sin(k*math.pi*z/side)[:, None]/k**3)
    exact_velocity *= 4*side*side*exact_gradient/(math.pi**3*mu)
    profile_error = float(np.sqrt(np.sum((velocity[:, :, interior, 0]-exact_velocity[:, :, None])**2)
                                /(np.sum(exact_velocity**2)*interior.sum())))
    with (directory/'hydraulics-history.csv').open() as stream:
        history = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(stream)]
    checks = {
        'converged': result['converged'],
        'finite_saved_fields': bool(np.isfinite(p).all() and np.isfinite(velocity).all()),
        'last_five_iterations_qualified': len(history) >= 5 and all(
            row['velocity_change'] < 1e-8 and row['momentum_residual'] < 1e-8 and row['gas_residual'] < 1e-9
            for row in history[-5:]),
        'gas_cell_balance_below_1e-8': result['gas_cell_balance'] < 1e-8,
        'inlet_outlet_flow_agree_to_1e-8': abs(result['outlet_flow_m3_s']/result['inlet_flow_m3_s']-1) < 1e-8,
        'prescribed_inlet_flow_matches_to_1e-10': abs(result['inlet_flow_m3_s']/flow-1) < 1e-10,
        'independent_pressure_gradient_matches_to_1e-9': abs(gradient/result['interior_gradient_Pa_m']-1) < 1e-9,
        'independent_analytic_gradient_matches_to_1e-12': abs(exact_gradient/result['analytic_gradient_Pa_m']-1) < 1e-12,
        'independent_velocity_profile_error_matches_to_1e-9': abs(profile_error-result['interior_velocity_profile_relative_L2_error']) < 1e-9,
    }
    face_path = directory/'hydraulics-faces.csv'
    boundary_statistics = None
    utext = (final/'U').read_text()
    ptext = (final/'p').read_text()
    boundary_serialization_correct = (bool(re.search(r'\btype\s+fixedValue\s*;', block(utext, 'walls')))
        and bool(re.search(r'\btype\s+fixedValue\s*;', block(utext, 'cathodeInlet')))
        and bool(re.search(r'\btype\s+zeroGradient\s*;', block(utext, 'cathodeOutlet')))
        and bool(re.search(r'\btype\s+calculated\s*;', block(ptext, 'cathodeInlet'))))
    if manifest.get('saved_boundary_field_policy'):
        checks['saved_boundary_patch_types_match_production'] = boundary_serialization_correct
    if boundary_serialization_correct:
        walls = values(block(utext, 'walls'), 'value', 4*nx*n, 3)
        checks['saved_wall_velocity_is_zero'] = bool(np.max(np.abs(walls)) < 1e-14)
    if face_path.exists():
        with face_path.open() as stream:
            faces = list(csv.DictReader(stream))
        boundary = {kind: [row for row in faces if int(row['kind']) == kind] for kind in (1, 2)}
        pressure = {kind: sum(float(row['area_m2'])*float(row['boundary_pressure_Pa']) for row in rows)
                    /sum(float(row['area_m2']) for row in rows) for kind, rows in boundary.items()}
        boundary_statistics = {
            'inlet_pressure_min_Pa': min(float(row['boundary_pressure_Pa']) for row in boundary[1]),
            'inlet_pressure_area_mean_Pa': pressure[1],
            'inlet_pressure_max_Pa': max(float(row['boundary_pressure_Pa']) for row in boundary[1]),
            'outlet_pressure_area_mean_Pa': pressure[2]}
        checks['independent_port_pressure_matches_to_1e-10'] = abs((pressure[1]-pressure[2])/result['end_to_end_dp_Pa']-1) < 1e-10
        divergence = np.zeros(nx*n*n)
        for row in faces:
            owner, neighbour, flux = int(row['owner']), int(row['neighbour']), float(row['gas_flux_mol_s'])
            divergence[owner] += flux
            if neighbour >= 0:
                divergence[neighbour] -= flux
        checks['independent_face_flux_cell_balance_below_1e-8'] = float(np.abs(divergence).sum()/(flow*concentration)) < 1e-8
        if boundary_serialization_correct:
            for kind, patch in ((1, 'cathodeInlet'), (2, 'cathodeOutlet')):
                saved = values(block(ptext, patch), 'value', n*n)
                exported = np.array([float(row['boundary_pressure_Pa']) for row in boundary[kind]])
                checks[f'saved_{patch}_pressure_matches_face_csv'] = bool(np.max(np.abs(saved-exported)) < 1e-12)
            inlet = values(block(utext, 'cathodeInlet'), 'value', n*n, 3)
            speed = np.array([-float(row['gas_flux_mol_s'])/(concentration*float(row['area_m2'])) for row in boundary[1]])
            checks['saved_inlet_velocity_matches_prescribed_face_flux'] = bool(
                np.max(np.abs(inlet[:, 0]-speed)) < 1e-12 and np.max(np.abs(inlet[:, 1:])) < 1e-14)
    return dict(name=specification['name'], directory=str(directory), nx=nx, transverse_cells=n,
        inlet_profile=manifest.get('inlet_profile', 'unchanged production uniform profile'),
        result=result, independent_audit=checks, all_checks_passed=all(checks.values()),
        saved_boundary_flux_audit_available=face_path.exists(),
        boundary_pressure_statistics=boundary_statistics,
        saved_boundary_field_serialization_qualified=boundary_serialization_correct,
        saved_boundary_field_limitation=(None if boundary_serialization_correct else
            'Historical harness initialized U and p with zeroGradient patches. The explicit production flow operator still imposed no-slip and prescribed inlet flow, but saved U reconstructs nonzero wall values and saved p omits computed port values. Use internal fields, result metrics, and exported face CSV where present; do not use those historical raw patch types as physical boundary data.'),
        production_header_sha256=manifest['production_header_sha256'],
        executed_header_sha256={name: sha(directory.parent/'source'/name) for name in manifest['production_header_sha256']},
        harness_sha256=sha(directory.parent/'source/p011_hydraulics.C'),
        result_sha256=sha(directory/'hydraulics-result.json'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--archive', type=Path, help='Create a lightweight evidence archive; refuses overwrite')
    parser.add_argument('--summary', type=Path, help='Write the archive-linked benchmark verification summary')
    parser.add_argument('--update-archive', action='store_true', help='Update only an archive whose inventory still matches every existing file')
    args = parser.parse_args()
    root = args.root.resolve()
    manifests = [root/'manifest.json', *sorted(root.glob('*/manifest.json'))]
    cases, source_checks = [], []
    for path in manifests:
        manifest = json.loads(path.read_text())
        for name, original_hash in manifest['production_header_sha256'].items():
            actual_hash = sha(path.parent/'source'/name)
            expected_hash = manifest.get('executed_header_sha256', {}).get(name, original_hash)
            source_checks.append(actual_hash == expected_hash)
        cases.extend(audit_case(path.parent/case['name'], case, manifest) for case in manifest['cases'])
    by_name = {case['name']: case for case in cases}
    metric = lambda name, key: by_name[name]['result'][key]
    errors = [abs(metric(f'n{n:02}-inertial', 'interior_gradient_relative_error')) for n in (4, 8, 12)]
    orders = [math.log(errors[i]/errors[i+1])/math.log(ratio) for i, ratio in enumerate((2, 1.5))]
    criteria = {
        'archived_source_hashes_match': all(source_checks),
        'all_case_audits_pass': all(case['all_checks_passed'] for case in cases),
        'uniform_cubic_interior_gradient_error_decreases': errors[0] > errors[1] > errors[2],
        'uniform_cubic_interior_observed_orders_above_1p5': min(orders) > 1.5,
        'refined_interior_gradient_error_below_1_percent': abs(metric('production-refined', 'interior_gradient_relative_error')) < .01,
        'refined_interior_velocity_profile_L2_error_below_1_percent': metric('production-refined', 'interior_velocity_profile_relative_L2_error') < .01,
        'developed_fine_total_pressure_error_below_2_percent': abs(metric('developed-fine', 'end_to_end_dp_Pa')/metric('developed-fine', 'analytic_fully_developed_dp_Pa')-1) < .02,
        'developed_fixed_transverse_axial_pressure_change_below_0p5_percent': abs(metric('developed-coarse', 'end_to_end_dp_Pa')/metric('developed-axial', 'end_to_end_dp_Pa')-1) < .005,
    }
    serialization_review = None
    if 'production-fine-boundary-consistent' in by_name:
        old = by_name['production-fine-boundary']
        new = by_name['production-fine-boundary-consistent']
        differences = {}
        for field, components in (('p', 1), ('U', 3)):
            arrays = [values((Path(case['directory'])/str(case['result']['iterations'])/field).read_text(),
                             'internalField', case['result']['cells'], components) for case in (old, new)]
            differences[field+'_internal_max_abs_difference'] = float(np.max(np.abs(arrays[0]-arrays[1])))
        identical_metrics = old['result'] == new['result']
        serialization_review = dict(
            original_case=old['name'], corrected_case=new['name'],
            original_harness_sha256=old['harness_sha256'], corrected_harness_sha256=new['harness_sha256'],
            reported_metrics_exactly_identical=identical_metrics, **differences,
            corrected_boundary_fields_pass_audit=new['saved_boundary_field_serialization_qualified'] and new['all_checks_passed'])
        criteria['boundary_serialization_fix_preserves_internal_fields_and_metrics'] = (
            identical_metrics and max(differences.values()) == 0 and serialization_review['corrected_boundary_fields_pass_audit'])
    axial = [dict(name=name, nx=by_name[name]['nx'],
                  pressure_Pa=metric(name, 'end_to_end_dp_Pa'),
                  interior_gradient_Pa_m=metric(name, 'interior_gradient_Pa_m'))
             for name in ('production-coarse', 'n08-axial40', 'n08-axial80', 'n08-inertial')]
    report = dict(
        purpose='Isolated nonreacting square-duct verification of the P011 flow discretization; not full porous/reacting PEMFC or paper validation.',
        analytic_source='https://doi.org/10.1103/PhysRevE.71.057301',
        inlet_corner_source='https://www.comsol.com/blogs/how-to-place-inlet-and-outlet-boundary-conditions-in-cfd-simulations/',
        numerical_criteria=criteria, passed=all(criteria.values()),
        pressure_observable_mesh_independence_qualified=False,
        pressure_observable_note='Uniform inlet at a no-slip perimeter has incompatible corner data. Total port pressure includes entrance/outlet response and its discretization; it is not the fully developed resistance error. These runs do not establish an extrapolated continuum value for this corner-sensitive observable.',
        uniform_cubic_observed_interior_orders=orders,
        uniform_fixed_transverse_axial_study=axial,
        uniform_axial20_vs160_port_pressure_shift_relative_to160=axial[0]['pressure_Pa']/axial[-1]['pressure_Pa']-1,
        production_fine_uniform_vs_developed_port_pressure_difference_Pa=metric('production-fine', 'end_to_end_dp_Pa')-metric('developed-fine', 'end_to_end_dp_Pa'),
        developed_control_note='Only archived test copies replace inlet weights consistently in four inlet terms. Interior operators and production files are unchanged. This control does not authorize or prescribe changing the paper reconstruction boundary conditions.',
        historical_raw_boundary_field_limitations=[case['name'] for case in cases if not case['saved_boundary_field_serialization_qualified']],
        boundary_serialization_review=serialization_review,
        cases=cases)
    (root/'verification.json').write_text(json.dumps(report, indent=2)+'\n')
    if bool(args.archive) != bool(args.summary):
        raise ValueError('--archive and --summary must be supplied together')
    if args.archive:
        destination = args.archive.resolve()
        if args.update_archive:
            inventory = json.loads((destination/'inventory.json').read_text())
            for name, metadata in inventory.items():
                if sha(destination/name) != metadata['sha256']:
                    raise ValueError(f'Archive changed independently: {destination/name}')
            existing = {str(path.relative_to(destination)) for path in destination.rglob('*')
                        if path.is_file() and path.name != 'inventory.json'}
            if existing != set(inventory):
                raise ValueError('Archive file inventory changed independently')
        destination.mkdir(parents=True, exist_ok=args.update_archive)
        suites = {}
        for path in manifests:
            manifest = json.loads(path.read_text())
            suite = manifest.get('suite', 'cubic')
            suites[path.parent] = suite
            target = destination/suite
            (target/'source/Make').mkdir(parents=True, exist_ok=args.update_archive)
            for name in ('Common.H', 'NonOrth.H', 'Gas.H', 'p011_hydraulics.C', 'Make/options', 'Make/files'):
                shutil.copy2(path.parent/'source'/name, target/'source'/name)
            shutil.copy2(path, target/'manifest.json')
            for name in ('log.build', 'test-only-inlet-control.patch', 'summary.json'):
                if (path.parent/name).exists():
                    shutil.copy2(path.parent/name, target/name)
        for case in report['cases']:
            original = Path(case['directory'])
            target = destination/suites[original.parent]/case['name']
            target.mkdir(exist_ok=args.update_archive)
            for name in ('hydraulics-result.json', 'hydraulics-history.csv', 'hydraulics-planes.csv', 'log.blockMesh'):
                shutil.copy2(original/name, target/name)
            shutil.copy2(original.parent/f'log.{case["name"]}', target/'log.solve')
            latest = original/str(case['result']['iterations'])
            written_boundaries = {
                field: {patch: block((latest/field).read_text(), patch)
                        for patch in (('walls', 'cathodeInlet', 'cathodeOutlet') if field == 'U'
                                      else ('cathodeInlet', 'cathodeOutlet'))}
                for field in ('U', 'p')}
            (target/'written-field-boundary-blocks.json').write_text(json.dumps(written_boundaries, indent=2)+'\n')
            if (original/'hydraulics-faces.csv').exists():
                with (original/'hydraulics-faces.csv').open() as stream:
                    reader = csv.DictReader(stream)
                    rows = [row for row in reader if int(row['kind']) in (1, 2)]
                    columns = reader.fieldnames
                with (target/'boundary-pressure-flux.csv').open('w') as stream:
                    writer = csv.DictWriter(stream, fieldnames=columns)
                    writer.writeheader();writer.writerows(rows)
            case['raw_case_directory'] = case.pop('directory')
            case['evidence_directory'] = str(target.relative_to(args.summary.resolve().parent))
            (target/'independent-audit.json').write_text(json.dumps(case, indent=2)+'\n')
        (destination/'tools').mkdir(exist_ok=args.update_archive)
        for name in ('p011_hydraulics.py', 'p011_hydraulics.C', 'p011_hydraulics_report.py'):
            shutil.copy2(Path(__file__).parent/name, destination/'tools'/name)
        report['production_uniform_case_names'] = [case['name'] for case in report['cases']
            if 'test-only' not in case['inlet_profile'] and case['result']['inertia_scale'] == 1]
        report['stokes_control_case_names'] = [case['name'] for case in report['cases']
            if case['result']['inertia_scale'] == 0]
        report['test_only_developed_inlet_case_names'] = [case['name'] for case in report['cases']
            if 'test-only' in case['inlet_profile']]
        report['overall_paper_readiness'] = False
        report['overall_benchmark_readiness'] = False
        report['readiness_reason'] = ('Bulk channel operators pass the stated isolated checks. Uniform-inlet port pressure is not mesh-independent, '
            'and these controls do not establish the missing paper parameters or validate the complete reacting porous model. '
            'No production mesh policy, force coefficient, kinetic parameter, objective, or boundary condition was changed by this study.')
        report['archive_directory'] = str(destination.relative_to(args.summary.resolve().parent))
        report['archived_volume_fields'] = False
        inventory = {str(path.relative_to(destination)): dict(bytes=path.stat().st_size, sha256=sha(path))
                     for path in sorted(destination.rglob('*')) if path.is_file() and path.name != 'inventory.json'}
        (destination/'inventory.json').write_text(json.dumps(inventory, indent=2)+'\n')
        args.summary.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({key: value for key, value in report.items() if key != 'cases'}, indent=2))
    if not report['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
