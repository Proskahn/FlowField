#!/usr/bin/env python3
"""Verify pressure/velocity invariance to momentum relaxation in production.

Builds the unchanged production headers with the isolated square-duct harness.
Only test case properties vary. Explicit legacy and missing-key controls verify
archived behavior; neither is accepted as the corrected physical convention.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
from flowfield.problems.level1_small_continuous.p011.metrics import values
import p011_hydraulics as hydraulics


def prepare(output, image):
    manifest = hydraulics.prepare(output, image, 1800, 'production-aspect')
    originals = {case['name']: case for case in manifest['cases']}
    cases = []
    specifications = [('coarse', .25, 'physical_diagonal'),
                      ('coarse', .35, 'physical_diagonal'),
                      ('coarse', .5, 'physical_diagonal'),
                      ('fine', .25, 'physical_diagonal'),
                      ('fine', .5, 'physical_diagonal'),
                      ('coarse', .25, 'legacy_relaxed'),
                      ('coarse', .5, 'legacy_relaxed'),
                      ('coarse', .5, None)]
    for level, alpha, mode in specifications:
        original = originals['production-'+level]
        name = f'{level}-alpha-{alpha:g}-{mode or "missing-key"}'
        shutil.copytree(output/original['name'], output/name)
        config = dict(original['config'], velocity_relaxation=alpha)
        if mode is None:
            config.pop('momentum_interpolation_model', None)
        else:
            config['momentum_interpolation_model'] = mode
        properties = hydraulics.header('modelProperties') + ''.join(
            f'{key} {value};\n' for key, value in config.items() if value is not None)
        (output/name/'constant/modelProperties').write_text(properties)
        cases.append(dict(original, name=name, config=config, interpolation_mode=mode,
                          level=level, momentum_relaxation=alpha))
    manifest['cases'] = cases
    manifest['suite'] = 'momentum-interpolation-invariance'
    manifest['purpose'] = 'Physical pressure and flow must be independent of iteration relaxation after convergence.'
    manifest['production_sources_modified_in_harness'] = False
    manifest['driver_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (output/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    return manifest


def compare_fields(output, first, second):
    results = [json.loads((output/name/'hydraulics-result.json').read_text())
               for name in (first, second)]
    count = results[0]['cells']
    if results[1]['cells'] != count:
        raise ValueError('Compare fields only on the same mesh')
    paths = [output/name/str(result['iterations']) for name, result in zip((first, second), results)]
    pressure = [values((path/'p').read_text(), 'internalField', count) for path in paths]
    velocity = [values((path/'U').read_text(), 'internalField', count, 3) for path in paths]
    flux = []
    for name in (first, second):
        with (output/name/'hydraulics-faces.csv').open() as stream:
            flux.append(np.array([float(row['gas_flux_mol_s']) for row in csv.DictReader(stream)]))
    first_result, second_result = results
    molar_feed = first_result['inlet_flow_m3_s']*101325/(8.314462618*343.14)
    return dict(port_pressure_relative_difference=abs(first_result['end_to_end_dp_Pa']/second_result['end_to_end_dp_Pa']-1),
        bulk_gradient_relative_difference=abs(first_result['interior_gradient_Pa_m']/second_result['interior_gradient_Pa_m']-1),
        pressure_field_RMS_difference_normalized_by_analytic_dp=float(np.sqrt(np.mean((pressure[0]-pressure[1])**2)))/first_result['analytic_fully_developed_dp_Pa'],
        velocity_field_relative_L2_difference=float(np.linalg.norm(velocity[0]-velocity[1])/np.linalg.norm(velocity[0])),
        maximum_face_flux_difference_normalized_by_inlet_flux=float(np.max(np.abs(flux[0]-flux[1]))/molar_feed))


def audit(output, manifest):
    comparisons = []
    for first, second in [('coarse-alpha-0.25-physical_diagonal', 'coarse-alpha-0.35-physical_diagonal'),
                          ('coarse-alpha-0.25-physical_diagonal', 'coarse-alpha-0.5-physical_diagonal'),
                          ('fine-alpha-0.25-physical_diagonal', 'fine-alpha-0.5-physical_diagonal'),
                          ('coarse-alpha-0.5-legacy_relaxed', 'coarse-alpha-0.5-missing-key')]:
        measured = compare_fields(output, first, second)
        comparisons.append(dict(first=first, second=second, metrics=measured,
                                passed=all(value < 1e-6 for value in measured.values())))
    legacy = compare_fields(output, 'coarse-alpha-0.25-legacy_relaxed', 'coarse-alpha-0.5-legacy_relaxed')
    results = {case['name']: json.loads((output/case['name']/'hydraulics-result.json').read_text())
               for case in manifest['cases']}
    coarse = results['coarse-alpha-0.5-physical_diagonal']; fine = results['fine-alpha-0.5-physical_diagonal']
    checks = dict(all_field_invariance_comparisons_pass=all(c['passed'] for c in comparisons),
        legacy_negative_control_detects_pressure_dependence=legacy['port_pressure_relative_difference']>.01,
        fine_bulk_gradient_error_below_2_percent=abs(fine['interior_gradient_relative_error'])<.02,
        fine_velocity_profile_error_below_2_percent=fine['interior_velocity_profile_relative_L2_error']<.02,
        bulk_gradient_improves_with_refinement=abs(fine['interior_gradient_relative_error'])<abs(coarse['interior_gradient_relative_error']),
        velocity_profile_improves_with_refinement=fine['interior_velocity_profile_relative_L2_error']<coarse['interior_velocity_profile_relative_L2_error'],
        all_cases_converged=all(r['converged'] for r in results.values()),
        all_cell_balances_below_1e_8=all(r['gas_cell_balance']<1e-8 for r in results.values()))
    report = dict(passed=all(checks.values()), checks=checks, comparison_tolerance=1e-6,
        comparisons=comparisons, legacy_negative_control=legacy, results=results,
        paper_validated=False,
        limitations=['This verifies iteration-parameter independence and duct bulk accuracy, not the paper pressure.',
            'Total port pressure still includes entrance/outlet and uniform-inlet corner effects; it is not the fully developed analytic drop.',
            'Higher relaxation factors may diverge; only the recorded .25/.35/.5 cases are qualified here.'])
    (output/'momentum-invariance.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2), flush=True)
    if not report['passed']:
        raise RuntimeError('Production momentum interpolation verification failed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--image', default='opencfd/openfoam-default:2312')
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--prepared', action='store_true')
    args = parser.parse_args(); output = args.output.resolve()
    manifest = json.loads((output/'manifest.json').read_text()) if args.prepared else prepare(output, args.image)
    if args.execute:
        hydraulics.execute(output, manifest)
        audit(output, manifest)
    else:
        print(f'Prepared {output}')
