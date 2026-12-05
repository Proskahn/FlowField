#!/usr/bin/env python3
"""Assemble a new v11 final summary only after every declared audit exists.

This is an evidence aggregator, not a CFD launcher or a substitute for the
independent coupled/pressure/atom auditors. Failed paper or ranking screens
are valid findings and remain false; missing or failed numerical audits refuse
publication. Existing reports, including the historical v10 summary, are never
written. See README-summary.txt for the explicit scope.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[4]
REVISION = 'tapered-pemfc-two-phase-v11'
V10_SHA = '946613c48098de689652a08caeee316f662771a9b0e828c030bf724c58d5943f'
MODES = dict(gas_velocity_frame='mass_average', momentum_mass_transfer_model='comoving',
             sensible_heat_model='species_total_flux')
PRIMARY = {f'warm-{d}-{m}' for d in ('CFC', 'GA', 'IGA') for m in ('coarse', 'medium', 'fine')}
EXPECTED = PRIMARY | {'CFC-coarse-debug', 'IGA-coarse', 'CFC-medium', 'GA-coarse-cold',
    'legacy-frame-CFC-coarse', 'frame-only-CFC-coarse', 'phase-300-slow-CFC-coarse',
    'phase-1000-slow-CFC-coarse', 'phase-1000-slow-IGA-coarse', 'sorption-100-CFC-coarse'}
CONTROL_LABELS = {'CFC-coarse-cold-warm', 'IGA-coarse-cold-warm', 'CFC-medium-cold-warm',
                  'GA-coarse-cold-warm', 'legacy-CFC-coarse-v10-v11'}
QUANTITIES = ('current_density_A_cm2', 'pressure_drop_Pa', 'objective')
P011 = Path('src/flowfield/problems/level1_small_continuous/p011')
LOGS = Path('benchmarks/P011/verification_logs')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def unique(rows, key, label):
    result = {row[key]: row for row in rows}
    require(len(result) == len(rows), label + ': duplicate ' + key)
    return result


def compare(actual, expected, label):
    """Strict schema/strings and a roundoff allowance for audited numbers."""
    if isinstance(expected, dict):
        require(isinstance(actual, dict) and actual.keys() == expected.keys(), label + ': keys differ')
        for k, v in expected.items(): compare(actual[k], v, label + '.' + k)
    elif isinstance(expected, list):
        require(isinstance(actual, list) and len(actual) == len(expected), label + ': lengths differ')
        for i, v in enumerate(expected): compare(actual[i], v, f'{label}[{i}]')
    elif isinstance(expected, (float, int)) and not isinstance(expected, bool):
        require(isinstance(actual, (float, int)) and not isinstance(actual, bool)
                and math.isfinite(actual) and math.isfinite(expected)
                and math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-13), label + ': values differ')
    else:
        require(type(actual) is type(expected) and actual == expected, label + ': values differ')


def artifact(path, repo):
    path = Path(path).resolve()
    return dict(path=str(path.relative_to(repo)) if path.is_relative_to(repo) else str(path), sha256=sha(path))


def archive(path, repo):
    """Verify every immutable inventory entry and require the report is pinned."""
    path = Path(path).resolve(); folder = path.parent
    inventory = read(folder/'inventory.json')
    if isinstance(inventory.get('files'), list):
        records = unique(inventory['files'], 'path', 'archive inventory')
        inventory = {name: record['sha256'] for name, record in records.items()}
    require(path.name in inventory, str(path) + ': report not pinned by archive inventory')
    for name, digest in inventory.items():
        entry = (folder/name).resolve()
        require(entry.is_relative_to(folder), 'Unsafe archive inventory path: ' + name)
        require(sha(entry) == digest, 'Archived evidence changed: ' + str(entry))
    return dict(**artifact(path, repo), inventory=artifact(folder/'inventory.json', repo),
                verified_file_count=len(inventory))


def validate_reports(study, coupled, controls, pressure, configs):
    """Pure completeness/consistency checks; paper disagreement is not a refusal."""
    declared = unique(study['cases'], 'label', 'study')
    require(set(declared) == EXPECTED, 'Study must declare exactly the 19 agreed coupled cases')
    require(study['primary_variant'] == 'mass-frame', 'Unexpected primary variant')
    for key in ('authors_COMSOL_file_used', 'calibration_performed'):
        require(study.get(key) is False, 'Unsupported source/calibration claim: ' + key)
    compare(coupled['study'], study, 'coupled.study')
    require(coupled.get('numerical_audits_passed') is True, 'Coupled numerical audits incomplete or failed')
    for report in (coupled, controls, pressure):
        require(report.get('paper_validated') is False and report.get('calibration_performed') is False,
                'Unsupported paper-validation or calibration claim')
    rows = unique(coupled['observations'], 'label', 'coupled')
    require(set(rows) == EXPECTED, 'Coupled report does not contain every declared case')
    primary = {k for k, v in rows.items() if v['variant'] == 'mass-frame'}
    require(primary == PRIMARY, 'Primary report must contain all nine warm design/mesh cases')
    require(rows['warm-CFC-fine']['published_comparison']['current_density_A_cm2']['published'] == 1.2021,
            'Figure7 benchmark cannot be replaced by Figure4')
    default, warm = configs['fresh-default'], configs['mass-frame']
    differences = {k: dict(default=default.get(k), warm=warm.get(k)) for k in default.keys() | warm.keys()
                   if default.get(k) != warm.get(k)}
    require(differences == {'voltage_ramp_iterations': {'default': 80, 'warm': 1}},
            'Default and warm physical settings must match; only declared ramp80→1 may differ')
    require(all(default.get(k) == v for k, v in MODES.items()), 'Corrected default modes changed')
    for label, row in rows.items():
        item = declared[label]
        for k in ('variant', 'design', 'mesh'): compare(row[k], item[k], label + '.' + k)
        compare(row['config'], dict(configs[item['variant']], mesh=item['mesh']), label + '.config')
        require(row.get('model_revision') == REVISION and row.get('numerical_audit_passed') is True,
                label + ': wrong revision or unqualified result')
        require(bool(row.get('initialization')) if label in PRIMARY else True, label + ': warm provenance missing')
        for key in QUANTITIES: require(math.isfinite(row[key]) and row[key] > 0, label + ': invalid ' + key)
        for key in ('current_density_A_cm2', 'pressure_drop_Pa'):
            p = row['published_comparison'][key]
            error = row[key]/p['published']-1
            compare(p['relative_error'], error, label + '.published_error')
            require(p['within_five_percent'] is (abs(error) <= .05), label + ': paper screen was promoted')
    require(controls.get('complete') is True and not controls['missing_or_unqualified']
            and controls.get('all_requested_audits_passed') is True
            and controls.get('all_control_screens_passed') is True
            and controls.get('all_completed_atom_audits_passed') is True, 'Controls or atom audits are incomplete/failed')
    require(set(controls['requested_reference_labels']) >= PRIMARY, 'Controls omit primary references')
    pairs = unique(controls['comparisons'], 'label', 'controls')
    require(set(pairs) == CONTROL_LABELS and controls['relative_screen'] == 1e-4, 'Wrong control declaration/screen')
    for label, pair in pairs.items():
        require(pair['status'] == 'compared' and pair['screen_passed'] is True
                and pair['comparison_metadata_qualified'] is True, label + ': control not qualified')
        require(pair['relative_screen'] == 1e-4 and all(abs(x) <= 1e-4 for x in pair['relative_changes'].values()),
                label + ': control scalar screen failed')
    for label, atom in controls['atom_audits'].items():
        require(atom['all_local_flux_defects_within_configured_balance_tolerance'] is True,
                label + ': atom audit failed')
        require(set(atom['atoms']) == {'H', 'O', 'N'} and 'ionicCurrent/F' in atom['equations']['H'],
                label + ': missing proton-inclusive atom audit')
        for r in atom['atoms'].values():
            require(r['local_L1_flux_defect_relative'] < atom['configured_balance_tolerance'], label + ': atom local defect')
        if label in rows:
            compare(atom['saved_field_sha256'], rows[label]['final_field_sha256'], label + '.atom_fields')
    require(set(controls['atom_audits']) >= PRIMARY, 'Atom audits omit a primary mesh case')
    for label in PRIMARY:
        control = controls['case_records'][label]
        require(control['status'] == 'audited' and control['numerical_audit_passed'] is True, label + ': control case incomplete')
        compare(control['quantities'], {k: rows[label][k] for k in QUANTITIES}, label + '.control_quantities')
        compare(control['input_sha256'], rows[label]['input_sha256'], label + '.control_inputs')
        compare(control['solver_binary_sha256'], rows[label]['solver_binary_sha256'], label + '.control_binary')
    require(pressure.get('numerical_audits_passed') is True, 'Pressure qualification incomplete')
    prows = unique(pressure['cases'], 'label', 'pressure')
    require(set(prows) >= PRIMARY and set(prows) <= EXPECTED, 'Pressure report must cover nine primary cases, and only declared cases')
    for label, p in prows.items():
        row = rows[label]
        require(p['numerical_qualification_passed'] is True, label + ': pressure audit incomplete')
        compare(p['current_density_A_cm2'], row['current_density_A_cm2'], label + '.pressure_current')
        compare(p['cathode_pressure_definitions']['static_area_drop_Pa'], row['pressure_drop_Pa'], label + '.cathode_port_drop')
        compare(p['actual_input_sha256'], row['input_sha256'], label + '.pressure_inputs')
        for name, digest in row['final_field_sha256'].items():
            require(p['observed_saved_sha256'].get(name) == digest, label + ': pressure field evidence differs')
    require(coupled['default_mesh_validation']['complete_CFC_GA_IGA_three_mesh_matrix'] is True,
            'Full mesh completeness was not independently reported')
    ranking = [r for r in coupled['pairwise_mesh_rankings'] if r['variant'] == 'mass-frame']
    require({(r['left'], r['right']) for r in ranking} == {('CFC', 'GA'), ('CFC', 'IGA'), ('GA', 'IGA')},
            'Missing primary pairwise ranking screens')
    for r in ranking:
        require(r['complete_three_mesh_pair'] is True, 'Pairwise mesh screen incomplete')
    excluded = {Path(x['directory']).name: x for x in study['excluded_trials']}
    require(len(study['excluded_trials']) == 4 and set(excluded) == {'phase-1000-CFC-coarse', 'CFC-fine', 'IGA-fine', 'sorption-100-CFC-coarse'}, 'Excluded trial accounting changed')
    require('failed' in excluded['phase-1000-CFC-coarse']['reason'].lower(), 'Failed startup must be labeled')
    for label in ('CFC-fine', 'IGA-fine', 'sorption-100-CFC-coarse'):
        require('intentionally stopped' in excluded[label]['reason'].lower(), 'Stopped trial must be labeled')
    require(Path(declared['sorption-100-CFC-coarse']['directory']).name == 'sorption-100-long-CFC-coarse',
            'Qualified sorption case must be the declared long-iteration replacement')
    require(declared['sorption-100-CFC-coarse']['directory'] != excluded['sorption-100-CFC-coarse']['directory'],
            'Superseded sorption trial cannot also be a qualified case')
    return rows, prows, differences


def compact_water(row):
    diagnostic = row['regional_water_diagnostics']
    def statistic(region, field, stat):
        value = region.get(field)
        return value[stat] if value is not None else None
    return dict(convention='RH=p_out*yw/psat(T); means are cell-volume weighted. Wet-cell selection and full phase/volume diagnostics are in the coupled archive.',
        regions={name:dict(
            relative_humidity_mean=statistic(region, 'relative_humidity', 'volume_weighted_mean'),
            relative_humidity_max=statistic(region, 'relative_humidity', 'max'),
            wet_cell_relative_humidity_max=statistic(region, 'wet_cells_relative_humidity', 'max'),
            liquid_saturation_mean=statistic(region, 'liquid_saturation', 'volume_weighted_mean'),
            transported_hydration_mean=statistic(region, 'transported_hydration', 'volume_weighted_mean'),
            conductivity_hydration_mean=statistic(region, 'conductivity_hydration', 'volume_weighted_mean'))
            for name,region in diagnostic['regions'].items()
            if region.get('relative_humidity') is not None or region.get('transported_hydration') is not None})


def build_summary(study, coupled, controls, pressure, configs):
    rows, prows, differences = validate_reports(study, coupled, controls, pressure, configs)
    def compact(row):
        keys = ('label', 'design', 'mesh', 'variant', *QUANTITIES, 'cells', 'config_sha256',
                'solver_binary_sha256', 'max_audit_error', 'published_comparison')
        return {key: row[key] for key in keys}
    refs = [compact(rows[label]) for label in sorted(PRIMARY)]
    closures = []
    for label, row in rows.items():
        if row['variant'] not in ('phase-300', 'phase-1000', 'sorption-100', 'frame-only', 'legacy-frame'):
            continue
        baseline = rows['CFC-coarse-debug' if row['design'] == 'CFC' else 'IGA-coarse']
        closures.append(dict(**compact(row),
            baseline=baseline['label'], relative_to_default={k: row[k]/baseline[k]-1 for k in QUANTITIES},
            exact_config_differences={k: dict(default=baseline['config'].get(k), variant=row['config'].get(k))
                for k in baseline['config'].keys() | row['config'].keys() if baseline['config'].get(k) != row['config'].get(k)},
            water_diagnostics=compact_water(row)))
    paper_pass = all(rows[label]['published_comparison'][key]['within_five_percent']
                     for label in PRIMARY for key in ('current_density_A_cm2', 'pressure_drop_Pa'))
    fine_pass = all(rows[f'warm-{design}-fine']['published_comparison'][key]['within_five_percent']
                    for design in ('CFC', 'GA', 'IGA') for key in ('current_density_A_cm2', 'pressure_drop_Pa'))
    pairwise = [r for r in coupled['pairwise_mesh_rankings'] if r['variant'] == 'mass-frame']
    return dict(schema_version=1, created_utc=datetime.now(timezone.utc).isoformat(), model_revision=REVISION,
        status=('numerical_audits_complete_paper_comparison_passed' if fine_pass else 'numerical_audits_complete_paper_comparison_failed'), authors_COMSOL_file_used=False,
        calibration_performed=False, paper_validated=False, corrected_default_modes=MODES,
        default_warm_config_differences=differences, default_physical_configuration=configs['fresh-default'],
        pressure_definition='Area-mean cathode inlet minus outlet static pressure. Pumping uses cathode inlet volume flow. Cross-electrode ranges are diagnostic only.',
        numerical_validation=dict(coupled_cases=19, primary_mesh_cases=9, all_saved_field_audits_passed=True,
            mesh=coupled['default_mesh_validation'], pairwise_mesh_rankings=pairwise,
            all_pairwise_ranking_resolution_screens_passed=all(r['ranking_resolution_screen_passed'] is True for r in pairwise),
            controls=dict(complete=True, relative_screen=1e-4, comparisons=controls['comparisons']),
            atoms=dict(all_completed_audits_passed=True, audited_cases=len(controls['atom_audits']),
                equations=next(iter(controls['atom_audits'].values()))['equations'],
                maximum_local_L1_relative={element:max(a['atoms'][element]['local_L1_flux_defect_relative'] for a in controls['atom_audits'].values()) for element in ('H','O','N')})),
        paper_screens=dict(threshold=.05, uncertainty_claim=False,
            source='Li2026 Figure7(f) current and stated cathode pressure references; Figure4 remains separate.',
            all_primary_current_and_pressure_passed=paper_pass, fine_current_and_pressure_passed=fine_pass,
            all_declared_variant_current_and_pressure_passed=coupled['all_current_and_pressure_reference_screens_passed'],
            pairwise_expected_published_ranking_screens={f"{r['left']}/{r['right']}":r['expected_published_ranking_screen_passed'] for r in pairwise}),
        reference_cases=refs, closure_sensitivities=closures,
        reference_water_diagnostics={label:compact_water(rows[label]) for label in sorted(PRIMARY)},
        figure4_distinct_current_diagnostic=dict(source='Li2026 Figure4 CFC mesh-study, approximately1.099 A/cm2; distinct from Figure7(f)1.2021 at stated0.4 V.',
            value_A_cm2=1.099, approximate=True, used_for_benchmark_screen=False,
            CFC_fine_relative_error=rows['warm-CFC-fine']['current_density_A_cm2']/1.099-1,
            interpretation='Source-reference ambiguity retained; this does not replace or pass the Figure7 benchmark.'),
        pressure_observables={label:dict(cathode_pressure_definitions=p['cathode_pressure_definitions'],
            range_observables=p['range_observables'], cross_electrode_range_warning=p['cross_electrode_range_warning'])
            for label,p in prows.items()},
        excluded_trials=[dict(x, classification='failed_startup' if Path(x['directory']).name.startswith('phase-') else 'intentional_stop',
                              used_as_qualified_result=False) for x in study['excluded_trials']],
        execution_protocol=study['execution_protocol'], scope='Declared local CPU numerical qualification. Scalar initialization controls do not establish all-field agreement. Mesh sensitivity screens are not rigorous error bounds. No native Rivium qualification or experimental replication claim.')


def generate(args):
    repo = args.repo.resolve(); output = args.output.resolve()
    require(not output.exists(), 'Refusing to overwrite an existing summary')
    old = repo/'benchmarks/P011/reconstruction-validation.json'
    require(output != old.resolve() and sha(old) == V10_SHA, 'Historical v10 summary must remain unchanged')
    study = read(args.study)
    evidence = {'study':artifact(args.study, repo)}
    configs = {}
    for variant, record in study['configurations'].items():
        p = repo/record['path']; require(sha(p) == record['sha256'], variant + ': frozen configuration changed')
        configs[variant] = read(p)
    for key, path in (('coupled', args.coupled_report), ('controls', args.controls_report), ('pressure', args.pressure_report)):
        evidence[key] = archive(path, repo)
    coupled, controls, pressure = map(read, (args.coupled_report, args.controls_report, args.pressure_report))
    result = build_summary(study, coupled, controls, pressure, configs)
    # Verify actual current defaults and all archived executable source inputs.
    sys.path.insert(0, str(repo/'src'))
    from flowfield.problems.level1_small_continuous.p011.config import TaperedConfig, MODEL_REVISION
    require(MODEL_REVISION == REVISION, 'Current production revision changed')
    compare(TaperedConfig().to_dict(), configs['fresh-default'], 'actual_production_default')
    current_inputs = {'solver/'+str(p.relative_to(repo/P011/'solver')):sha(p)
        for p in (repo/P011/'solver').rglob('*') if p.is_file() and p.suffix not in ('.pyc','.o','.dep') and 'linux' not in str(p.parent)}
    geometry_sha = sha(repo/P011/'geometry.py')
    archive_root = Path(args.coupled_report).resolve().parent
    py_snapshot = archive_root/'python-source/flowfield/problems/level1_small_continuous/p011'
    python_hashes = {str(p.relative_to(repo)):sha(p) for p in (repo/P011).rglob('*.py')}
    for name, digest in python_hashes.items():
        require(sha(py_snapshot/Path(name).relative_to(P011)) == digest, 'Current Python differs from coupled archive: '+name)
    check_counts = {}
    objective_vectors = {}
    for row in coupled['observations']:
        label = row['label']; folder = archive_root/label
        require({k:v for k,v in row['input_sha256'].items() if k.startswith('solver/')} == current_inputs,
                label + ': executable source differs from current headers')
        require(row['geometry_source_sha256'] == geometry_sha, label + ': geometry source changed')
        recorded, independent, manifest = map(read, (folder/'result.json',folder/'independent-audit.json',folder/'case.json'))
        require(recorded['status'] == 'ok' and recorded['paper_validated'] is False, label + ': unqualified record')
        for k in manifest: compare(recorded[k],manifest[k],label+'.manifest.'+k)
        for k in ('objective','objectives','metrics'): compare(recorded[k],independent[k],label+'.audit.'+k)
        for k in ('input_sha256','config_sha256','solver_binary_sha256'): compare(recorded[k],row[k],label+'.'+k)
        compare(recorded['objective'],row['objective'],label+'.objective')
        for k in QUANTITIES[:2]:compare(recorded['metrics'][k],row[k],label+'.'+k)
        check_counts[label] = len(independent['metrics']['checks'])
        objective_vectors[label] = independent['objectives']
    evidence['production_source'] = dict(python_sha256=python_hashes,solver_inputs_sha256=current_inputs,
                                       geometry_sha256=geometry_sha,all_19_sources_match=True)
    evidence['configurations'] = study['configurations']
    result['numerical_validation']['independent_check_counts'] = check_counts
    result['objective_definition'] = 'Minimize objective_scale*pumping_power_W/output_power_W; multi-objective minimizes pumping_power_W and negative_output_power_W.'
    for row in result['reference_cases'] + result['closure_sensitivities']:
        row['multi_objective_values'] = objective_vectors[row['label']]
    # Separate frozen operator evidence, source research and dry plan qualification.
    for key, relative in (('operator',LOGS/'mass-frame-verification-v11/report.json'),
                          ('closure_sources',LOGS/'closure-research-v11/closure-research.json'),
                          ('scientific_review',LOGS/'scientific-review-v11/review.json')):
        evidence[key] = archive(repo/relative, repo)
    operator = read(repo/LOGS/'mass-frame-verification-v11/report.json')
    require(operator['passed'] is True and operator['case_count'] == 12
            and len(set(operator['case_names'])) == 12 and operator['snapshots_match_current_production'] is True,
            'Twelve qualified operator cases required')
    for name,digest in operator['production_header_sha256'].items():
        require(current_inputs.get('solver/'+name) == digest, 'Operator header differs: '+name)
    for item in operator['archive_reports']:
        p=repo/item['path'];require(sha(p)==item['sha256'],'Operator subreport changed');archive(p,repo)
    result['numerical_validation']['operator'] = operator
    integration = read(repo/LOGS/'integration-v11/integration-summary.json')
    require(integration['total_verified_plans'] == 45 and len(integration['verified_combinations']) == 45
            and integration['dry_run_only'] is True, 'Expected 45 dry plans')
    require(integration['corrected_default_modes'] == MODES, 'Dry plan modes differ')
    combinations = {(r['regime'],r['optimizer'],r['seed']) for r in integration['verified_combinations']}
    expected = {(regime,method,seed) for regime,methods in [('single',('turbo','cmaes','random','bo','lqcmaes')),
                ('multi',('nsga2','qlognehvi','qlognparego','random'))] for method in methods for seed in range(42,47)}
    require(combinations == expected, 'Dry plan combinations incomplete')
    for row in integration['verified_combinations']:
        require(row['budget'] == 100 and row['corrected_default_verified'] is True
                and row['config_sha256'] == TaperedConfig().fingerprint, 'Dry plan config/budget differs')
    for plan in integration['plans'].values():
        require(sha(repo/LOGS/'integration-v11'/plan['plan_file']) == plan['plan_sha256'], 'Dry plan file changed')
    unit = repo/LOGS/'integration-v11/unit-tests.log'; log = unit.read_text()
    match = re.search(r'Ran (\d+) tests in ([\d.]+)s\s+OK\s*$',log)
    require(match is not None and int(match.group(1)) == 163, 'Complete passing163-unit-test evidence required')
    evidence['unit_tests'] = artifact(unit,repo)
    evidence['integration'] = artifact(repo/LOGS/'integration-v11/integration-summary.json',repo)
    evidence['generator'] = artifact(Path(__file__),repo)
    evidence['historical_v10_summary_preserved'] = artifact(old,repo)
    result['numerical_validation']['unit_tests'] = dict(count=163,passed=True,reported_wall_time_s=float(match.group(2)),**evidence['unit_tests'])
    result['benchmark_integration'] = dict(total_verified_plans=45,plans=integration['plans'],runtime_qualification=integration['runtime_qualification'])
    result['evidence'] = evidence
    # No output is opened until all prerequisites have been checked. Exclusive
    # creation protects an existing result, even if another writer races us.
    serialized=json.dumps(result,indent=2,allow_nan=False)+'\n'
    require(sha(old) == V10_SHA, 'Historical summary changed during aggregation')
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('x') as stream:stream.write(serialized)
    return result


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',type=Path,default=ROOT)
    p.add_argument('--study',type=Path,required=True)
    p.add_argument('--coupled-report',type=Path,required=True)
    p.add_argument('--controls-report',type=Path,required=True)
    p.add_argument('--pressure-report',type=Path,required=True)
    p.add_argument('--output',type=Path,default=ROOT/'benchmarks/P011/mass-frame-validation.json')
    args=p.parse_args(argv)
    try: result=generate(args)
    except (ValueError,KeyError,FileNotFoundError) as error:p.exit(2,'Summary not written: '+str(error)+'\n')
    print(json.dumps(dict(output=str(args.output),coupled_cases=19,primary_cases=9,
        paper_screens=result['paper_screens'],paper_validated=False),indent=2))
    return 0


if __name__=='__main__':raise SystemExit(main())
