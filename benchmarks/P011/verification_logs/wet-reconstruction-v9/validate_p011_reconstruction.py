#!/usr/bin/env python3
"""Audit a declared P011 closure study without calibrating to the references.

The study JSON lists cases with label, variant, design, mesh and directory.
Directories contain exactly one completed P011 case. Existing evidence is
never overwritten. Numerical qualification and paper agreement stay separate.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil

import numpy as np
import flowfield

from flowfield.evaluation import CaseEvaluator
from flowfield.problems.level1_small_continuous.p011.evaluation import CASE
from flowfield.problems.level1_small_continuous.p011.reference import reference_summary
from flowfield.problems.level1_small_continuous.p011.metrics import mesh_arrays, values
from types import SimpleNamespace


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compare_recorded_numbers(recorded, audited, label):
    if isinstance(audited, dict):
        if not isinstance(recorded, dict) or set(recorded) != set(audited):
            raise ValueError(f'{label}: result/audit keys differ')
        for key, value in audited.items():
            compare_recorded_numbers(recorded[key], value, f'{label}.{key}')
    elif isinstance(audited, (int, float)) and not isinstance(audited, bool):
        if (isinstance(recorded, bool) or not isinstance(recorded, (int, float))
                or not math.isfinite(recorded)
                or not math.isclose(recorded, audited, rel_tol=1e-10, abs_tol=1e-13)):
            raise ValueError(f'{label}: saved result disagrees with independent audit')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, required=True)
    parser.add_argument('--archive', type=Path, required=True)
    args = parser.parse_args()
    if args.archive.exists():
        parser.error('Choose a new archive; historical evidence is immutable')
    specification = json.loads(args.study.read_text())
    repo = Path(__file__).resolve().parents[1]
    expected_configs = {}
    for variant, record in specification['configurations'].items():
        path = repo/record['path']
        if sha(path) != record['sha256']:
            raise ValueError(f'{variant}: frozen configuration hash changed')
        expected_configs[variant] = json.loads(path.read_text())
    references = reference_summary()['designs']
    observations = []
    validated = []
    labels = set()
    comparisons_seen = set()
    variant_configs = {}
    if not specification['cases']:
        raise ValueError('The declared study must contain cases')
    for item in specification['cases']:
        label = item['label']
        if label in labels or Path(label).name != label:
            raise ValueError('Case labels must be unique simple names')
        labels.add(label)
        comparison_key = (item['variant'], item['design'], item['mesh'])
        if comparison_key in comparisons_seen:
            raise ValueError(f'{label}: duplicate variant/design/mesh comparison')
        comparisons_seen.add(comparison_key)
        cases = list(Path(item['directory']).glob('P011-*/case.json'))
        if len(cases) != 1:
            raise ValueError(f'{label}: expected exactly one case')
        case = cases[0].parent
        manifest = json.loads(cases[0].read_text())
        if manifest['config'] != dict(expected_configs[item['variant']], mesh=item['mesh']):
            raise ValueError(f'{label}: case does not match its declared frozen variant')
        physical_config = {key: value for key, value in manifest['config'].items() if key != 'mesh'}
        previous = variant_configs.setdefault(item['variant'], physical_config)
        if previous != physical_config:
            raise ValueError(f'{label}: mixed configurations within one variant')
        if manifest['config']['mesh'] != item['mesh']:
            raise ValueError(f'{label}: wrong mesh')
        if manifest['design_geometry']['normalized_design'] != references[item['design']]['geometry']['normalized_design']:
            raise ValueError(f'{label}: wrong reference geometry')
        audited = CaseEvaluator(CASE).extract_results(case)
        recorded = json.loads((case/'result.json').read_text())
        if recorded.get('status') != 'ok' or recorded.get('paper_validated') is not False:
            raise ValueError(f'{label}: failed case or unsupported paper-validation claim')
        for key in ('model_revision', 'config', 'config_sha256', 'design_geometry', 'cells', 'input_sha256'):
            if recorded[key] != manifest[key]:
                raise ValueError(f'{label}: saved result/manifest mismatch for {key}')
        for key in ('objective', 'objectives', 'metrics'):
            compare_recorded_numbers(recorded[key], audited[key], f'{label}.{key}')
        metrics = audited['metrics']
        status = json.loads((case/'postProcessing/p011/status.json').read_text())
        latest = case/str(status['iteration'])
        geometry = mesh_arrays(case, manifest['design_geometry'], SimpleNamespace(**manifest['config']))
        material = geometry['material']
        count = len(material)
        velocity = values((latest/'U').read_text(), 'internalField', count, 3)
        temperature = values((latest/'T').read_text(), 'internalField', count)
        hydration = values((latest/'lambda').read_text(), 'internalField', count)
        water = values((latest/'yw').read_text(), 'internalField', count)
        oxygen = values((latest/'yr').read_text(), 'internalField', count)
        saturation = values((latest/'s').read_text(), 'internalField', count)
        cathode = np.isin(material, (1, 2, 3))
        channel = material == 1
        ct = manifest['config']['outlet_pressure']/(8.314462618*temperature)
        row = dict(item, case_directory=str(case.resolve()),
                   model_revision=manifest['model_revision'], config=manifest['config'],
                   initialization=manifest.get('initialization'),
                   config_sha256=manifest['config_sha256'], cells=manifest['cells'],
                   numerical_audit_passed=True,
                   max_audit_error=max(metrics['checks'].values()),
                   current_density_A_cm2=metrics['current_density_A_cm2'],
                   pressure_drop_Pa=metrics['pressure_drop_Pa'],
                   objective=audited['objective'],
                   cathode_max_speed_m_s=float(np.linalg.norm(velocity[channel], axis=1).max()),
                   cathode_max_water_concentration_mol_m3=float((ct[cathode]*water[cathode]).max()),
                   cathode_channel_max_water_concentration_mol_m3=float((ct[channel]*water[channel]).max()),
                   cathode_channel_min_oxygen_concentration_mol_m3=float((ct[channel]*oxygen[channel]).min()),
                   cathode_channel_max_liquid_concentration_mol_m3=float((saturation[channel]*manifest['config']['liquid_density']/.018).max()),
                   membrane_mean_transported_hydration=float(np.average(hydration[material == 4], weights=geometry['volumes'][material == 4])))
        row['final_field_sha256'] = {str(p.relative_to(case)): sha(p) for p in sorted(latest.iterdir()) if p.is_file()}
        row['solver_binary_sha256'] = sha(case/'bin/flowfieldP011Foam')
        if recorded.get('solver_binary_sha256') != row['solver_binary_sha256']:
            raise ValueError(f'{label}: recorded solver binary changed')
        reference = references[item['design']]
        row['published_comparison'] = {
            key: dict(published=reference[key], relative_error=row[key]/reference[key]-1,
                      within_five_percent=abs(row[key]/reference[key]-1) <= .05)
            for key in ('current_density_A_cm2', 'pressure_drop_Pa')}
        if item['design'] in ('CFC', 'IGA'):
            source = dict(CFC=(.824, 1.441, 18.497), IGA=(.909, 1.093, 18.512))[item['design']]
            row['spatial_reference_diagnostics'] = dict(
                published_velocity_max_m_s=source[0], published_oxygen_min_mol_m3=source[1],
                published_water_max_mol_m3=source[2],
                velocity_relative_error=row['cathode_max_speed_m_s']/source[0]-1,
                oxygen_relative_error=row['cathode_channel_min_oxygen_concentration_mol_m3']/source[1]-1,
                vapor_water_relative_error=row['cathode_channel_max_water_concentration_mol_m3']/source[2]-1,
                liquid_water_relative_error=row['cathode_channel_max_liquid_concentration_mol_m3']/source[2]-1,
                source='Li2026 page9 section5.2 and page10 Figures9-10 at0.4V.',
                caveat='Source velocity plots selected cross sections, not a certified global3D maximum. '
                       'Water text says liquid while plotted inlet concentrations resemble saturated vapor; '
                       'gas- and liquid-water comparisons are distinct hypotheses, not equivalent validated observables.')
        observations.append(row)
        validated.append((label, case, audited))
    comparisons = []
    for variant, mesh in sorted({(x['variant'], x['mesh']) for x in observations}):
        subset = {x['design']: x for x in observations if (x['variant'], x['mesh']) == (variant, mesh)}
        if 'CFC' in subset and 'IGA' in subset:
            cfc, iga = subset['CFC'], subset['IGA']
            ratios = {key: iga[key]/cfc[key] for key in ('current_density_A_cm2', 'pressure_drop_Pa', 'objective', 'cathode_max_speed_m_s')}
            comparisons.append(dict(variant=variant, mesh=mesh, IGA_over_CFC=ratios,
                expected_paper_directions_match=ratios['current_density_A_cm2'] > 1 and ratios['pressure_drop_Pa'] > 1 and ratios['objective'] < 1 and ratios['cathode_max_speed_m_s'] > 1))
    refinement = []
    for variant, design in sorted({(x['variant'], x['design']) for x in observations}):
        subset = {x['mesh']: x for x in observations if (x['variant'], x['design']) == (variant, design)}
        for lower, upper in (('coarse', 'medium'), ('medium', 'fine')):
            if lower in subset and upper in subset:
                refinement.append(dict(variant=variant, design=design, lower=lower, upper=upper,
                    relative_changes={key: subset[upper][key]/subset[lower][key]-1 for key in ('current_density_A_cm2', 'pressure_drop_Pa', 'objective')}))
    primary_variant = specification.get('primary_variant', 'default')
    default_cases = {(x['design'], x['mesh']): x for x in observations if x['variant'] == primary_variant}
    complete_default = all((design, mesh) in default_cases for design in ('CFC', 'IGA')
                           for mesh in ('coarse', 'medium', 'fine'))
    mesh_validation = dict(primary_variant=primary_variant,
                           complete_CFC_IGA_three_mesh_matrix=complete_default,
                           engineering_refinement_screen=.02,
                           caveat='Refinement differences are numerical sensitivity estimates, not rigorous discretization-error or experimental-uncertainty bounds.')
    if complete_default:
        ranking = {}
        for key in ('current_density_A_cm2', 'pressure_drop_Pa', 'objective'):
            differences = {mesh: default_cases['IGA', mesh][key]-default_cases['CFC', mesh][key]
                           for mesh in ('coarse', 'medium', 'fine')}
            uncertainty = sum(abs(default_cases[design, 'fine'][key]-default_cases[design, 'medium'][key])
                              for design in ('CFC', 'IGA'))
            ranking[key] = dict(IGA_minus_CFC=differences,
                same_sign_on_all_meshes=bool(len({int(np.sign(v)) for v in differences.values()}) == 1 and differences['fine'] != 0),
                combined_absolute_medium_fine_changes=uncertainty,
                fine_difference_exceeds_combined_changes=abs(differences['fine']) > uncertainty,
                published_expected_direction_matches=bool(differences['fine'] < 0 if key == 'objective' else differences['fine'] > 0))
        changes = [r for r in refinement if r['variant'] == primary_variant and r['upper'] == 'fine']
        mesh_validation.update(rankings=ranking,
            refinement_screen_passed=all(abs(value) <= .02 for r in changes for value in r['relative_changes'].values()),
            ranking_resolution_screen_passed=all(r['same_sign_on_all_meshes'] and r['fine_difference_exceeds_combined_changes'] for r in ranking.values()),
            expected_published_ranking_screen_passed=all(r['published_expected_direction_matches'] for r in ranking.values()))
    report = dict(study=specification, observations=observations, cross_design_comparisons=comparisons,
                  mesh_refinement=refinement, calibration_performed=False, paper_validated=False,
                  default_mesh_validation=mesh_validation,
                  numerical_audits_passed=True,
                  five_percent_screen='Declared engineering comparison threshold, not published experimental uncertainty.',
                  all_current_and_pressure_reference_screens_passed=all(
                      x['published_comparison'][key]['within_five_percent'] for x in observations
                      for key in ('current_density_A_cm2', 'pressure_drop_Pa')))
    args.archive.mkdir(parents=True)
    # Keep the actual imported implementation (including isolated probes), so
    # later default/mesh revisions cannot silently alter historical re-audits.
    shutil.copytree(Path(flowfield.__file__).resolve().parent,
                    args.archive/'python-source'/'flowfield',
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    shutil.copy2(args.study, args.archive/'study.json')
    (args.archive/'configurations').mkdir()
    for variant, record in specification['configurations'].items():
        shutil.copy2(repo/record['path'], args.archive/'configurations'/f'{variant}.json')
    for label, case, audited in validated:
        dest = args.archive/label
        dest.mkdir()
        for name in ('case.json', 'design.json', 'result.json', 'log.flowfieldP011Foam', 'log.wmake'):
            if (case/name).is_file():
                shutil.copy2(case/name, dest/name)
        shutil.copytree(case/'postProcessing/p011', dest/'postProcessing')
        shutil.copytree(case/'solver', dest/'solver')
        (dest/'independent-audit.json').write_text(json.dumps(audited, indent=2, allow_nan=False)+'\n')
    (args.archive/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    shutil.copy2(Path(__file__), args.archive/Path(__file__).name)
    inventory = {str(p.relative_to(args.archive)): sha(p) for p in sorted(args.archive.rglob('*')) if p.is_file()}
    (args.archive/'inventory.json').write_text(json.dumps(inventory, indent=2)+'\n')
    print(json.dumps(dict(archive=str(args.archive), cases=len(observations),
                         numerical_audits_passed=True,
                         all_current_and_pressure_reference_screens_passed=report['all_current_and_pressure_reference_screens_passed']), indent=2))


if __name__ == '__main__':
    main()
