#!/usr/bin/env python3
"""Audit a declared P011 closure study without calibrating to the references.

The study JSON lists cases with label, variant, design, mesh and directory.
Directories are direct cases or contain exactly one completed P011 child. Existing evidence is
never overwritten. Numerical qualification and paper agreement stay separate.
"""
import argparse
import hashlib
import json
from itertools import combinations
import math
from pathlib import Path
import shutil

import numpy as np
import flowfield

from flowfield.evaluation import CaseEvaluator
from flowfield.problems.level1_small_continuous.p011.evaluation import CASE
from flowfield.problems.level1_small_continuous.p011.reference import reference_summary
from flowfield.problems.level1_small_continuous.p011.metrics import mesh_arrays, values
from flowfield.problems.level1_small_continuous.p011.case import saturation_pressure, equilibrium_water
from flowfield.problems.level1_small_continuous.p011.geometry import ZONES, FLUID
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
                or not math.isfinite(recorded) or not math.isfinite(audited)
                or not math.isclose(recorded, audited, rel_tol=1e-10, abs_tol=1e-13)):
            raise ValueError(f'{label}: saved result disagrees with independent audit')
    elif isinstance(audited, list):
        if not isinstance(recorded, list) or len(recorded) != len(audited):
            raise ValueError(f'{label}: result/audit lists differ')
        for index, value in enumerate(audited):
            compare_recorded_numbers(recorded[index], value, f'{label}[{index}]')
    elif type(recorded) is not type(audited) or recorded != audited:
        raise ValueError(f'{label}: saved result disagrees with independent audit')


def resolve_case_directory(directory, label):
    """Accept a direct case or one child case; reject ambiguous containers."""
    directory = Path(directory)
    candidates = ([directory/'case.json'] if (directory/'case.json').is_file() else [])
    candidates += sorted(directory.glob('P011-*/case.json'))
    if len(candidates) != 1:
        raise ValueError(f'{label}: expected exactly one direct or child case')
    return candidates[0].parent


def regional_water_diagnostics(material, volumes, temperature, hydration, vapor, saturation,
                               config, wet_threshold=1e-8):
    """Report phase/volume conventions explicitly; these are not audit gates."""
    material = np.asarray(material)
    arrays = [np.asarray(x, dtype=float) for x in (volumes, temperature, hydration, vapor, saturation)]
    if (material.ndim != 1 or not len(material)
            or any(x.shape != material.shape or not np.isfinite(x).all() for x in arrays)
            or not np.isin(material, range(len(ZONES))).all()):
        raise ValueError('Regional diagnostics require finite, matching material fields')
    volumes, temperature, hydration, vapor, saturation = arrays
    if (np.any(volumes <= 0) or np.any(temperature <= 0)
            or not math.isfinite(wet_threshold) or wet_threshold < 0):
        raise ValueError('Regional diagnostics require positive volume/temperature and a valid wet threshold')
    gas = np.isin(material, tuple(FLUID))
    ionic = np.isin(material, (3, 4, 5))
    cl = np.isin(material, (3, 5))
    porosity = np.where(np.isin(material, (1, 7)), 1.,
                        np.where(cl, config.cl_porosity, config.gdl_porosity))
    psat = np.array([saturation_pressure(t) for t in temperature])
    rh = config.outlet_pressure*vapor/psat
    vapor_gas = config.outlet_pressure*vapor/(8.314462618*temperature)
    liquid_pore = saturation*config.liquid_density/.018
    conductive = hydration.copy()
    model = config.membrane_conductivity_model
    if model == 'saturated_vapor':
        conductive[material == 4] = equilibrium_water(1.)
    elif model == 'saturated_vapor_all_ionomer':
        conductive[ionic] = equilibrium_water(1.)
    elif model != 'local_hydration':
        raise ValueError('Unknown membrane conductivity model')
    prescribed = config.water_transport_model == 'prescribed_wet_vapor'
    if not prescribed and config.water_transport_model != 'conservative_multiphase':
        raise ValueError('Unknown water transport model')
    targets = (np.full(len(material), equilibrium_water(1.)) if prescribed
               else np.array([equilibrium_water(a) for a in rh+2*saturation]))

    def summary(data, mask):
        if not np.any(mask):
            return None
        return dict(min=float(data[mask].min()), max=float(data[mask].max()),
                    volume_weighted_mean=float(np.average(data[mask], weights=volumes[mask])))

    regions = {}
    for identifier, name in enumerate(ZONES):
        mask = material == identifier
        if not np.any(mask):
            continue
        gm = mask & gas
        im = mask & ionic
        target_mask = im if prescribed else mask & cl
        wet = gm & (saturation > wet_threshold)
        regions[name] = dict(material_id=identifier, cells=int(mask.sum()),
            volume_m3=float(volumes[mask].sum()), temperature_K=summary(temperature, mask),
            relative_humidity=summary(rh, gm), vapor_concentration_per_gas_volume_mol_m3=summary(vapor_gas, gm),
            vapor_concentration_per_bulk_volume_mol_m3=summary(porosity*(1-saturation)*vapor_gas, gm),
            liquid_saturation=summary(saturation, gm),
            liquid_concentration_per_pore_volume_mol_m3=summary(liquid_pore, gm),
            liquid_concentration_per_bulk_volume_mol_m3=summary(porosity*liquid_pore, gm),
            transported_hydration=summary(hydration, im), conductivity_hydration=summary(conductive, im),
            water_equilibrium_target=summary(targets, target_mask),
            equilibrium_minus_transported_hydration=summary(targets-hydration, target_mask),
            wet_cells=int(wet.sum()), wet_cell_volume_fraction=float(volumes[wet].sum()/volumes[mask].sum()),
            wet_cells_relative_humidity=summary(rh, wet))
    return dict(water_transport_model=config.water_transport_model,
        membrane_conductivity_model=model, wet_cell_saturation_threshold=wet_threshold,
        conventions=dict(relative_humidity='outlet_pressure*yw/psat(T), consistent with the model constant-pressure gas EOS',
            liquid_bulk='porosity*s*liquid_density/0.018; s is liquid fraction of pore volume',
            liquid_pore='s*liquid_density/0.018; excludes the porous-medium volume correction',
            hydration_target='waterEq(1) throughout ionomer in prescribed_wet_vapor; waterEq(RH+2s) in CL only otherwise',
            membrane_hydration='Transported lambda and conductivity hydration are distinct; conservative PEM has no local gas-equilibrium target',
            wet_cells='Diagnostic cutoff only; it does not change any numerical acceptance threshold',
            material_scope='Gas diagnostics are null outside gas materials; hydration is null outside ionomer materials'),
        regions=regions)


RANK_METRICS = ('current_density_A_cm2', 'pressure_drop_Pa', 'objective')
MESHES = ('coarse', 'medium', 'fine')
DESIGNS = ('CFC', 'GA', 'IGA')


def design_comparisons(observations, references):
    """Same-mesh pair comparisons; scalar reference direction is conditional."""
    comparisons = []
    for variant, mesh in sorted({(x['variant'], x['mesh']) for x in observations}):
        subset = {x['design']: x for x in observations if (x['variant'], x['mesh']) == (variant, mesh)}
        for left, right in combinations([name for name in DESIGNS if name in subset], 2):
            a, b = subset[left], subset[right]
            common = {key: (key in a and key in b and math.isfinite(a[key]) and math.isfinite(b[key])
                            and math.isclose(a[key], b[key], rel_tol=1e-10, abs_tol=1e-14))
                      for key in ('inlet_flow_m3_s', 'active_area_m2', 'cell_voltage_V', 'objective_scale')}
            common['reference_voltage_0_4V'] = all(math.isclose(x.get('cell_voltage_V', math.nan), .4,
                rel_tol=0., abs_tol=1e-12) for x in (a, b))
            applicable = all(common.values())
            differences = {key: b[key]-a[key] for key in RANK_METRICS}
            reference_differences = {key: references[right][key]-references[left][key] for key in RANK_METRICS[:2]}
            reference_differences['objective'] = (references[right]['pressure_drop_Pa']/references[right]['current_density_A_cm2']
                - references[left]['pressure_drop_Pa']/references[left]['current_density_A_cm2'])
            directions = {key: (bool(np.sign(differences[key]) == np.sign(reference_differences[key]))
                               if key != 'objective' or applicable else None) for key in RANK_METRICS}
            comparisons.append(dict(variant=variant, mesh=mesh, left=left, right=right,
                right_minus_left=differences,
                right_over_left={key: b[key]/a[key] if a[key] != 0 else None for key in RANK_METRICS},
                expected_paper_directions_match=directions,
                objective_expectation_applicable=applicable, common_objective_inputs=common,
                objective_expectation='Direction from Fig7f pressure/current ratio, conditional on common feed, area, voltage and objective scale; not an exact published scalar value.'))
    return comparisons


def pairwise_mesh_screens(observations, comparisons, threshold=.02):
    """Keep incomplete and unresolved ranking evidence distinct from a pass."""
    screens = []
    for variant, left, right in sorted({(x['variant'], x['left'], x['right']) for x in comparisons}):
        pairs = {x['mesh']: x for x in comparisons if (x['variant'], x['left'], x['right']) == (variant, left, right)}
        cases = {(x['design'], x['mesh']): x for x in observations if x['variant'] == variant}
        shared = [mesh for mesh in MESHES if mesh in pairs]
        has_refinement = all(mesh in pairs for mesh in ('medium', 'fine'))
        complete = all(mesh in pairs for mesh in MESHES)
        rankings = {}
        for key in RANK_METRICS:
            differences = {mesh: pairs[mesh]['right_minus_left'][key] for mesh in shared}
            signs = {int(np.sign(value)) for value in differences.values()}
            same = len(signs) == 1 and 0 not in signs
            uncertainty = (sum(abs(cases[design, 'fine'][key]-cases[design, 'medium'][key])
                               for design in (left, right)) if has_refinement else None)
            expected = {mesh: pairs[mesh]['expected_paper_directions_match'][key] for mesh in shared}
            rankings[key] = dict(right_minus_left=differences, same_sign_on_available_meshes=same,
                same_sign_on_all_meshes=bool(complete and same),
                combined_absolute_medium_fine_changes=uncertainty,
                fine_difference_exceeds_combined_changes=(abs(differences['fine']) > uncertainty if has_refinement else None),
                published_expected_direction_matches=expected)
        relative = ({design: {key: cases[design, 'fine'][key]/cases[design, 'medium'][key]-1
                              if cases[design, 'medium'][key] != 0 else None for key in RANK_METRICS}
                     for design in (left, right)} if has_refinement else None)
        screens.append(dict(variant=variant, left=left, right=right, shared_meshes=shared,
            complete_three_mesh_pair=complete, medium_fine_pair_available=has_refinement,
            engineering_refinement_screen=threshold, rankings=rankings,
            medium_fine_relative_changes=relative,
            refinement_screen_passed=(all(v is not None and abs(v) <= threshold for row in relative.values() for v in row.values())
                                      if has_refinement else None),
            ranking_resolution_screen_passed=(all(r['same_sign_on_all_meshes'] and r['fine_difference_exceeds_combined_changes']
                                                  for r in rankings.values()) if complete else None),
            expected_published_ranking_screen_passed=all(value is True for r in rankings.values()
                for value in r['published_expected_direction_matches'].values()),
            caveat='Pairwise refinement changes are engineering sensitivity screens, not rigorous error bounds. Missing meshes cannot pass a three-mesh resolution screen.'))
    return screens


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, required=True)
    parser.add_argument('--archive', type=Path, required=True)
    args = parser.parse_args(argv)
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
        case = resolve_case_directory(item['directory'], label)
        manifest = json.loads((case/'case.json').read_text())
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
        # A saved success must retain every declared input/provenance record,
        # including initialization and the geometry/source hashes.
        for key in manifest:
            if (json.dumps(recorded[key], sort_keys=True, allow_nan=False)
                    != json.dumps(manifest[key], sort_keys=True, allow_nan=False)):
                raise ValueError(f'{label}: saved result/manifest mismatch for {key}')
        for key in audited:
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
                   input_sha256=manifest['input_sha256'],
                   geometry_source_sha256=manifest['geometry_source_sha256'],
                   numerical_audit_passed=True,
                   max_audit_error=max(metrics['checks'].values()),
                   current_density_A_cm2=metrics['current_density_A_cm2'],
                   pressure_drop_Pa=metrics['pressure_drop_Pa'],
                   objective=audited['objective'],
                   inlet_flow_m3_s=metrics['inlet_flow_m3_s'],
                   active_area_m2=manifest['design_geometry']['active_area_m2'],
                   cell_voltage_V=manifest['config']['cell_voltage'],
                   objective_scale=manifest['config']['objective_scale'],
                   cathode_max_speed_m_s=float(np.linalg.norm(velocity[channel], axis=1).max()),
                   cathode_max_water_concentration_mol_m3=float((ct[cathode]*water[cathode]).max()),
                   cathode_channel_max_water_concentration_mol_m3=float((ct[channel]*water[channel]).max()),
                   cathode_channel_min_oxygen_concentration_mol_m3=float((ct[channel]*oxygen[channel]).min()),
                   cathode_channel_max_liquid_concentration_mol_m3=float((saturation[channel]*manifest['config']['liquid_density']/.018).max()),
                   membrane_mean_transported_hydration=float(np.average(hydration[material == 4], weights=geometry['volumes'][material == 4])))
        # Preserve the older water names for report consumers, while making
        # their vapor-phase interpretation explicit for new diagnostics.
        row['cathode_max_vapor_concentration_per_gas_volume_mol_m3'] = row['cathode_max_water_concentration_mol_m3']
        row['cathode_channel_max_vapor_concentration_per_gas_volume_mol_m3'] = row['cathode_channel_max_water_concentration_mol_m3']
        row['regional_water_diagnostics'] = regional_water_diagnostics(material, geometry['volumes'],
            temperature, hydration, water, saturation, SimpleNamespace(**manifest['config']))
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
    all_pairs = design_comparisons(observations, references)
    pairwise_screens = pairwise_mesh_screens(observations, all_pairs)
    for variant, mesh in sorted({(x['variant'], x['mesh']) for x in observations}):
        subset = {x['design']: x for x in observations if (x['variant'], x['mesh']) == (variant, mesh)}
        if 'CFC' in subset and 'IGA' in subset:
            cfc, iga = subset['CFC'], subset['IGA']
            ratios = {key: iga[key]/cfc[key] for key in ('current_density_A_cm2', 'pressure_drop_Pa', 'objective', 'cathode_max_speed_m_s')}
            pair = next(x for x in all_pairs if (x['variant'], x['mesh'], x['left'], x['right']) == (variant, mesh, 'CFC', 'IGA'))
            comparisons.append(dict(variant=variant, mesh=mesh, IGA_over_CFC=ratios,
                expected_paper_directions_match=all(x is True for x in pair['expected_paper_directions_match'].values())
                    and ratios['cathode_max_speed_m_s'] > 1))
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
                           complete_CFC_GA_IGA_three_mesh_matrix=all((design, mesh) in default_cases for design in DESIGNS for mesh in MESHES),
                           pairwise_rankings=[x for x in pairwise_screens if x['variant'] == primary_variant],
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
                published_expected_direction_matches=next(x for x in all_pairs
                    if (x['variant'], x['mesh'], x['left'], x['right']) == (primary_variant, 'fine', 'CFC', 'IGA'))['expected_paper_directions_match'][key])
        changes = [r for r in refinement if r['variant'] == primary_variant and r['upper'] == 'fine']
        mesh_validation.update(rankings=ranking,
            refinement_screen_passed=all(abs(value) <= .02 for r in changes for value in r['relative_changes'].values()),
            ranking_resolution_screen_passed=all(r['same_sign_on_all_meshes'] and r['fine_difference_exceeds_combined_changes'] for r in ranking.values()),
            expected_published_ranking_screen_passed=all(r['published_expected_direction_matches'] is True for r in ranking.values()))
    report = dict(study=specification, observations=observations, cross_design_comparisons=comparisons,
                  pairwise_design_comparisons=all_pairs, pairwise_mesh_rankings=pairwise_screens,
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
        # The executable hash and build log identify the tested binary. Keep
        # portable source inputs rather than duplicating platform build caches.
        shutil.copytree(case/'solver', dest/'solver',
                        ignore=shutil.ignore_patterns('linux*', 'lnInclude', '*.o', '*.dep', '__pycache__'))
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
