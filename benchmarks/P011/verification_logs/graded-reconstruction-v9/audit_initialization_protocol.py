#!/usr/bin/env python3
"""Supplement the immutable graded study with verified initialization provenance."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path('/Users/zhuang/FlowField')
ARCHIVE = ROOT/'benchmarks/P011/verification_logs/graded-reconstruction-v9'
INITIALIZER_ARCHIVE = ROOT/'benchmarks/P011/verification_logs/warm-start-initializer-v9'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    report = json.loads((ARCHIVE/'report.json').read_text())
    canonical = ROOT/'benchmarks/P011/graded-reconstruction-validation.json'
    assert sha(canonical) == sha(ARCHIVE/'report.json')
    output = ARCHIVE/'initialization-protocol-audit.json'
    if output.exists():
        raise ValueError('Refusing to overwrite existing protocol evidence')
    original_inventory = json.loads((ARCHIVE/'inventory.json').read_text())
    for name, digest in original_inventory.items():
        assert sha(ARCHIVE/name) == digest, name
    observations = []
    for row in report['observations']:
        case = Path(row['case_directory'])
        manifest = json.loads((case/'case.json').read_text())
        result = json.loads((case/'result.json').read_text())
        assert result['status'] == 'ok'
        assert row['numerical_audit_passed'] is True
        assert sha(case/'bin/flowfieldP011Foam') == row['solver_binary_sha256'] == result['solver_binary_sha256']
        for name, digest in manifest['input_sha256'].items():
            assert sha(case/name) == digest, name
        for name, digest in row['final_field_sha256'].items():
            assert sha(case/name) == digest, name
        init = manifest.get('initialization')
        assert row['initialization'] == init
        observation = dict(label=row['label'], case_directory=str(case),
            target_manifest_sha256=sha(case/'case.json'),
            target_result_sha256=sha(case/'result.json'),
            target_binary_sha256=sha(case/'bin/flowfieldP011Foam'),
            target_all_input_and_final_field_hashes_verified=True,
            full_independent_saved_field_audit_passed=True,
            voltage_ramp_iterations=manifest['config']['voltage_ramp_iterations'])
        if row['variant'] == 'graded-warm':
            assert init and manifest['config']['voltage_ramp_iterations'] == 1
            archived_manifest=INITIALIZER_ARCHIVE/row['label']/'case.json'
            assert sha(archived_manifest) == sha(case/'case.json')
            source = Path(init['source_case'])
            for group in ('source_input_sha256', 'source_saved_sha256'):
                for name, digest in init[group].items():
                    assert sha(source/name) == digest, name
            for name, digest in init['target_initial_sha256'].items():
                assert sha(case/name) == digest, name
            assert sha(case/'0/material') == init['target_material_sha256']
            assert sha(source/'bin/flowfieldP011Foam') == init['source_solver_binary_sha256']
            assert sha(INITIALIZER_ARCHIVE/'source/initialize_p011_from_case.py') == init['initializer_sha256']
            assert init['boundaries_preserved'] is True
            assert init['requires_full_new_CFD_qualification'] is True
            observation.update(initialization=init, source_and_target_initial_hashes_verified=True,
                preserved_prelaunch_manifest_sha256=sha(archived_manifest))
        else:
            assert row['variant'] == 'graded-cold' and init is None
            assert manifest['config']['voltage_ramp_iterations'] == 80
            observation['initialization'] = 'Fresh generated fields; standard ramp80'
        observations.append(observation)
    assert len(observations) == 9
    assert sum(o['voltage_ramp_iterations'] == 1 for o in observations) == 7
    paired = []
    for design in ('CFC', 'IGA'):
        path = INITIALIZER_ARCHIVE/f'comparison-{design}-coarse/comparison.json'
        data = json.loads(path.read_text())
        assert data['full_independent_extraction_passed'] is True
        assert data['current_and_pressure_relative_agreement_within_1e_4'] is True
        paired.append(dict(design=design, mesh='coarse', evidence=str(path), sha256=sha(path),
            complete_independent_extraction_passed=True,
            current_and_pressure_relative_agreement_within_1e_4=True))
    data = dict(created_utc=datetime.now(timezone.utc).isoformat(),
        study_report_sha256=sha(ARCHIVE/'report.json'),
        original_validator_inventory_verified=True,
        warm_cases=7, cold_cases=2, all_hashes_verified=True,
        model_revision='tapered-pemfc-two-phase-v9-graded-probe',
        physical_parameters='Unchanged v9; diagnostics do not calibrate physical parameters.',
        warm_protocol='Verified converged v9 fields, same-material z interpolation, target boundaries unchanged, ramp1; every destination independently re-converged and audited.',
        cold_protocol='Fresh generated fields, production ramp80.',
        qualification_scope='Cold/warm fixed-point consistency is demonstrated only for CFC/IGA coarse current and pressure. It is not proof of paper agreement or mesh independence of every field.',
        membrane_control_scope='Separate uniform-PEM control is excluded from this nine-case study: it uses a distinct model revision and geometry parser. Its transported mean membrane hydration changes 3.7592%, despite sub-0.1% current/pressure changes.',
        cases=observations, paired_cold_warm_checks=paired)
    output.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
    shutil.copy2(Path(__file__), ARCHIVE/'audit_initialization_protocol.py')
    lines = [
        'P011 graded anode catalyst-layer mesh reconstruction study',
        '',
        'This archive is a numerical study of an isolated v9 mesh variant, not a claim of paper replication.',
        'The anode catalyst cells grade toward the membrane by a fixed end-to-end ratio of 8.',
        'The membrane uses symmetric ratio-8 grading and 3/5/7 cells on coarse/medium/fine meshes.',
        'Physical parameters remain fixed. The warm protocol changes only voltage ramp iterations from 80 to 1.',
        'Seven cases use verified same-material interpolation from converged original-v9 fields.',
        'Two cold coarse controls independently test CFC/IGA fixed-point consistency.',
        'All nine cases completed full new convergence and independent saved-field audits.',
        '',
        'The canonical report matches report.json byte-for-byte:',
        str(canonical),
        '',
        'Declared gates (reported as obtained, without forcing a pass):',
        json.dumps(report['default_mesh_validation'], indent=2),
        '',
        'Current and pressure comparisons at 0.4 V:',
        'label | current A/cm2 | pressure Pa | current reference error | pressure reference error',
    ]
    for row in report['observations']:
        c=row['published_comparison']
        lines.append(f"{row['label']} | {row['current_density_A_cm2']:.9g} | {row['pressure_drop_Pa']:.9g} | "
                     f"{c['current_density_A_cm2']['relative_error']:+.3%} | {c['pressure_drop_Pa']['relative_error']:+.3%}")
    lines.extend([
        '',
        'The 2% refinement and 5% paper-comparison screens are engineering thresholds, not rigorous error or experimental-uncertainty bounds.',
        'The three-mesh design-ranking gate covers CFC and IGA. GA has only a medium holdout, so its ranking is not independently mesh resolved.',
        'Coarse cold/warm current and pressure agree within 1e-4 relative for both CFC and IGA.',
        'The separate nine-uniform-cell membrane control is not included: it uses a distinct parser/revision. Its mean transported membrane hydration shifts 3.7592%, despite sub-0.1% current/pressure changes.',
        'The figures show the six warm CFC/IGA mesh cases. They exclude cold controls and the single GA holdout; those remain in the full report.',
        'Spatial water comparisons retain the source phase ambiguity; no vapor/liquid equivalence is asserted.',
        '',
        'Independent validation command:',
        'PYTHONPATH=/private/tmp/p011-graded-model-snapshot/src .venv/bin/python scripts/validate_p011_reconstruction.py --study benchmarks/P011/graded-reconstruction-study.json --archive benchmarks/P011/verification_logs/graded-reconstruction-v9',
        'The actual imported Python source, frozen configs, case metadata, source/field/binary hashes, solver sources, logs and independent extraction results are preserved here.',
        'Saved fields stay in their recorded case directories; their SHA256 values are preserved and verified.',
        'No calibration, production source edit, or CFD launch was performed by this archival audit.',
    ])
    (ARCHIVE/'README.txt').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(output=str(output), cases=len(observations), all_hashes_verified=True), indent=2))


if __name__ == '__main__':
    main()
