"""Read-only saved-field concentration-parameter regression evidence (no CFD)."""
import ast
import csv
import hashlib
import json
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

from flowfield.problems.level1_small_continuous.p011.config import CONCENTRATION_FIELDS, TaperedConfig
from flowfield.problems.level1_small_continuous.p011.metrics import saved_audit

ROOT = Path('/Users/zhuang/FlowField')
OUT = Path('/private/tmp/p011-references/concentration-audit.json')
CASES = [
    ROOT/'runs/p011-kinetics-investigation-20261204/v6-legacy-baseline/P011-2a2033cbdd4a4ffc9b22270483c196aa',
    ROOT/'runs/p011-kinetics-investigation-20261204/v6-cathode-reduction-1/P011-6ba9e85e910e433bac9e984fae883a65',
]

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def digest(metrics, config):
    return {
        'power_density_mW_cm2': config.cell_voltage*metrics['current_cathode_A']/40e-6*.1,
        'current_cathode_A': metrics['current_cathode_A'],
        'current_anode_A': metrics['current_anode_A'],
        'butler_volmer_discrepancy': metrics['checks']['butler_volmer'],
        'maximum_saved_field_discrepancy': max(metrics['checks'].values()),
        'checks': metrics['checks'],
    }

source_paths = [
    ROOT/'src/flowfield/problems/level1_small_continuous/p011'/name
    for name in ('config.py','kinetics.py','metrics.py','geometry.py','case.py','solver/Charge.H')
] + [ROOT/'src/flowfield/problems/level4_high_dimensional_topology/p007/metrics.py']
result = {
    'created_utc': datetime.now(timezone.utc).isoformat(),
    'scope': 'Read-only re-audit of archived converged fields; no CFD rerun or case mutation. Checks establish numerical consistency, not paper validation.',
    'butler_volmer_discrepancy_definition': 'sum_over_cells(volume*abs(predicted_iVol-saved_iVol))/max(saved_cathode_current_A,1e-10), dimensionless',
    'audit_source_sha256': {str(p):sha(p) for p in source_paths},
    'script_path': str(Path(__file__)),
    'script_sha256': sha(Path(__file__)),
    'cases': [],
    'negative_controls': [],
}
for case in CASES:
    manifest = json.loads((case/'case.json').read_text())
    old_values = {k:v for k,v in manifest['config'].items() if k not in CONCENTRATION_FIELDS}
    old_config = SimpleNamespace(**old_values)
    canonical = TaperedConfig(**old_values)
    with (case/'postProcessing/p011/history.csv').open() as stream:
        last = [{k:float(v) for k,v in row.items()} for row in csv.DictReader(stream)][-1]
    latest = case/str(int(last['iteration']))
    old_audit = saved_audit(case,old_config,last,latest)
    new_audit = saved_audit(case,canonical,last,latest)
    assert old_audit == new_audit
    evidence_paths = [case/'case.json',case/'design.json',case/'postProcessing/p011/history.csv']
    evidence_paths += sorted(p for p in latest.iterdir() if p.is_file())
    evidence_paths += sorted(p for p in (case/'constant/polyMesh').iterdir() if p.is_file())
    result['cases'].append({
        'case_path': str(case),
        'latest_time_directory': str(latest),
        'model_revision': manifest['model_revision'],
        'archived_config_sha256': manifest['config_sha256'],
        'archived_input_sha256': manifest['input_sha256'],
        'evidence_sha256': {str(p.relative_to(case)):sha(p) for p in evidence_paths},
        'historical_config_omitted_fields': list(CONCENTRATION_FIELDS),
        'canonical_resolved_values': {k:getattr(canonical,k) for k in CONCENTRATION_FIELDS},
        'all_audit_outputs_identical': old_audit == new_audit,
        'historical_config_audit': digest(old_audit,old_config),
        'canonical_config_audit': digest(new_audit,canonical),
    })
    print(case.name, result['cases'][-1]['canonical_config_audit']['power_density_mW_cm2'], flush=True)
    if case == CASES[0]:
        for field in CONCENTRATION_FIELDS:
            value = 81.76 if 'reference_concentration' in field else .5
            altered = replace(canonical,**{field:value})
            try:
                saved_audit(case,altered,last,latest)
            except ValueError as error:
                prefix = 'P011 saved-field verification failed: '
                assert str(error).startswith(prefix), str(error)
                discrepancies = ast.literal_eval(str(error)[len(prefix):])
                assert set(discrepancies) == {'butler_volmer'}, discrepancies
                control = {
                    'case_path': str(case),
                    'changed_parameter': field,
                    'original_value': getattr(canonical,field),
                    'audit_only_value': value,
                    'saved_fields_modified': False,
                    'rejected': True,
                    'acceptance_threshold': canonical.balance_tolerance,
                    'butler_volmer_discrepancy': discrepancies['butler_volmer'],
                    'exception': str(error),
                }
                result['negative_controls'].append(control)
                print(field, discrepancies['butler_volmer'], flush=True)
            else:
                raise AssertionError(f'Negative control accepted: {field}')
OUT.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
print(OUT, flush=True)
