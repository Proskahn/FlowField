#!/usr/bin/env python3
"""Audit qualified v11 controls and supplemental atom balances; never run CFD.

Example: .venv/bin/python benchmarks/P011/verification_logs/controls-v11/audit_controls.py
  --run-root runs/p011-mass-frame-v11-20261204 --output NEW_DIRECTORY --require-complete
Missing/running/failed cases are explicitly recorded and are never extracted.
"""
from __future__ import annotations

import argparse
from datetime import datetime,timezone
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import shutil

import flowfield
from flowfield.evaluation import CaseEvaluator
from flowfield.problems.level1_small_continuous.p011.evaluation import CASE

HERE=Path(__file__).resolve().parent
ROOT=next(p for p in HERE.parents if (p/'src/flowfield').is_dir())
SCREEN=1e-4
QUANTITIES=('current_density_A_cm2','pressure_drop_Pa','objective')
NUMERICAL=frozenset(('mesh','linear_solver','iterations','minimum_iterations','processes',
    'velocity_relaxation','scalar_relaxation','field_tolerance','balance_tolerance',
    'voltage_ramp_iterations','write_interval'))
LEGACY_FLAGS={'gas_velocity_frame':'molar_average','sensible_heat_model':'legacy_bulk',
              'momentum_mass_transfer_model':'zero_velocity'}
PAIRS=(('CFC-coarse-cold-warm','CFC-coarse-debug','warm-CFC-coarse','cold-warm'),
       ('IGA-coarse-cold-warm','IGA-coarse','warm-IGA-coarse','cold-warm'),
       ('CFC-medium-cold-warm','CFC-medium','warm-CFC-medium','cold-warm'),
       ('GA-coarse-cold-warm','GA-coarse-cold','warm-GA-coarse','cold-warm'),
       ('legacy-CFC-coarse-v10-v11','historical-v10-CFC-coarse','legacy-frame-CFC-coarse','legacy-bridge'))
REFERENCES=('warm-CFC-coarse','warm-CFC-medium','warm-CFC-fine',
            'warm-IGA-coarse','warm-IGA-medium','warm-IGA-fine',
            'warm-GA-coarse','warm-GA-medium','warm-GA-fine')


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def compare(recorded,audited,label):
    if isinstance(audited,dict):
        if not isinstance(recorded,dict) or set(recorded)!=set(audited):raise ValueError(label+': audit/result keys differ')
        for k,v in audited.items():compare(recorded[k],v,label+'.'+k)
    elif isinstance(audited,(int,float)) and not isinstance(audited,bool):
        if (isinstance(recorded,bool) or not isinstance(recorded,(int,float)) or not math.isfinite(recorded)
                or not math.isfinite(audited) or not math.isclose(recorded,audited,rel_tol=1e-10,abs_tol=1e-13)):
            raise ValueError(label+': audit/result number differs')
    elif recorded!=audited:raise ValueError(label+': audit/result value differs')


def safe_file(root,name):
    relative=Path(name)
    if relative.is_absolute() or '..' in relative.parts:raise ValueError('Unsafe inventory path')
    path=root/relative
    if path.is_symlink() or root not in path.resolve().parents:raise ValueError('Unsafe inventory file')
    return path


def inspect_case(root,label):
    folder=root/label
    candidates=([folder] if (folder/'case.json').is_file() else
                sorted(p.parent for p in folder.glob('P011-*/case.json')))
    if not candidates:return dict(label=label,status='missing',requested_directory=str(folder))
    if len(candidates)!=1:return dict(label=label,status='ambiguous',case_directories=[str(p) for p in candidates])
    case=candidates[0];result=case/'result.json'
    if not result.is_file():return dict(label=label,status='pending',case_directory=str(case))
    try:recorded=json.loads(result.read_text())
    except json.JSONDecodeError:return dict(label=label,status='pending_result_write',case_directory=str(case))
    if recorded.get('status')!='ok':return dict(label=label,status='unqualified',recorded_status=recorded.get('status'),case_directory=str(case))
    return dict(label=label,status='ready',case_directory=str(case))


def record_from_result(label,manifest,result,case=None):
    return dict(label=label,status='audited',case_directory=str(case) if case else None,
        model_revision=manifest['model_revision'],config=manifest['config'],config_sha256=manifest['config_sha256'],
        design_geometry=manifest['design_geometry'],cells=manifest['cells'],input_sha256=manifest['input_sha256'],
        solver_binary_sha256=result['solver_binary_sha256'],initialization=manifest.get('initialization'),
        quantities={k:result['objective'] if k=='objective' else result['metrics'][k] for k in QUANTITIES})


def audit_current(state):
    if state['status']!='ready':return state,None,None
    case=Path(state['case_directory']);manifest=json.loads((case/'case.json').read_text())
    recorded=json.loads((case/'result.json').read_text())
    audited=CaseEvaluator(CASE).extract_results(case)
    if recorded.get('paper_validated') is not False:raise ValueError(state['label']+': unsupported paper-validation claim')
    for key in ('model_revision','config','config_sha256','design_geometry','cells','input_sha256'):
        if recorded[key]!=manifest[key]:raise ValueError(state['label']+': manifest/result mismatch')
    for key in ('objective','objectives','metrics'):compare(recorded[key],audited[key],state['label']+'.'+key)
    if sha(case/'bin/flowfieldP011Foam')!=recorded['solver_binary_sha256']:raise ValueError('Solver binary changed')
    for name,digest in manifest['input_sha256'].items():
        if sha(safe_file(case,name))!=digest:raise ValueError('Case input changed: '+name)
    row=record_from_result(state['label'],manifest,recorded,case)
    row.update(numerical_audit_passed=True,independent_check_count=len(audited['metrics']['checks']),
        maximum_check=max(audited['metrics']['checks'].values()),
        manifest_sha256=sha(case/'case.json'),result_sha256=sha(case/'result.json'))
    return row,audited,manifest


def historical_result(archive):
    archive=archive.resolve();inventory_path=archive/'inventory.json';inventory=json.loads(inventory_path.read_text())
    for name,digest in inventory.items():
        if sha(safe_file(archive,name))!=digest:raise ValueError('Historical archive changed: '+name)
    report=json.loads((archive/'report.json').read_text())
    rows=[r for r in report['observations'] if r['design']=='CFC' and r['mesh']=='coarse']
    if len(rows)!=1 or rows[0].get('numerical_audit_passed') is not True:raise ValueError('No unique qualified historical CFC coarse record')
    row=rows[0];label=row['label']
    if Path(label).name!=label:raise ValueError('Unsafe historical label')
    folder=archive/label;manifest=json.loads((folder/'case.json').read_text());result=json.loads((folder/'result.json').read_text())
    independent=json.loads((folder/'independent-audit.json').read_text())
    if result.get('status')!='ok' or manifest['model_revision']!='tapered-pemfc-two-phase-v10':raise ValueError('Historical result is not qualified v10')
    for key in ('objective','objectives','metrics'):compare(result[key],independent[key],'historical.'+key)
    if row['solver_binary_sha256']!=result['solver_binary_sha256']:raise ValueError('Historical binary provenance differs')
    record=record_from_result('historical-v10-CFC-coarse',manifest,result,Path(row['case_directory']))
    record.update(historical_record_only=True,numerical_audit_passed=True,
        historical_archive=str(archive),historical_inventory_sha256=sha(inventory_path),
        historical_result_sha256=sha(folder/'result.json'),historical_independent_audit_sha256=sha(folder/'independent-audit.json'),
        historical_final_field_sha256=row['final_field_sha256'])
    return record,dict(archive=archive,folder=folder,report=report,inventory=inventory)


def pair_comparison(label,baseline,candidate,kind):
    if baseline['status']!='audited' or candidate['status']!='audited':
        return dict(label=label,kind=kind,status='incomplete',baseline=baseline['label'],candidate=candidate['label'],
                    baseline_status=baseline['status'],candidate_status=candidate['status'],screen_passed=False)
    b,c=baseline['config'],candidate['config']
    differences={k:dict(baseline=b.get(k),candidate=c.get(k)) for k in b.keys()|c.keys() if b.get(k)!=c.get(k)}
    physical=set(differences)-NUMERICAL
    flags_match=all(b.get(k,old)==old and c.get(k,old)==old for k,old in LEGACY_FLAGS.items())
    if kind=='legacy-bridge' and flags_match:physical-=LEGACY_FLAGS.keys()
    same_design=baseline['design_geometry']==candidate['design_geometry']
    mesh_names=['constant/polyMesh/'+n for n in ('points','faces','owner','neighbour','boundary')]+['0/material']
    mesh_evidence={name:dict(baseline=baseline['input_sha256'].get(name),candidate=candidate['input_sha256'].get(name)) for name in mesh_names}
    mesh_equal=all(v['baseline'] is not None and v['baseline']==v['candidate'] for v in mesh_evidence.values())
    bs={k:v for k,v in baseline['input_sha256'].items() if k.startswith('solver/')}
    cs={k:v for k,v in candidate['input_sha256'].items() if k.startswith('solver/')}
    solver_differences={k:dict(baseline=bs.get(k),candidate=cs.get(k)) for k in bs.keys()|cs.keys() if bs.get(k)!=cs.get(k)}
    protocol_ok=(not baseline['initialization'] and bool(candidate['initialization'])) if kind=='cold-warm' else flags_match
    metadata_ok=(not physical and same_design and mesh_equal and protocol_ok and
                 (not solver_differences if kind=='cold-warm' else True))
    changes={k:candidate['quantities'][k]/baseline['quantities'][k]-1 for k in QUANTITIES}
    numeric_pass=all(math.isfinite(v) and abs(v)<=SCREEN for v in changes.values())
    return dict(label=label,kind=kind,status='compared',baseline=baseline['label'],candidate=candidate['label'],
        baseline_quantities=baseline['quantities'],candidate_quantities=candidate['quantities'],relative_changes=changes,
        relative_screen=SCREEN,numerical_screen_passed=numeric_pass,comparison_metadata_qualified=metadata_ok,
        screen_passed=metadata_ok and numeric_pass,exact_config_differences=differences,
        unexpected_physical_config_differences=sorted(physical),same_design=same_design,mesh_byte_equal=mesh_equal,
        mesh_sha256=mesh_evidence,solver_sources_byte_equal=not solver_differences,solver_source_differences=solver_differences,
        baseline_solver_sha256=bs,candidate_solver_sha256=cs,
        solver_binaries_byte_equal=baseline['solver_binary_sha256']==candidate['solver_binary_sha256'],
        baseline_model_revision=baseline['model_revision'],candidate_model_revision=candidate['model_revision'],
        baseline_initialization=baseline['initialization'],candidate_initialization=candidate['initialization'],
        scope='Current, port pressure and scalar objective only at this mesh and these declared configurations; not all-field agreement, mesh independence, or paper validation.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--historical-archive',type=Path,default=ROOT/'benchmarks/P011/verification_logs/default-v10')
    parser.add_argument('--reference-case',action='append',default=[],help='Additional reference directory label, e.g. warm-GA-fine')
    parser.add_argument('--require-complete',action='store_true',help='Return2 after preserving a report with missing/unqualified requested cases')
    args=parser.parse_args();run_root=args.run_root.resolve();output=args.output.resolve()
    if output.exists():parser.error('Choose a new output directory; archived evidence is never overwritten')
    reference_labels=list(dict.fromkeys((*REFERENCES,*args.reference_case)))
    labels=list(dict.fromkeys([v for _,b,c,_ in PAIRS for v in (b,c) if not v.startswith('historical-')]+reference_labels))
    atom_spec=importlib.util.spec_from_file_location('p011_controls_atoms',HERE/'audit_saved_elements.py')
    atoms=importlib.util.module_from_spec(atom_spec);atom_spec.loader.exec_module(atoms)
    records={};qualified={};atom_reports={}
    for label in labels:
        if Path(label).name!=label:parser.error('Reference labels must be simple directory names')
        state=inspect_case(run_root,label)
        try:row,audited,manifest=audit_current(state)
        except Exception as error:
            records[label]=dict(state,status='audit_failed',error=type(error).__name__+': '+str(error));continue
        records[label]=row
        if audited is not None:
            qualified[label]=(Path(row['case_directory']),audited,manifest)
            atom_reports[label]=atoms.audit(Path(row['case_directory']))
    historical,historic=historical_result(args.historical_archive);records[historical['label']]=historical
    comparisons=[pair_comparison(label,records[b],records[c],kind) for label,b,c,kind in PAIRS]
    missing=[label for label,row in records.items() if row['status']!='audited']
    atoms_pass=bool(atom_reports) and all(r['all_local_flux_defects_within_configured_balance_tolerance'] for r in atom_reports.values())
    complete=not missing;all_controls=all(r['screen_passed'] for r in comparisons)
    report=dict(created_utc=datetime.now(timezone.utc).isoformat(),run_root=str(run_root),
        requested_reference_labels=reference_labels,case_records=records,comparisons=comparisons,
        missing_or_unqualified=missing,complete=complete,all_control_screens_passed=all_controls,
        all_completed_atom_audits_passed=atoms_pass,all_requested_audits_passed=complete and all_controls and atoms_pass,
        atom_audits=atom_reports,atom_audit_source_sha256=sha(HERE/'audit_saved_elements.py'),
        relative_screen=SCREEN,calibration_performed=False,paper_validated=False,
        scope='Numerical controls for initialization and the explicit legacy bridge. The1e-4 engineering screen is not experimental uncertainty; no all-field or mesh-independence claim.')
    output.mkdir(parents=True)
    for label,(case,audited,manifest) in qualified.items():
        dest=output/label;dest.mkdir()
        for name in ('case.json','design.json','result.json','log.flowfieldP011Foam','log.wmake','log.checkMesh'):
            if (case/name).is_file():shutil.copy2(case/name,dest/name)
        shutil.copytree(case/'postProcessing/p011',dest/'postProcessing');shutil.copytree(case/'solver',dest/'solver')
        (dest/'independent-audit.json').write_text(json.dumps(audited,indent=2,allow_nan=False)+'\n')
        (dest/'elemental-audit.json').write_text(json.dumps(atom_reports[label],indent=2,allow_nan=False)+'\n')
    shutil.copytree(historic['folder'],output/'historical-v10-CFC-coarse')
    shutil.copy2(historic['archive']/'inventory.json',output/'historical-v10-inventory.json')
    shutil.copy2(historic['archive']/'report.json',output/'historical-v10-report.json')
    shutil.copytree(Path(flowfield.__file__).resolve().parent,output/'python-source/flowfield',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    for name in ('audit_controls.py','audit_saved_elements.py'):shutil.copy2(HERE/name,output/name)
    (output/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    inventory={str(p.relative_to(output)):sha(p) for p in sorted(output.rglob('*')) if p.is_file()}
    (output/'inventory.json').write_text(json.dumps(inventory,indent=2)+'\n')
    print(json.dumps(dict(output=str(output),complete=complete,missing_or_unqualified=missing,
        all_control_screens_passed=all_controls,all_completed_atom_audits_passed=atoms_pass),indent=2))
    return 2 if args.require_complete and not complete else 1 if complete and not report['all_requested_audits_passed'] else 0


if __name__=='__main__':raise SystemExit(main())
