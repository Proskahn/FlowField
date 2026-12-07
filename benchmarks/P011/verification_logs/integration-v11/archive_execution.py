#!/usr/bin/env python3
"""Archive completed P011 v11 execution evidence without copying field arrays.

--discover is read-only and can be used while cases are still running. Archive
creation requires all 19 declared cases to be successful and the queue summary
to exist. No CFD, case writes or existing archive overwrites are performed.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil

REPO = Path(__file__).resolve().parents[4]
EXCLUDED = {'phase-1000-CFC-coarse':'failed_startup', 'CFC-fine':'intentional_stop', 'IGA-fine':'intentional_stop',
            'sorption-100-CFC-coarse':'intentional_stop'}


def read(path):return json.loads(Path(path).read_text())
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def require(condition, message):
    if not condition:raise ValueError(message)


def resolve(directory):
    directory=Path(directory).resolve()
    files=([directory/'case.json'] if (directory/'case.json').is_file() else [])+sorted(directory.glob('P011-*/case.json'))
    require(len(files)==1, str(directory)+': expected exactly one direct or child case')
    return files[0].parent


def discover(run_root, repo):
    """Only inspect study, manifests, final status and results; no field reads."""
    run_root=Path(run_root).resolve();study=read(run_root/'study.json');rows=[]
    labels=[x['label'] for x in study['cases']]
    require(len(labels)==19 and len(set(labels))==19 and all(Path(x).name==x and x not in ('.','..') for x in labels),
            'Study must declare 19 unique simple case labels')
    for item in study['cases']:
        row=dict(label=item['label'],declared_directory=item['directory'],complete=False)
        try:
            case=resolve(repo/item['directory']);row['source_case']=str(case)
            result_path=case/'result.json';status_path=case/'postProcessing/p011/status.json'
            result=read(result_path) if result_path.exists() else {}
            status=read(status_path) if status_path.exists() else {}
            row.update(result_status=result.get('status','missing'),converged=status.get('converged',False),
                       iteration=status.get('iteration'),complete=result.get('status')=='ok' and status.get('converged') is True)
        except (ValueError,FileNotFoundError,json.JSONDecodeError) as error:row['error']=str(error)
        rows.append(row)
    exclusions={Path(x['directory']).name:x for x in study['excluded_trials']}
    require(len(study['excluded_trials'])==4 and set(exclusions)==set(EXCLUDED), 'Expected one failed startup and three intentionally stopped trials')
    return dict(run_root=str(run_root),study_path=str(run_root/'study.json'),declared_cases=rows,
                complete=sum(x['complete'] for x in rows)==19,completed_case_count=sum(x['complete'] for x in rows),
                queue_summary_present=(run_root/'queue-summary.json').is_file(),excluded_trials=study['excluded_trials'])


def file_record(path):
    path=Path(path).resolve();stat=path.stat()
    return dict(source_path=str(path),sha256=sha(path),bytes=stat.st_size,
                source_mtime_ns=stat.st_mtime_ns,source_mtime_utc=datetime.fromtimestamp(stat.st_mtime,timezone.utc).isoformat())


def saved_large_files(case, iteration=None):
    """Return hashes/source paths only; never copy numeric time fields or binary."""
    case=Path(case)
    folders=[case/str(iteration)] if iteration is not None else sorted(
        (p for p in case.iterdir() if p.is_dir() and p.name.replace('.','',1).isdigit() and float(p.name)>0),
        key=lambda p:float(p.name))
    files=[p for folder in folders for p in sorted(folder.rglob('*')) if p.is_file()]
    if (case/'bin/flowfieldP011Foam').is_file():files.append(case/'bin/flowfieldP011Foam')
    return {str(p.relative_to(case)):file_record(p) for p in files}


def superseded_stop(study, resources, repo):
    """Match one declared old trial to its documented replacement, by path."""
    label='sorption-100-CFC-coarse'
    old=[x for x in study['excluded_trials'] if Path(x['directory']).name==label]
    new=[x for x in study['cases'] if x['label']==label]
    require(len(old)==len(new)==1,'Missing unique superseded sorption declaration')
    require('intentionally stopped' in old[0]['reason'].lower(),'Superseded trial must be intentionally stopped')
    old_dir=(repo/old[0]['directory']).resolve();new_dir=(repo/new[0]['directory']).resolve()
    require(old_dir!=new_dir and new_dir.name=='sorption-100-long-CFC-coarse','Sorption replacement directory differs')
    events=[x for x in resources if x.get('action')=='intentional_stop_superseded_trial' and x.get('case')==label]
    require(len(events)==1,'Missing unique superseded-trial resource event')
    event=events[0]
    require((repo/event['directory']).resolve()==old_dir and
            (repo/event['replacement_directory']).resolve()==new_dir,
            'Superseded resource event does not match exact original/replacement directories')
    require(bool(event.get('utc')) and bool(event.get('reason')),'Superseded resource timestamp/reason missing')
    return dict(case=label,original_case=str(resolve(old_dir)),replacement_case=str(resolve(new_dir)),resource_event=event)


def validate_queue(queue, study, resources, repo):
    """Only the exact documented superseded sorption entry may be unsuccessful."""
    require(queue['local_cpu_only'] is True and queue['actual_benchmarks_launched'] is False,
            'Unexpected queue execution protocol')
    starts=[x for x in queue['events'] if x['action']=='started']
    terminal=[x for x in queue['events'] if x['action']=='completed']
    start_by_name={x['case']:x for x in starts};end_by_name={x['case']:x for x in terminal}
    require(terminal and len(start_by_name)==len(starts) and len(end_by_name)==len(terminal)
            and start_by_name.keys()==end_by_name.keys(),'Queue has duplicate or unmatched starts/completions')
    declared={x['label']:x for x in study['cases']};superseded=superseded_stop(study,resources,repo);accepted=[]
    for label,end in end_by_name.items():
        command=start_by_name[label]['command']
        require(command.count('--case')==1 and command.index('--case')+1<len(command),'Queue case command is ambiguous')
        original=(repo/command[command.index('--case')+1]).resolve()
        require(label in declared,'Queue case not in the declared study')
        if end.get('status')=='ok' and end.get('exit_code')==0:
            require(original==resolve(repo/declared[label]['directory']),label+': successful queue entry points to a different case')
            continue
        require(label==superseded['case'] and str(original)==superseded['original_case'],
                label+': unsuccessful queue entry is not the documented superseded original')
        accepted.append(dict(**superseded,queue_started=start_by_name[label],queue_completed=end))
    require(len(accepted)==1,'Expected exactly one intentionally stopped superseded queue entry')
    return accepted


def archive(run_root, repo, output):
    run_root=Path(run_root).resolve();repo=Path(repo).resolve();output=Path(output).resolve()
    require(not output.exists(), 'Choose a new archive directory; existing evidence is immutable')
    require(not output.is_relative_to(run_root), 'Archive output must be outside the existing run tree')
    state=discover(run_root,repo)
    require(state['complete'], 'All 19 declared cases must be completed successfully before archival')
    require(state['queue_summary_present'], 'Queue summary is not yet present')
    study=read(run_root/'study.json');queue=read(run_root/'queue-summary.json')
    resources=[json.loads(line) for line in (run_root/'resource-scheduling.jsonl').read_text().splitlines() if line.strip()]
    accepted_queue_exclusions=validate_queue(queue,study,resources,repo)
    files={};generated={};case_records=[];excluded_records=[]
    def add(source,destination):
        source=Path(source).resolve();require(source.is_file(),'Missing execution evidence: '+str(source))
        require(destination not in files,'Duplicate archive path: '+destination)
        files[destination]=file_record(source)
    # All top-level execution text is retained verbatim, including outer logs,
    # initialization notes, migration protocol and resource scheduling changes.
    for source in sorted(run_root.iterdir()):
        if source.is_file() and source.suffix in ('.json','.jsonl','.log','.py'):
            add(source,'run-root/'+source.name)
    for variant,record in study['configurations'].items():
        source=repo/record['path'];require(sha(source)==record['sha256'],variant+': frozen config changed')
        add(source,'configurations/'+variant+'.json')
    for row in state['declared_cases']:
        case=Path(row['source_case']);manifest=read(case/'case.json');result=read(case/'result.json')
        require(manifest['model_revision']=='tapered-pemfc-two-phase-v11','Wrong model revision')
        for key in ('config','config_sha256','input_sha256','initialization'):
            require(manifest.get(key)==result.get(key),row['label']+': result/manifest provenance mismatch')
        label=row['label'];add(case/'case.json','declared/'+label+'/case.json')
        add(case/'postProcessing/p011/status.json','declared/'+label+'/status.json')
        initialization=manifest.get('initialization')
        if initialization is not None:generated['declared/'+label+'/initialization.json']=initialization
        large=saved_large_files(case,row['iteration'])
        require(large.get('bin/flowfieldP011Foam',{}).get('sha256')==result['solver_binary_sha256'],label+': solver binary changed')
        generated['declared/'+label+'/field-and-binary-hashes.json']=large
        case_records.append(dict(**row,initialization_present=initialization is not None,
            result=file_record(case/'result.json'),input_sha256=manifest['input_sha256'],
            copied_manifest='declared/'+label+'/case.json',large_files_copied=False))
    for item in study['excluded_trials']:
        label=Path(item['directory']).name;case=resolve(repo/item['directory']);manifest=read(case/'case.json')
        classification=EXCLUDED[label]
        if label=='sorption-100-CFC-coarse':
            superseded_stop(study,resources,repo)
        elif classification=='intentional_stop':
            require(any(x.get('action')=='intentional_stop_cold_trial' and x.get('case')==label for x in resources),
                    label+': missing intentional-stop resource event')
        else:require('failed' in item['reason'].lower(),'Failed startup reason must remain explicit')
        selected=[case/n for n in ('case.json','design.json','result.json','.execution-started') if (case/n).is_file()]
        selected+=sorted(p for p in case.glob('log.*') if p.is_file())
        selected+=sorted(p for p in (case/'postProcessing').rglob('*') if p.is_file())
        for source in selected:add(source,'excluded/'+label+'/'+str(source.relative_to(case)))
        actual={}
        for name,expected in manifest['input_sha256'].items():
            source=(case/name).resolve();require(source.is_relative_to(case),'Unsafe case input path')
            actual[name]=dict(declared_sha256=expected,observed=file_record(source) if source.is_file() else None)
            actual[name]['matches_declared']=actual[name]['observed'] is not None and actual[name]['observed']['sha256']==expected
        generated['excluded/'+label+'/input-hashes.json']=actual
        generated['excluded/'+label+'/field-and-binary-hashes.json']=saved_large_files(case)
        result=read(case/'result.json') if (case/'result.json').is_file() else {}
        excluded_records.append(dict(**item,label=label,classification=classification,source_case=str(case),
            runtime_result_status=result.get('status','missing'),runtime_error=result.get('error'),
            used_as_qualified_result=False,large_files_copied=False,
            interpretation=('The runner may serialize an operator-initiated stop as failed. Resource events establish deliberate exclusion; it is not asserted to be a converged or numerically failed result.'
                            if classification=='intentional_stop' else 'Failed physical-bound startup; replaced by a separately declared slower-update sensitivity case.')))
    report=dict(created_utc=datetime.now(timezone.utc).isoformat(),run_root=str(run_root),complete=True,
        declared_case_count=19,declared_cases=case_records,excluded_trials=excluded_records,
        accepted_queue_exclusions=accepted_queue_exclusions,
        source_files=files,copied_large_fields_or_binaries=False,cfd_launched=False,case_files_modified=False,
        numerical_validation_claim='Execution records only; coupled, pressure and control archives supply independent numerical qualification.',
        timestamps='Copied files retain source mtime through copy2; original nanosecond mtime and source paths are recorded. Manifest initialization timestamps/protocols and queue/resource timestamps remain verbatim.')
    add(Path(__file__),'archive_execution.py')
    # The complete report and source hash plan exist before exclusive creation.
    # Source changes during copying are refused; no existing data is replaced.
    output.mkdir(parents=True,exist_ok=False)
    for destination,record in files.items():
        target=output/destination;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(record['source_path'],target)
        require(sha(target)==record['sha256'] and sha(record['source_path'])==record['sha256'],
                'Source changed during archival: '+record['source_path'])
    for destination,value in generated.items():
        target=output/destination;target.parent.mkdir(parents=True,exist_ok=True)
        target.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    (output/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    (output/'README.txt').write_text('''P011 v11 completed execution evidence\n\nExactly19 declared successful coupled cases are recorded. This archive preserves\nexecution/provenance only; independent numerical and paper comparisons belong\nto the coupled, controls, pressure and final-summary archives.\n\nFour excluded trials are retained separately. phase-1000-CFC-coarse failed a\nphysical field bound during startup. CFC-fine and IGA-fine were intentionally\nstopped after the initialization protocol was qualified and replaced by new\nwarm cases. Their generic runner result may say failed; that does not change\nthe documented operator-stop classification. None is a qualified computed\nresult, and none is counted among the19 successful declared cases. The original
sorption-100-CFC-coarse was intentionally stopped after identifying an insufficient
iteration ceiling, then replaced by sorption-100-long-CFC-coarse. Its queue failure
is accepted only with the exact original path and resource replacement event.\n\nFull excluded logs, manifests, any results, available history/status and expected/\nobserved input hashes are retained. The source paths, SHA256 and original mtime\nare recorded. Exact study/configs, protocol, queue driver/events/log/summary,\nresource events and initialization notes are preserved. Numeric saved fields\nand solver binaries are not copied; hashes and original paths identify them.\nAll copied files retain source timestamps. Generated archive files are inventoried.\nNo runs, historical archives or existing inventories were modified.\n''')
    inventory={str(p.relative_to(output)):sha(p) for p in sorted(output.rglob('*')) if p.is_file()}
    (output/'inventory.json').write_text(json.dumps(inventory,indent=2)+'\n')
    return dict(output=str(output),declared_cases=19,excluded_trials=len(excluded_records),inventoried_files=len(inventory))


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo',type=Path,default=REPO)
    parser.add_argument('--run-root',type=Path,required=True)
    parser.add_argument('--output',type=Path,default=REPO/'benchmarks/P011/verification_logs/mass-frame-execution-v11')
    parser.add_argument('--discover',action='store_true',help='Read-only completion discovery; no archive or large-field hashing')
    args=parser.parse_args(argv)
    try:result=discover(args.run_root,args.repo) if args.discover else archive(args.run_root,args.repo,args.output)
    except (ValueError,KeyError,FileNotFoundError) as error:parser.exit(2,str(error)+'\n')
    print(json.dumps(result,indent=2,allow_nan=False));return 0


if __name__=='__main__':raise SystemExit(main())
