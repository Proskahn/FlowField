#!/usr/bin/env python3
"""Initialize a fresh P011 mesh from a completed case, without executing CFD.

Usage: .venv/bin/python scripts/initialize_p011_from_case.py SOURCE DESTINATION
The destination must already be generated with its intended configuration.
Only internal fields are interpolated; target boundary conditions are retained.
No source mesh is regenerated with the currently installed mesher.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np
from flowfield.problems.level1_small_continuous.p011.metrics import polyhedral_geometry
from flowfield.problems.level4_high_dimensional_topology.p007.metrics import values


FIELDS = ('U', 'p', 'T', 's', 'lambda', 'yr', 'yw', 'phiS', 'phiE')
NUMERICAL_SETTINGS = frozenset(('mesh', 'linear_solver', 'iterations', 'minimum_iterations',
    'processes', 'velocity_relaxation', 'scalar_relaxation', 'field_tolerance',
    'balance_tolerance', 'voltage_ramp_iterations', 'write_interval'))
INTERNAL = re.compile(r'\binternalField\s+(?:uniform\s+[^;]+;|'
    r'nonuniform\s+List<(?:scalar|vector)>\s+\d+\s*\(.*?\)\s*;)', re.S)
MIGRATION_FLAGS = {
    'gas_velocity_frame': ('molar_average','mass_average'),
    'sensible_heat_model': ('legacy_bulk','species_total_flux'),
    'momentum_mass_transfer_model': ('zero_velocity','comoving'),
}
MIGRATION_SOURCE_REVISIONS = frozenset(('tapered-pemfc-two-phase-v10',
    'tapered-pemfc-two-phase-v9-graded-probe'))
MIGRATION_PROTOCOL = 'p011-v11-initial-guess-only-v1'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def config_hash(manifest):
    return hashlib.sha256(json.dumps(dict(revision=manifest['model_revision'],
        config=manifest['config']), sort_keys=True, allow_nan=False).encode()).hexdigest()


def case_file(case, name):
    case = Path(case).resolve()
    relative = Path(name)
    if relative.is_absolute() or '..' in relative.parts:
        raise ValueError(f'Unsafe input path: {name}')
    path = case/relative
    if path.is_symlink() or case not in path.resolve().parents:
        raise ValueError(f'Input must be an ordinary file within its case: {path}')
    return path


def verify_manifest(case):
    manifest = json.loads(case_file(case, 'case.json').read_text())
    if manifest.get('problem') != 'P011' or manifest.get('config_sha256') != config_hash(manifest):
        raise ValueError('Invalid P011 configuration fingerprint')
    hashes = manifest.get('input_sha256', {})
    required = {'0/'+f for f in (*FIELDS, 'material')}
    required |= {'constant/polyMesh/'+f for f in ('points','faces','owner','neighbour','boundary')}
    required |= {'design.json'}
    if not required <= hashes.keys() or not any(k.startswith('solver/') for k in hashes):
        raise ValueError('Incomplete P011 input manifest')
    for name, digest in hashes.items():
        if sha(case_file(case, name)) != digest:
            raise ValueError(f'Case input hash mismatch: {case/name}')
    if json.loads((case/'design.json').read_text()) != manifest['design_geometry']:
        raise ValueError('Design file differs from its manifest')
    return manifest


def fresh(case, manifest):
    if 'initialization' in manifest:
        raise ValueError('Destination was already initialized; generate a fresh case')
    for path in case.iterdir():
        if (path.name in ('.execution-started', '.initialization-in-progress', 'bin', 'postProcessing', 'result.json')
                or path.name.startswith('log')):
            raise ValueError(f'Destination contains execution/initialization data: {path.name}')
        try:
            numeric_time = float(path.name)
        except ValueError:
            continue
        if path.is_dir() and numeric_time != 0:
            raise ValueError('Destination contains saved time fields; generate a fresh case')


def source_state(case, manifest):
    result_path = case_file(case, 'result.json')
    result = json.loads(result_path.read_text())
    for key in ('problem', 'model_revision', 'config', 'config_sha256', 'design_geometry', 'input_sha256', 'cells'):
        if result.get(key) != manifest.get(key):
            raise ValueError(f'Source result differs from manifest: {key}')
    status_path = case_file(case, 'postProcessing/p011/status.json')
    status = json.loads(status_path.read_text())
    iteration = status.get('iteration')
    if (result.get('status') != 'ok' or status.get('converged') is not True
            or result.get('mesh_validation', {}).get('passed') is not True
            or type(iteration) is not int or iteration <= 0
            or status.get('cells') != manifest['cells']
            or result.get('metrics', {}).get('iteration') != iteration):
        raise ValueError('Source must have a successful, converged, qualified result')
    times = []
    for path in case.iterdir():
        try:
            if path.is_dir(): times.append((float(path.name), path))
        except ValueError:
            pass
    if not times or max(t[0] for t in times) != iteration:
        raise ValueError('Source final saved time differs from the converged iteration')
    latest = next(path for time,path in times if time == iteration)
    binary = case_file(case, 'bin/flowfieldP011Foam')
    digest = sha(binary)
    if result.get('solver_binary_sha256') != digest:
        raise ValueError('Source solver binary hash mismatch')
    hashes = {str(path.relative_to(case)):sha(path) for path in (result_path,status_path,binary)}
    for name in (*FIELDS,'material'):
        path = case_file(case, str(latest.relative_to(case)/name))
        hashes[str(path.relative_to(case))] = sha(path)
    return latest, iteration, digest, hashes


def frozen_archive(record, base):
    """Verify a pinned archive; only listed files may enter the audit process."""
    if set(record)!={'path','inventory_sha256','python_source'}:
        raise ValueError('Frozen archive requires path, inventory_sha256 and python_source')
    root=Path(record['path']);root=(base/root).resolve() if not root.is_absolute() else root.resolve()
    inventory_path=case_file(root,'inventory.json')
    inventory_bytes=inventory_path.read_bytes()
    if hashlib.sha256(inventory_bytes).hexdigest()!=record['inventory_sha256']:
        raise ValueError('Frozen archive inventory hash mismatch')
    inventory=json.loads(inventory_bytes)
    if not isinstance(inventory,dict) or not inventory:raise ValueError('Empty frozen archive inventory')
    for name,digest in inventory.items():
        if not isinstance(digest,str) or not re.fullmatch('[0-9a-f]{64}',digest):
            raise ValueError('Frozen archive inventory must map paths to SHA256 hashes')
        if sha(case_file(root,name))!=digest:raise ValueError('Frozen archive file hash mismatch: '+name)
    prefix=Path(record['python_source'])
    if prefix.is_absolute() or '..' in prefix.parts:raise ValueError('Unsafe frozen Python source path')
    package=prefix/'flowfield'
    if str(package/'__init__.py') not in inventory:raise ValueError('Frozen archive lacks its Python package')
    return root,inventory,dict(path=str(root),inventory_sha256=record['inventory_sha256'],python_source=str(prefix))


def compare_audit_result(recorded, audited, label):
    if isinstance(audited,dict):
        if not isinstance(recorded,dict) or set(recorded)!=set(audited):
            raise ValueError('Frozen source audit/result keys differ: '+label)
        for key,value in audited.items():compare_audit_result(recorded[key],value,label+'.'+key)
    elif isinstance(audited,list):
        if not isinstance(recorded,list) or len(recorded)!=len(audited):
            raise ValueError('Frozen source audit/result list differs: '+label)
        for index,value in enumerate(audited):compare_audit_result(recorded[index],value,f'{label}[{index}]')
    elif isinstance(audited,(int,float)) and not isinstance(audited,bool):
        if (isinstance(recorded,bool) or not isinstance(recorded,(int,float))
                or not math.isfinite(recorded) or not math.isfinite(audited)
                or not math.isclose(recorded,audited,rel_tol=1e-10,abs_tol=1e-13)):
            raise ValueError('Frozen source audit/result number differs: '+label)
    elif recorded!=audited:raise ValueError('Frozen source audit/result value differs: '+label)


def verify_v11_migration(source, sm, target, tm, latest, protocol_path):
    """Read-only validation of the one supported cross-model initial guess.

    Exact written meshes are required. This deliberately does not generalize
    migration across arbitrary models, constitutive changes or remeshing.
    """
    protocol_path=Path(protocol_path).resolve();protocol_bytes=protocol_path.read_bytes();protocol=json.loads(protocol_bytes)
    protocol_hash=hashlib.sha256(protocol_bytes).hexdigest()
    if set(protocol)!={'protocol','source_archive','target_archive'} or protocol['protocol']!=MIGRATION_PROTOCOL:
        raise ValueError('Unsupported v11 initialization protocol')
    if sm['model_revision'] not in MIGRATION_SOURCE_REVISIONS or tm['model_revision']!='tapered-pemfc-two-phase-v11':
        raise ValueError('Migration permits only recorded v10 or v9-graded-probe sources into v11')
    flags={}
    for name,(old,new) in MIGRATION_FLAGS.items():
        if sm['config'].get(name,old)!=old or tm['config'].get(name)!=new:
            raise ValueError('Unexpected migration model flag: '+name)
        flags[name]=dict(source_effective=old,source_explicit=name in sm['config'],target=new)
    differences={k for k in sm['config'].keys()|tm['config'].keys()
                 if sm['config'].get(k)!=tm['config'].get(k)}
    if differences-NUMERICAL_SETTINGS-MIGRATION_FLAGS.keys():
        raise ValueError('Migration changes an unapproved physical configuration')
    if sm['design_geometry']!=tm['design_geometry']:raise ValueError('Migration design mismatch')
    mesh_names=['constant/polyMesh/'+n for n in ('points','faces','owner','neighbour','boundary')]+['0/material']
    mesh_hashes={}
    for name in mesh_names:
        if sm['input_sha256'].get(name)!=tm['input_sha256'].get(name):
            raise ValueError('Migration requires exact written mesh and material equivalence: '+name)
        mesh_hashes[name]=sm['input_sha256'][name]
    src,si,source_record=frozen_archive(protocol['source_archive'],protocol_path.parent)
    dst,ti,target_record=frozen_archive(protocol['target_archive'],protocol_path.parent)
    for manifest,archive,inventory,record in ((sm,src,si,source_record),(tm,dst,ti,target_record)):
        prefix=Path(record['python_source'])/'flowfield/problems/level1_small_continuous/p011'
        expected_solver={str(Path(name).relative_to(prefix)):digest for name,digest in inventory.items()
                         if Path(name).is_relative_to(prefix/'solver')}
        actual_solver={name:digest for name,digest in manifest['input_sha256'].items() if name.startswith('solver/')}
        if not expected_solver or actual_solver!=expected_solver:
            raise ValueError('Case solver differs from its complete pinned source archive')
    if 'report.json' not in si:raise ValueError('Source archive requires a qualified case report')
    report=json.loads((src/'report.json').read_text())
    rows=[row for row in report.get('observations',[]) if Path(row.get('case_directory','')).resolve()==source]
    if len(rows)!=1 or rows[0].get('numerical_audit_passed') is not True:
        raise ValueError('Source case has no unique qualified frozen observation')
    row=rows[0];label=row.get('label','')
    if Path(label).name!=label or not label:raise ValueError('Unsafe source observation label')
    for key in ('model_revision','config','config_sha256','cells'):
        if row.get(key)!=sm[key]:raise ValueError('Frozen source observation differs: '+key)
    for name in ('case.json','result.json','design.json'):
        if si.get(label+'/'+name)!=sha(case_file(source,name)):
            raise ValueError('Frozen source case record changed: '+name)
    recorded=json.loads((source/'result.json').read_text())
    if row.get('solver_binary_sha256')!=recorded['solver_binary_sha256']:
        raise ValueError('Frozen source binary provenance differs')
    final_hashes=row.get('final_field_sha256',{})
    expected_names={str(p.relative_to(source)) for p in latest.iterdir() if p.is_file()}
    if set(final_hashes)!=expected_names:raise ValueError('Frozen source final-field inventory is incomplete')
    for name,digest in final_hashes.items():
        if sha(case_file(source,name))!=digest:raise ValueError('Frozen source final field changed: '+name)
    # Stage only verified inventory entries: neither unlisted source files nor
    # pre-existing bytecode can override the pinned Python implementation.
    with tempfile.TemporaryDirectory(prefix='p011-frozen-source-audit-') as tmp:
        stage=Path(tmp)/'python-source';stage.mkdir();prefix=Path(source_record['python_source'])
        for name in si:
            path=Path(name)
            if path.is_relative_to(prefix):
                relative=path.relative_to(prefix)
                if '__pycache__' in relative.parts or relative.suffix=='.pyc':continue
                output=stage/relative;output.parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(src/path,output)
                if sha(output)!=si[name]:raise ValueError('Frozen source changed while staging')
        output=Path(tmp)/'independent-audit.json'
        script=('import json,pathlib,sys,flowfield\n'
                'assert pathlib.Path(flowfield.__file__).resolve()==pathlib.Path(sys.argv[3]).resolve()/"flowfield/__init__.py"\n'
                'from flowfield.evaluation import CaseEvaluator\n'
                'from flowfield.problems.level1_small_continuous.p011.evaluation import CASE\n'
                'result=CaseEvaluator(CASE).extract_results(pathlib.Path(sys.argv[1]))\n'
                'pathlib.Path(sys.argv[2]).write_text(json.dumps(result,sort_keys=True,allow_nan=False))\n')
        env=dict(os.environ,PYTHONPATH=str(stage),PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1')
        run=subprocess.run([sys.executable,'-B','-c',script,str(source),str(output),str(stage)],
            cwd=tmp,env=env,capture_output=True,text=True,timeout=300)
        if run.returncode:
            raise ValueError('Independent frozen source audit failed: '+(run.stderr or run.stdout)[-4000:])
        audited=json.loads(output.read_text());audit_hash=sha(output)
        for key in ('objective','objectives','metrics'):
            compare_audit_result(recorded.get(key),audited.get(key),key)
    pins=[(protocol_path,protocol_hash)]
    for archive,inventory,record in ((src,si,source_record),(dst,ti,target_record)):
        pins.append((archive/'inventory.json',record['inventory_sha256']))
        pins.extend((case_file(archive,name),digest) for name,digest in inventory.items())
    info=dict(protocol=MIGRATION_PROTOCOL,protocol_file=str(protocol_path),protocol_sha256=protocol_hash,
        source_archive=source_record,target_archive=target_record,changed_model_flags=flags,
        exact_mesh_and_material_sha256=mesh_hashes,
        source_solver_input_sha256={k:v for k,v in sm['input_sha256'].items() if k.startswith('solver/')},
        target_solver_input_sha256={k:v for k,v in tm['input_sha256'].items() if k.startswith('solver/')},
        source_independent_audit_sha256=audit_hash,source_independent_audit=audited,
        source_audit_interpreter=sys.executable,source_audit_python_version=sys.version,
        frozen_audit_runner_sha256=hashlib.sha256(script.encode()).hexdigest(),
        interpretation='Cross-model initial guess only. Interpolated U is not frame-equivalent; target flow rebuilds mass/carrier/species fluxes before coupling. Full new v11 convergence and independent qualification are required.')
    return info,final_hashes,pins


def mesh(case, material_directory):
    """Infer topology and true centres from written polyMesh, never a mesher."""
    poly = case/'constant/polyMesh'
    def body(name):
        text = (poly/name).read_text()
        match = re.search(r'\n\s*(\d+)\s*\n\((.*)\)\s*$', text, re.S)
        if not match: raise ValueError(f'Invalid polyMesh {name}')
        return int(match[1]),match[2]
    count,text = body('points')
    points = np.fromstring(text.replace('(',' ').replace(')',' '),sep=' ').reshape(-1,3)
    if len(points) != count: raise ValueError('Point count mismatch')
    count,text = body('faces')
    faces = []
    for size,row in re.findall(r'(\d+)\s*\(([^)]+)\)',text):
        face = [int(x) for x in row.split()]
        if len(face) != int(size): raise ValueError('Face size mismatch')
        faces.append(face)
    if len(faces) != count: raise ValueError('Face count mismatch')
    count,text = body('owner');owner = np.fromstring(text,sep=' ',dtype=int)
    if len(owner) != count or len(owner) != len(faces): raise ValueError('Owner count mismatch')
    count,text = body('neighbour');ni = np.fromstring(text,sep=' ',dtype=int)
    if len(ni) != count: raise ValueError('Neighbour count mismatch')
    neighbour = np.full(len(owner),-1,dtype=int);neighbour[:len(ni)] = ni
    nc = int(max(owner.max(),ni.max(initial=-1))+1)
    geometry = polyhedral_geometry(points,faces,owner,neighbour,nc)
    material = values((material_directory/'material').read_text(),'internalField',nc)
    if not np.all(material == material.astype(int)) or not np.isin(material,np.arange(9)).all():
        raise ValueError('Invalid material field')
    material = material.astype(int)
    # Each x plane has the same logical z/y topology. Infer (i,j,k) using
    # vertex coordinates, which remain exact planes even in tapered cells.
    xplanes = np.unique(points[:,0]);nx = len(xplanes)-1
    point_indices = np.empty((len(points),3),dtype=int)
    shape = None
    for i,x in enumerate(xplanes):
        ii = np.flatnonzero(points[:,0] == x);zplanes = np.unique(points[ii,2])
        for k,z in enumerate(zplanes):
            jj = ii[points[ii,2] == z];order = jj[np.argsort(points[jj,1])]
            if len(np.unique(points[order,1])) != len(order): raise ValueError('Duplicate mesh point')
            dimensions = (len(order)-1,len(zplanes)-1)
            if shape is None: shape = dimensions
            if dimensions != shape: raise ValueError('Mesh is not a structured P011 column family')
            point_indices[order] = np.column_stack((np.full(len(order),i),np.arange(len(order)),np.full(len(order),k)))
    ny,nz = shape
    vertices = [set() for _ in range(nc)]
    for f,ids in enumerate(faces):
        vertices[owner[f]].update(ids)
        if neighbour[f]>=0: vertices[neighbour[f]].update(ids)
    logical = np.empty((nc,3),dtype=int)
    for c,ids in enumerate(vertices):
        indices = point_indices[list(ids)]
        lower = indices.min(axis=0)
        expected = {tuple(lower+offset) for offset in np.ndindex(2,2,2)}
        if len(ids)!=8 or set(map(tuple,indices)) != expected:
            raise ValueError('Non-hexahedral or inconsistent logical mesh topology')
        logical[c] = lower
    if len(set(map(tuple,logical))) != nc or nc != nx*ny*nz:
        raise ValueError('Incomplete or duplicate logical cells')
    return dict(centers=geometry['centers'], material=material, logical=logical,
                nx=nx,ny=ny,nz=nz,xplanes=xplanes,cells=nc)


def replace_internal(text, field):
    matches = list(INTERNAL.finditer(text))
    if len(matches) != 1: raise ValueError('Expected exactly one internalField')
    data = np.asarray(field)
    if data.ndim == 1:
        kind = 'scalar';rows = [format(float(v),'.17g') for v in data]
    else:
        if data.shape[1] != 3: raise ValueError('Expected vector components')
        kind = 'vector';rows = ['('+ ' '.join(format(float(v),'.17g') for v in row)+')' for row in data]
    replacement = f'internalField nonuniform List<{kind}>\n{len(data)}\n(\n'+'\n'.join(rows)+'\n);'
    match = matches[0]
    return text[:match.start()]+replacement+text[match.end():]


def mapping(source, target):
    if (source['nx'],source['ny']) != (target['nx'],target['ny']) or not np.array_equal(source['xplanes'],target['xplanes']):
        raise ValueError('Source and destination must have identical logical nx, ny and axial planes')
    def groups(a):
        out = {}
        for c,(i,j,_) in enumerate(a['logical']):
            out.setdefault((int(i),int(j),int(a['material'][c])),[]).append(c)
        return out
    sg,tg = groups(source),groups(target)
    if sg.keys() != tg.keys(): raise ValueError('Source/target material columns differ')
    left = np.empty(target['cells'],dtype=int);right = left.copy();weight = np.empty(target['cells'])
    endpoint = 0
    for key,tc in tg.items():
        sc = np.array(sg[key]);sc = sc[np.argsort(source['centers'][sc,2])]
        z = source['centers'][sc,2];zt = target['centers'][tc,2]
        if len(z)>1 and np.any(np.diff(z)<=0): raise ValueError('Nonmonotone material column')
        k = np.searchsorted(z,zt,side='right')
        lo = np.clip(k-1,0,len(z)-1);hi = np.clip(k,0,len(z)-1)
        w = np.zeros(len(tc));inside = hi!=lo
        w[inside] = (zt[inside]-z[lo[inside]])/(z[hi[inside]]-z[lo[inside]])
        left[tc],right[tc],weight[tc] = sc[lo],sc[hi],w
        endpoint += int(np.count_nonzero((zt<z[0]) | (zt>z[-1])))
    if not np.all((weight>=0)&(weight<=1)): raise ValueError('Interpolation is not convex')
    return left,right,weight,endpoint


def physical_bounds(fields, material):
    if any(not np.isfinite(v).all() for v in fields.values()): raise ValueError('Nonfinite initialization field')
    gas = np.isin(material,(1,2,3,5,6,7));ion = np.isin(material,(3,4,5))
    if (fields['T'].min()<273.15 or fields['T'].max()>373.15
            or fields['s'].min()<-1e-10 or fields['s'].max()>=.98
            or fields['lambda'][ion].min()<=.326/.5139
            or fields['yr'][gas].min()<-1e-8 or fields['yw'][gas].min()<-1e-8
            or (fields['yr'][gas]+fields['yw'][gas]).max()>1.00001):
        raise ValueError('Initialization fields violate P011 physical bounds')


def atomic_write(path, data):
    fd,tmp = tempfile.mkstemp(prefix='.p011-init-',dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as stream: stream.write(data)
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)


def initialize(source, destination, *, v11_migration_protocol=None, mapping_method='column'):
    if mapping_method not in ('column','nearest-material'):raise ValueError('Unknown initial-guess mapping method')
    if v11_migration_protocol is not None and mapping_method!='column':
        raise ValueError('v11 migration requires exact-mesh column mapping')
    source,destination = Path(source).resolve(),Path(destination).resolve()
    if source==destination or source in destination.parents or destination in source.parents:
        raise ValueError('Source and destination must be separate, non-nested cases')
    sm,tm = verify_manifest(source),verify_manifest(destination)
    target_manifest_hash=sha(destination/'case.json')
    fresh(destination,tm)
    if mapping_method=='nearest-material' and sm['model_revision']!=tm['model_revision']:
        raise ValueError('Nearest-material mapping requires the same model revision')
    if sm['design_geometry'] != tm['design_geometry']:
        raise ValueError('Source and destination designs differ')
    sc,tc = sm['config'],tm['config']
    differences = {k:dict(source=sc.get(k),target=tc.get(k)) for k in sc.keys()|tc.keys() if sc.get(k)!=tc.get(k)}
    if v11_migration_protocol is None and set(differences)-NUMERICAL_SETTINGS:
        raise ValueError('Physical configuration differs: '+', '.join(sorted(set(differences)-NUMERICAL_SETTINGS)))
    ss = {k:v for k,v in sm['input_sha256'].items() if k.startswith('solver/')}
    ts = {k:v for k,v in tm['input_sha256'].items() if k.startswith('solver/')}
    if v11_migration_protocol is None and ss != ts: raise ValueError('Source and destination solver inputs differ')
    latest,iteration,binary_hash,source_hashes = source_state(source,sm)
    source_hashes['case.json'] = sha(source/'case.json')
    migration=None;pins=[]
    if v11_migration_protocol is not None:
        migration,final_hashes,pins=verify_v11_migration(source,sm,destination,tm,latest,v11_migration_protocol)
        source_hashes.update(final_hashes)
    sa,ta = mesh(source,latest),mesh(destination,destination/'0')
    if (sa['cells'] != sm['cells'] or ta['cells'] != tm['cells']
            or not np.array_equal(sa['material'],values((source/'0/material').read_text(),'internalField',sa['cells']))):
        raise ValueError('Saved material/cell count differs from generated inputs')
    nearest=None
    if mapping_method=='column':
        left,right,weight,endpoint = mapping(sa,ta)
    else:
        helper=Path(__file__).with_name('p011_initial_guess_mapping.py');helper_hash=sha(helper)
        spec=importlib.util.spec_from_file_location('p011_initial_guess_mapping',helper)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        left,nearest=module.map_cell_centres(sa['centers'],sa['material'],ta['centers'],ta['material'])
        right=left;weight=np.zeros(ta['cells']);endpoint=0
        nearest.update(helper_sha256=helper_hash,source_indices_sha256=hashlib.sha256(left.astype('<i8').tobytes()).hexdigest())
        pins.append((helper,helper_hash))
    fields = {name:values((latest/name).read_text(),'internalField',sa['cells'],3 if name=='U' else 1) for name in FIELDS}
    physical_bounds(fields,sa['material'])
    mapped = {name:field[left]*(1-weight[:,None] if field.ndim==2 else 1-weight)
              +field[right]*(weight[:,None] if field.ndim==2 else weight) for name,field in fields.items()}
    physical_bounds(mapped,ta['material'])
    original = {destination/'0'/name:(destination/'0'/name).read_bytes() for name in FIELDS}
    original[destination/'case.json'] = (destination/'case.json').read_bytes()
    changed = {destination/'0'/name:replace_internal(original[destination/'0'/name].decode(),mapped[name]).encode() for name in FIELDS}
    initial_hashes = {'0/'+name:hashlib.sha256(changed[destination/'0'/name]).hexdigest() for name in FIELDS}
    tm['input_sha256'].update(initial_hashes)
    tm['initialization'] = dict(method='Linear z interpolation within identical logical (i,j,material) columns; constant endpoint extrapolation; convex shared weights for all fields.',
        created_at_utc=datetime.now(timezone.utc).isoformat(), source_case=str(source),
        source_iteration=iteration,source_revision=sm['model_revision'],source_config_sha256=sm['config_sha256'],
        source_solver_binary_sha256=binary_hash,source_input_sha256=sm['input_sha256'],
        source_saved_sha256=source_hashes,source_logical_shape=[sa[k] for k in ('nx','ny','nz')],
        target_logical_shape=[ta[k] for k in ('nx','ny','nz')],target_initial_sha256=initial_hashes,
        target_original_initial_sha256={'0/'+name:hashlib.sha256(original[destination/'0'/name]).hexdigest() for name in FIELDS},
        target_material_sha256=tm['input_sha256']['0/material'],numerical_setting_differences={k:v for k,v in differences.items() if k in NUMERICAL_SETTINGS},
        endpoint_extrapolated_cells=endpoint,boundaries_preserved=True,qualified_solution=False,
        requires_full_new_CFD_qualification=True,initializer_sha256=sha(Path(__file__)))
    if migration is not None:tm['initialization']['model_migration']=migration
    if nearest is not None:
        tm['initialization']['method']='Same-material nearest source cell in normalized actual-centre coordinates; shared indices for every field and vector component. Initial guess only, not a conservative transfer.'
        tm['initialization']['nearest_mapping']=nearest
    changed[destination/'case.json'] = (json.dumps(tm,indent=2,allow_nan=False)+'\n').encode()
    # All checks/serialization precede mutation. Recheck immutable inputs and
    # source snapshots immediately before committing. A crash marker prevents
    # accidental reuse of a partially initialized case.
    fresh(destination,verify_manifest(destination));verify_manifest(source)
    if sha(destination/'case.json')!=target_manifest_hash:
        raise ValueError('Destination manifest changed during initialization preparation')
    for name,digest in source_hashes.items():
        if sha(source/name)!=digest: raise ValueError('Source changed during initialization preparation')
    for path,digest in pins:
        if sha(path)!=digest:raise ValueError('Pinned migration evidence changed during initialization preparation')
    marker = destination/'.initialization-in-progress'
    with marker.open('x') as stream: stream.write('Initializing fresh case; do not execute concurrently.\n')
    try:
        for path,data in changed.items(): atomic_write(path,data)
        verify_manifest(destination)
    except BaseException:
        for path,data in original.items(): atomic_write(path,data)
        raise
    finally:
        marker.unlink(missing_ok=True)
    return tm['initialization']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path);parser.add_argument('destination',type=Path)
    parser.add_argument('--v11-migration-protocol',type=Path,
        help='Explicit initial-guess-only v10/graded-v9 to v11 migration; requires two pinned frozen source archives and identical written meshes')
    parser.add_argument('--mapping',choices=('column','nearest-material'),default='column',
        help='Default column interpolation; nearest-material allows different nx/ny only within the same model/config/solver, never during migration')
    args = parser.parse_args()
    info = initialize(args.source,args.destination,v11_migration_protocol=args.v11_migration_protocol,mapping_method=args.mapping)
    print(json.dumps(dict(destination=str(args.destination.resolve()),**info),indent=2))


if __name__=='__main__': main()
