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
import json
import os
from pathlib import Path
import re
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


def initialize(source, destination):
    source,destination = Path(source).resolve(),Path(destination).resolve()
    if source==destination or source in destination.parents or destination in source.parents:
        raise ValueError('Source and destination must be separate, non-nested cases')
    sm,tm = verify_manifest(source),verify_manifest(destination)
    fresh(destination,tm)
    if sm['design_geometry'] != tm['design_geometry']:
        raise ValueError('Source and destination designs differ')
    sc,tc = sm['config'],tm['config']
    differences = {k:dict(source=sc.get(k),target=tc.get(k)) for k in sc.keys()|tc.keys() if sc.get(k)!=tc.get(k)}
    if set(differences)-NUMERICAL_SETTINGS:
        raise ValueError('Physical configuration differs: '+', '.join(sorted(set(differences)-NUMERICAL_SETTINGS)))
    ss = {k:v for k,v in sm['input_sha256'].items() if k.startswith('solver/')}
    ts = {k:v for k,v in tm['input_sha256'].items() if k.startswith('solver/')}
    if ss != ts: raise ValueError('Source and destination solver inputs differ')
    latest,iteration,binary_hash,source_hashes = source_state(source,sm)
    source_hashes['case.json'] = sha(source/'case.json')
    sa,ta = mesh(source,latest),mesh(destination,destination/'0')
    if (sa['cells'] != sm['cells'] or ta['cells'] != tm['cells']
            or not np.array_equal(sa['material'],values((source/'0/material').read_text(),'internalField',sa['cells']))):
        raise ValueError('Saved material/cell count differs from generated inputs')
    left,right,weight,endpoint = mapping(sa,ta)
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
        target_material_sha256=tm['input_sha256']['0/material'],numerical_setting_differences=differences,
        endpoint_extrapolated_cells=endpoint,boundaries_preserved=True,qualified_solution=False,
        requires_full_new_CFD_qualification=True,initializer_sha256=sha(Path(__file__)))
    changed[destination/'case.json'] = (json.dumps(tm,indent=2,allow_nan=False)+'\n').encode()
    # All checks/serialization precede mutation. Recheck immutable inputs and
    # source snapshots immediately before committing. A crash marker prevents
    # accidental reuse of a partially initialized case.
    fresh(destination,verify_manifest(destination));verify_manifest(source)
    for name,digest in source_hashes.items():
        if sha(source/name)!=digest: raise ValueError('Source changed during initialization preparation')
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
    args = parser.parse_args()
    info = initialize(args.source,args.destination)
    print(json.dumps(dict(destination=str(args.destination.resolve()),**info),indent=2))


if __name__=='__main__': main()
