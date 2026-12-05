"""Frozen read-only geometry parser, copied from pressure-graded-v9/source.

No carrier-flux or velocity-frame reconstruction is implemented here.
"""
import re

def values(text,key,count,components=1):
    import numpy as np
    match=re.search(r'\b'+re.escape(key)+r'\s+uniform\s+([^;]+);',text)
    if match:
        v=[float(x) for x in match[1].replace('(',' ').replace(')',' ').split()]
        if len(v)!=components:raise ValueError('Unexpected field components')
        result=np.tile(v,(count,1))
    else:
        match=re.search(r'\b'+re.escape(key)+r'\s+nonuniform\s+List<\w+>\s+(\d+)\s*\((.*?)\)\s*;',text,re.S)
        if not match or int(match[1])!=count:raise ValueError(f'Expected {count} field values for {key}')
        result=np.array([float(x) for x in match[2].replace('(',' ').replace(')',' ').split()])
        if result.size!=count*components:raise ValueError('Truncated field')
        result=result.reshape(count,components)
    if not np.all(np.isfinite(result)):raise ValueError('Nonfinite field')
    return result[:,0] if components==1 else result

def block(text,name):
    m=re.search(r'\b'+re.escape(name)+r'\s*\{(.*?)\}',text,re.S)
    if not m:raise ValueError(f'Missing patch {name}')
    return m[1]

def polyhedral_geometry(points, faces, owner, neighbour, cell_count):
    """Independently reconstruct OpenFOAM polygon and cell geometry.

    A mapped hexahedron is not an axis-aligned box, and a warped quad is not
    a parallelogram. Face centroids use a triangle fan about the vertex mean;
    cell centroids use signed face pyramids about an estimated cell centre.
    The construction follows OpenCFD's primitiveMesh geometry convention.
    Distances are projections onto the face normal, as required by the
    corrected diffusion operator, rather than Euclidean centre distances.
    """
    import numpy as np
    points=np.asarray(points,dtype=float);o=np.asarray(owner,dtype=int)
    n=np.asarray(neighbour,dtype=int);inter=n>=0
    if len(faces)!=len(o) or len(n)!=len(o):
        raise ValueError('Face/owner/neighbour mismatch')
    if not np.isfinite(points).all() or np.any(o<0) or np.any(o>=cell_count) or np.any(n>=cell_count):
        raise ValueError('Invalid polyMesh geometry')
    fc=np.empty((len(faces),3));sf=np.empty_like(fc)
    groups={}
    for i,face in enumerate(faces):
        if len(face)<3:raise ValueError('A face requires at least three points')
        groups.setdefault(len(face),[]).append(i)
    for size,indices in groups.items():
        xyz=points[np.asarray([faces[i] for i in indices],dtype=int)]
        middle=xyz.mean(axis=1);following=np.roll(xyz,-1,axis=1)
        triangles=np.cross(following-xyz,middle[:,None,:]-xyz)
        weights=np.linalg.norm(triangles,axis=2);total=weights.sum(axis=1)
        if np.any(total<=0):raise ValueError('Zero-area polyMesh face')
        sf[indices]=triangles.sum(axis=1)/2
        fc[indices]=((xyz+following+middle[:,None,:])*weights[:,:,None]).sum(axis=1)/(3*total[:,None])
    area=np.linalg.norm(sf,axis=1)
    if np.any(area<=0):raise ValueError('Zero-area polyMesh face')
    count=np.bincount(o,minlength=cell_count)+np.bincount(n[inter],minlength=cell_count)
    if np.any(count==0):raise ValueError('Empty polyMesh cell')
    estimate=np.column_stack([np.bincount(o,weights=fc[:,d],minlength=cell_count)+
        np.bincount(n[inter],weights=fc[inter,d],minlength=cell_count) for d in range(3)])/count[:,None]
    owner_pyramid=np.einsum('ij,ij->i',sf,fc-estimate[o])
    neighbour_pyramid=np.einsum('ij,ij->i',sf[inter],estimate[n[inter]]-fc[inter])
    triple_volume=np.bincount(o,weights=owner_pyramid,minlength=cell_count)+np.bincount(
        n[inter],weights=neighbour_pyramid,minlength=cell_count)
    if np.any(triple_volume<=0):raise ValueError('Nonpositive polyMesh cell volume')
    centers=np.column_stack([np.bincount(o,weights=owner_pyramid*(.75*fc[:,d]+.25*estimate[o,d]),minlength=cell_count)+
        np.bincount(n[inter],weights=neighbour_pyramid*(.75*fc[inter,d]+.25*estimate[n[inter],d]),minlength=cell_count)
        for d in range(3)])/triple_volume[:,None]
    normal=sf/area[:,None]
    do=np.einsum('ij,ij->i',normal,fc-centers[o]);dn=np.zeros(len(o))
    dn[inter]=np.einsum('ij,ij->i',normal[inter],centers[n[inter]]-fc[inter])
    if np.any(do<=0) or np.any(dn[inter]<=0):
        raise ValueError('Nonpositive projected face distance')
    return dict(area=area,do=do,dn=dn,normal=normal,area_vectors=sf,
                face_centers=fc,volumes=triple_volume/3,centers=centers)
