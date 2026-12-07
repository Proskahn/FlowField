"""Completion gate and independent finite-volume checks of saved PEMFC fields.

This audit establishes numerical consistency, not agreement with the article.
"""
import csv
import json
import math
from pathlib import Path
import re
from ...level4_high_dimensional_topology.p007.metrics import values,block
from .geometry import build_geometry,PATCHES
from .case import saturation_pressure,equilibrium_water
from .kinetics import transfer_coefficients, kinetic_provenance
from .config import water_provenance

F=96485.33212
R=8.314462618
MW=.018
BALANCES=('gas_balance','species_balance','liquid_balance','membrane_balance','momentum_residual','energy_balance')

def proton_conductivity(material, temperature, hydration, config):
    """Independently reconstruct the configured conductivity, in S/m.

    Saturated vapor fixes only the PEM's constitutive hydration at waterEq(1).
    The all-ionomer alternative also fixes the CL material value. Neither
    alternative modifies the supplied transported water field.
    Inactive cells carry a harmless unit coefficient and remain sealed by the
    ionic mask used by the finite-volume audit.
    """
    import numpy as np
    model=getattr(config,'membrane_conductivity_model','local_hydration')
    if model not in ('local_hydration','saturated_vapor','saturated_vapor_all_ionomer'):
        raise ValueError('Unknown membrane conductivity model')
    material=np.asarray(material);temperature=np.asarray(temperature)
    hydration=np.asarray(hydration)
    conductive_hydration=np.where(material==4,14.003,hydration) if model=='saturated_vapor' else hydration
    if model=='saturated_vapor_all_ionomer':conductive_hydration=np.full_like(hydration,14.003,dtype=float)
    ionic=np.isin(material,(3,4,5))
    return np.where(ionic,(.5139*conductive_hydration-.326)*np.exp(1268*(1/303-1/temperature))
                    *np.where(material==4,1,config.ionomer_fraction**1.5),1)


def prescribed_water_sources(material, volumetric_current, coefficient):
    """Independent ideal-wet molar sources; positive current means oxidation.

    The returned membrane source is the divergence of coefficient*i/F. The
    gas source supplies both ORR product water and equal/opposite crossover.
    Their local sum is exactly product water; integrated membrane source
    vanishes when cathode/anode currents balance.
    """
    import numpy as np
    mat=np.asarray(material);iv=np.asarray(volumetric_current)
    if not math.isfinite(coefficient) or coefficient<0:
        raise ValueError('Net water transport coefficient must be nonnegative and finite')
    membrane=np.where(np.isin(mat,(3,5)),coefficient*iv/F,0.)
    production=np.where(mat==3,-iv/(2*F),0.)
    return production-membrane,membrane

def porous_base_mobility(permeability, porosity, viscosity, config):
    """Independent Darcy coefficient; missing historical modes remain legacy.

    This coefficient omits relative permeability, which the constitutive
    face flux supplies separately. The production velocity is superficial.
    """
    import numpy as np
    model=getattr(config,'porous_mobility_model','legacy_porosity_squared')
    if model not in ('darcy_superficial','legacy_porosity_squared'):
        raise ValueError('Unknown porous mobility model')
    factor=np.asarray(porosity)**2 if model=='legacy_porosity_squared' else 1.
    return np.asarray(permeability)/(factor*np.asarray(viscosity))

def channel_liquid_base_mobility(volume, momentum_diagonal, gas_viscosity, liquid_viscosity, config):
    """Independent channel mobility from the physical momentum diagonal.

    A missing model means the recorded pre-v8 relaxed interpolation. The
    corrected model removes numerical relaxation from this constitutive value.
    """
    import numpy as np
    model=getattr(config,'momentum_interpolation_model','legacy_relaxed')
    if model not in ('physical_diagonal','legacy_relaxed'):
        raise ValueError('Unknown momentum interpolation model')
    relaxation=config.velocity_relaxation if model=='legacy_relaxed' else 1.
    return (np.asarray(volume)/np.asarray(momentum_diagonal)*relaxation
            *np.asarray(gas_viscosity)/np.asarray(liquid_viscosity))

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

def least_squares_gradient(a, value, active, fixed=None, boundary_value=None,
                           coefficient=None, driving_flux=None, normal_derivative=None):
    """Reconstruct a gradient with the solver's sealed-domain constraints.

    Active neighbours provide inverse-distance-squared weighted differences.
    Across a conductivity jump, the normal part of the displacement follows
    continuity of normal diffusive flux; tangential derivatives are shared.
    This recovers each material's one-sided gradient, including single-cell
    catalyst layers, without mixing discontinuous normal derivatives.
    An optional driving flux supplies the inhomogeneous jump for a total
    flux H-k*grad(value), as in the pressure equation.
    A fixed external value supplies its face-centre difference; all remaining
    one-sided faces impose zero outward derivative. The rank-revealing solve
    also covers thin or disconnected active regions without inventing a
    gradient in an unconstrained direction.
    """
    import numpy as np
    x=np.asarray(value,dtype=float);mask=np.asarray(active,dtype=bool)
    o,n=a['o'],a['n'];inter=n>=0;nf=len(o);nc=len(x)
    fixed=np.zeros(nf,dtype=bool) if fixed is None else np.asarray(fixed,dtype=bool)
    bc=np.zeros(nf) if boundary_value is None else np.asarray(boundary_value,dtype=float)
    prescribed_normal=np.zeros(nf) if normal_derivative is None else np.asarray(normal_derivative,dtype=float)
    paired=inter&mask[o]&mask[np.maximum(n,0)]
    ii=np.flatnonzero(paired);delta=a['centers'][n[ii]]-a['centers'][o[ii]]
    owner_delta=delta.copy();neighbour_delta=-delta
    if coefficient is not None:
        k=np.asarray(coefficient,dtype=float)
        if np.any(k[mask]<=0) or not np.isfinite(k[mask]).all():
            raise ValueError('Active diffusion coefficient must be positive and finite')
        owner_delta+=((k[o[ii]]/k[n[ii]]-1)*a['dn'][ii])[:,None]*a['normal'][ii]
        neighbour_delta-=((k[n[ii]]/k[o[ii]]-1)*a['do'][ii])[:,None]*a['normal'][ii]
    difference=x[n[ii]]-x[o[ii]]
    owner_difference=difference.copy();neighbour_difference=-difference
    if driving_flux is not None:
        if coefficient is None:raise ValueError('A driving flux requires diffusion coefficients')
        driving=np.asarray(driving_flux,dtype=float)
        jump=np.einsum('ij,ij->i',driving[o[ii]]-driving[n[ii]],a['normal'][ii])
        owner_difference+=a['dn'][ii]*jump/k[n[ii]]
        neighbour_difference+=a['do'][ii]*jump/k[o[ii]]
    owner_only=np.flatnonzero(mask[o]&~paired)
    odelta=a['normal'][owner_only].copy();odifference=prescribed_normal[owner_only].copy()
    dirichlet=fixed[owner_only]
    boundary=owner_only[dirichlet]
    odelta[dirichlet]=a['face_centers'][boundary]-a['centers'][o[boundary]]
    odifference[dirichlet]=bc[boundary]-x[o[boundary]]
    neighbour_only=np.flatnonzero(inter&mask[np.maximum(n,0)]&~mask[o])
    ndelta=-a['normal'][neighbour_only].copy();ndifference=-prescribed_normal[neighbour_only].copy()
    dirichlet=fixed[neighbour_only];boundary=neighbour_only[dirichlet]
    ndelta[dirichlet]=a['face_centers'][boundary]-a['centers'][n[boundary]]
    ndifference[dirichlet]=bc[boundary]-x[n[boundary]]
    cell=np.concatenate((o[ii],n[ii],o[owner_only],n[neighbour_only]))
    direction=np.concatenate((owner_delta,neighbour_delta,odelta,ndelta))
    difference=np.concatenate((owner_difference,neighbour_difference,odifference,ndifference))
    norm2=np.einsum('ij,ij->i',direction,direction)
    if np.any(norm2<=0):raise ValueError('Degenerate least-squares stencil')
    moments=np.empty((nc,3,3));rhs=np.empty((nc,3))
    for i in range(3):
        rhs[:,i]=np.bincount(cell,weights=direction[:,i]*difference/norm2,minlength=nc)
        for j in range(3):
            moments[:,i,j]=np.bincount(cell,weights=direction[:,i]*direction[:,j]/norm2,minlength=nc)
    gradient=np.zeros((nc,3));eigenvalues,eigenvectors=np.linalg.eigh(moments[mask])
    cutoff=1e-12*np.maximum(eigenvalues[:,-1],0)
    inverse=np.zeros_like(eigenvalues)
    np.divide(1.,eigenvalues,out=inverse,where=eigenvalues>cutoff[:,None])
    projected=np.einsum('nij,nj->ni',np.swapaxes(eigenvectors,1,2),rhs[mask])
    gradient[mask]=np.einsum('nij,nj->ni',eigenvectors,inverse*projected)
    return gradient

def diffusive_flux(a, coefficient, value, active, fixed=None, boundary_value=None):
    """Conservative harmonic diffusion including tangential corrections."""
    import numpy as np
    k=np.asarray(coefficient,dtype=float);x=np.asarray(value,dtype=float)
    mask=np.asarray(active,dtype=bool);o,n=a['o'],a['n'];inter=n>=0
    gradient=least_squares_gradient(a,x,mask,fixed,boundary_value,k)
    result=np.zeros(len(o));ii=np.flatnonzero(inter&mask[o]&mask[np.maximum(n,0)])
    if np.any(k[o[ii]]<=0) or np.any(k[n[ii]]<=0):
        raise ValueError('Active diffusion coefficient must be positive')
    owner_tangent=a['face_centers'][ii]-a['centers'][o[ii]]-a['do'][ii,None]*a['normal'][ii]
    neighbour_tangent=a['face_centers'][ii]-a['centers'][n[ii]]+a['dn'][ii,None]*a['normal'][ii]
    correction=np.einsum('ij,ij->i',gradient[o[ii]],owner_tangent)-np.einsum('ij,ij->i',gradient[n[ii]],neighbour_tangent)
    conductance=a['area'][ii]/(a['do'][ii]/k[o[ii]]+a['dn'][ii]/k[n[ii]])
    result[ii]=conductance*(x[o[ii]]-x[n[ii]]+correction)
    if fixed is not None:
        jj=np.flatnonzero(np.asarray(fixed,dtype=bool)&~inter&mask[o])
        bc=np.asarray(boundary_value,dtype=float)
        tangent=a['face_centers'][jj]-a['centers'][o[jj]]-a['do'][jj,None]*a['normal'][jj]
        correction=np.einsum('ij,ij->i',gradient[o[jj]],tangent)
        result[jj]=k[o[jj]]*a['area'][jj]/a['do'][jj]*(x[o[jj]]-bc[jj]+correction)
    return result

def bounded_channel_gradient(a, value, channel):
    """Limit channel-only reconstruction without changing cell inventories."""
    import numpy as np
    s=np.asarray(value,dtype=float);channel=np.asarray(channel,dtype=bool)
    gradient=least_squares_gradient(a,s,channel);factor=np.ones(len(s))
    for side in (0,1):
        cells=a['o'] if side==0 else a['n']
        indices=np.flatnonzero((cells>=0)&channel[np.maximum(cells,0)])
        cells=cells[indices];delta=a['face_centers'][indices]-a['centers'][cells]
        normal=a['normal'][indices]
        tangent=delta-np.einsum('ij,ij->i',delta,normal)[:,None]*normal
        for displacement in (delta,tangent):
            change=np.einsum('ij,ij->i',gradient[cells],displacement)
            bound=np.ones(len(cells));lower=(change<0)&(s[cells]+change<0)
            upper=(change>0)&(s[cells]+change>.98)
            bound[lower]=s[cells[lower]]/(-change[lower])
            bound[upper]=(.98-s[cells[upper]])/change[upper]
            np.minimum.at(factor,cells,bound)
    return gradient*np.maximum(factor,0)[:,None]

def mesh_arrays(case,g,config):
    import numpy as np
    m=build_geometry(g,config);poly=case/'constant/polyMesh'
    def body(name):
        text=(poly/name).read_text();match=re.search(r'\n\s*\d+\s*\n\((.*)\)\s*$',text,re.S)
        if not match:raise ValueError(f'Invalid polyMesh {name}')
        return match[1]
    points=np.fromstring(body('points').replace('(',' ').replace(')',' '),sep=' ').reshape(-1,3)
    faces=[]
    for size,row in re.findall(r'(\d+)\s*\(([^)]+)\)',body('faces')):
        face=[int(v) for v in row.split()]
        if len(face)!=int(size):raise ValueError('Invalid polyMesh face')
        faces.append(face)
    o=np.fromstring(body('owner'),sep=' ',dtype=int);ni=np.fromstring(body('neighbour'),sep=' ',dtype=int)
    if len(faces)!=len(o):raise ValueError('Face/owner mismatch')
    n=np.full(len(o),-1,dtype=int);n[:len(ni)]=ni
    geometry=polyhedral_geometry(points,faces,o,n,len(m['ids']))
    patches={};boundary=(poly/'boundary').read_text()
    for name in PATCHES:
        text=block(boundary,name);start=int(re.search(r'startFace\s+(\d+)',text)[1]);count=int(re.search(r'nFaces\s+(\d+)',text)[1])
        patches[name]=np.arange(start,start+count)
    return dict(o=o,n=n,ni=len(ni),**geometry,material=np.asarray(m['ids']),patches=patches)


def mass_frame_fluxes(mass_flow, mole_fractions, base_diffusion, molar_masses):
    """Independent face conversion; species/diffusive flows remain mol/s.

    The face composition must be chosen by the mass carrier, including its
    feed/backflow boundary rule. A zero mass flux need not imply zero total
    molar flux when unequal molecular masses counterdiffuse.
    """
    import numpy as np
    flow=np.asarray(mass_flow,dtype=float);x=np.asarray(mole_fractions,dtype=float)
    base=np.asarray(base_diffusion,dtype=float);m=np.asarray(molar_masses,dtype=float)
    if x.shape!=base.shape or x.shape[-1]!=3 or x.shape[:-1]!=flow.shape:
        raise ValueError('Mass-frame flux arrays have incompatible shapes')
    mean=np.sum(x*m,axis=-1)
    if np.any(mean<=0) or not np.isfinite(mean).all():
        raise ValueError('Face mixture molar mass must be positive and finite')
    diffusion_mass=np.sum(base*m,axis=-1)
    relative=base-x*(diffusion_mass/mean)[...,None]
    species=x*(flow/mean)[...,None]+relative
    return dict(mean_molar_mass=mean,base_diffusive_mass=diffusion_mass,
                mass_frame_diffusion=relative,species=species,
                total_molar=np.sum(species,axis=-1))


def gas_face_state(a, material, temperature, reactant, vapor, mass_flow, config, geometry):
    """Face EOS/composition for a barycentric carrier, independent of C++."""
    import numpy as np
    mat=np.asarray(material);o,n=a['o'],a['n'];inter=n>=0
    gas=np.isin(mat,(1,2,3,5,6,7));an=mat>=5
    x=np.column_stack((reactant,vapor,np.where(an,0.,1-np.asarray(reactant)-np.asarray(vapor))))
    # Inactive faces have zero flux. Give their unused EOS a finite value.
    x[~gas]=0.;x[~gas&an,0]=1.;x[~gas&~an,2]=1.
    donor=np.where((mass_flow<0)&inter,n,o)
    face_x=x[donor].copy();ct=config.outlet_pressure/(R*np.asarray(temperature))
    face_ct=ct[o].copy();face_ct[inter]=2/(1/ct[o[inter]]+1/ct[n[inter]])
    inlet=np.zeros(len(o),dtype=bool);outlet=np.zeros(len(o),dtype=bool)
    water=geometry['humidity_percent']*.01*saturation_pressure(geometry['temperature_K'])/config.outlet_pressure
    for patch,idx in a['patches'].items():
        if patch.endswith('Inlet'):inlet[idx]=True
        if patch.endswith('Outlet'):outlet[idx]=True
    feed=inlet|(outlet&(mass_flow<0));idx=np.flatnonzero(feed)
    face_x[idx,0]=(1-water)*np.where(an[o[idx]],1.,.21)
    face_x[idx,1]=water;face_x[idx,2]=np.where(an[o[idx]],0.,.79*(1-water))
    face_ct[idx]=config.outlet_pressure/(R*geometry['temperature_K'])
    masses=np.column_stack((np.where(an[o],.002,.032),np.full(len(o),MW),np.full(len(o),.028)))
    mean=np.sum(face_x*masses,axis=1)
    cell_mean=np.where(an,np.asarray(reactant)*.002+np.asarray(vapor)*MW,
                       np.asarray(reactant)*.032+np.asarray(vapor)*MW+(1-np.asarray(reactant)-np.asarray(vapor))*.028)
    return dict(mole_fractions=face_x,molar_masses=masses,ct=face_ct,rho=face_ct*mean,
                cell_rho=ct*np.maximum(cell_mean,.002),
                mean_molar_mass=mean,donor=donor,inlet=inlet,outlet=outlet,
                backflow=outlet&(mass_flow<0))


def gas_base_diffusion(a, material, temperature, reactant, vapor, saturation, config, geometry):
    """Reconstruct the unchanged molar-frame mixture diffusion law."""
    import numpy as np
    mat=np.asarray(material);an=mat>=5;gas=np.isin(mat,(1,2,3,5,6,7))
    channel=np.isin(mat,(1,7));cl=np.isin(mat,(3,5))
    eps=np.where(channel,1,np.where(cl,config.cl_porosity,geometry['gdl_porosity']))
    ct=config.outlet_pressure/(R*temperature);nitrogen=np.maximum(1-reactant-vapor,0)
    result=[]
    for is_water,x in ((False,reactant),(True,vapor)):
        numerator=reactant+nitrogen if is_water else vapor+nitrogen
        denominator=(reactant/config.oxygen_water_diffusivity+nitrogen/config.nitrogen_water_diffusivity if is_water
                     else vapor/config.oxygen_water_diffusivity+nitrogen/config.oxygen_nitrogen_diffusivity)
        mixture=np.full(len(mat),config.oxygen_water_diffusivity)
        np.divide(numerator,denominator,out=mixture,where=denominator>1e-20)
        coefficient=(ct*np.where(an,config.hydrogen_diffusivity,mixture)
                     *(temperature/config.diffusion_reference_temperature)**1.5*101325/config.outlet_pressure
                     *(eps*(1-saturation))**1.5)
        result.append(diffusive_flux(a,coefficient,x,gas))
    react,water=result;nitrogen=np.where(an[a['o']],0.,-react-water)
    return np.column_stack((react,water,nitrogen))


def sensible_capacity_flow(total_molar, vapor, liquid, model):
    """J/(s K), using total species flows and the existing fixed heat capacities."""
    import numpy as np
    if model!='species_total_flux':raise ValueError('Unknown species sensible heat model')
    return 29*np.asarray(total_molar)+5*np.asarray(vapor)+MW*4180*np.asarray(liquid)


def outlet_patch_state(text, internal, owners, backflow=None, reservoir=None):
    """Decode the saved patch without confusing it with convective inflow.

    OpenFOAM omits zeroGradient values: this represents the owner continuation
    used for viscous/conductive gradients. The separate momentum/species/heat
    operators supply reservoir states for incoming convective fluxes. If
    explicit values are serialized, compare their inflow entries with the
    declared reservoir override instead. The flux audits remain independent.
    """
    import numpy as np
    field=np.asarray(internal);continuation=field[np.asarray(owners)].copy()
    width=field.shape[1] if field.ndim==2 else 1
    if not re.search(r'\bvalue\s',text):
        if not re.search(r'\btype\s+zeroGradient\s*;',text):
            raise ValueError('Outlet patch without values must be zeroGradient')
        return dict(values=continuation,expected=continuation.copy(),serialized=False)
    recorded=values(text,'value',len(owners),width)
    expected=continuation.copy()
    if backflow is not None and reservoir is not None:
        incoming=np.asarray(backflow,dtype=bool);feed=np.asarray(reservoir)
        expected[incoming]=feed if feed.ndim==0 else feed[incoming]
    return dict(values=recorded,expected=expected,serialized=True)


def mass_momentum_reconstruction(a, material, velocity, pressure, saturation, mass_flow,
                                 face, config, geometry):
    """Rebuild barycentric channel/Darcy momentum and pressure from saved fields.

    This uses final physical finite-volume terms, without a saved predictor,
    pressure gradient or solver-reported residual. Mass transfer is co-moving:
    subtract div(F)*U from conservative momentum. Outlet backflow imports its
    normal carrier velocity and zero tangential velocity from the reservoir.
    """
    import numpy as np
    mat=np.asarray(material);u=np.asarray(velocity);p=np.asarray(pressure)
    o,n=a['o'],a['n'];inter=n>=0;nc=len(mat);nf=len(o)
    gas=np.isin(mat,(1,2,3,5,6,7));channel=np.isin(mat,(1,7));cl=np.isin(mat,(3,5));an=mat>=5
    mu=np.where(an,config.hydrogen_viscosity,config.air_viscosity)
    volume_flow=mass_flow/face['rho'];fixed=np.zeros(nf,dtype=bool);velocity_bc=np.zeros((nf,3))
    both=inter&channel[o]&channel[np.maximum(n,0)]
    for side in (0,1):
        cells=o if side==0 else n;other=n if side==0 else o
        idx=np.flatnonzero((cells>=0)&channel[np.maximum(cells,0)]&~both&~face['outlet'])
        fixed[idx]=True
        neighbours=other[idx];porous=(neighbours>=0)&gas[np.maximum(neighbours,0)]
        velocity_bc[idx[porous]]=u[neighbours[porous]]
    for patch,idx in a['patches'].items():
        if patch.endswith('Inlet'):
            anode=patch.startswith('anode');water=geometry['humidity_percent']*.01*saturation_pressure(geometry['temperature_K'])/config.outlet_pressure
            feed=config.reference_current_density*geometry['active_area_m2']*(config.anode_stoichiometry if anode else geometry['cathode_stoichiometry'])/((2 if anode else 4)*F*(1-water)*(1 if anode else .21))
            speed=feed/(config.outlet_pressure/(R*geometry['temperature_K']))/a['area'][idx].sum()
            velocity_bc[idx]=-a['normal'][idx]*speed
    velocity_bc[face['backflow']]=a['normal'][face['backflow']]*(volume_flow[face['backflow']]/a['area'][face['backflow']])[:,None]
    gradients=np.stack([least_squares_gradient(a,u[:,d],channel,fixed,velocity_bc[:,d],mu) for d in range(3)],axis=1)
    diagonal=np.zeros(nc);residual=np.zeros((nc,3));boundary_force=np.zeros((nc,3))
    idx=np.flatnonzero(both)
    tangent_o=a['face_centers'][idx]-a['centers'][o[idx]]-a['do'][idx,None]*a['normal'][idx]
    tangent_n=a['face_centers'][idx]-a['centers'][n[idx]]+a['dn'][idx,None]*a['normal'][idx]
    k=a['area'][idx]/(a['do'][idx]/mu[o[idx]]+a['dn'][idx]/mu[n[idx]])
    correction=np.einsum('ijk,ik->ij',gradients[o[idx]],tangent_o)-np.einsum('ijk,ik->ij',gradients[n[idx]],tangent_n)
    momentum=mass_flow[idx,None]*u[np.where(mass_flow[idx]>=0,o[idx],n[idx])]+k[:,None]*(u[o[idx]]-u[n[idx]]+correction)
    np.add.at(residual,o[idx],momentum);np.add.at(residual,n[idx],-momentum)
    np.add.at(diagonal,o[idx],k+np.maximum(mass_flow[idx],0));np.add.at(diagonal,n[idx],k+np.maximum(-mass_flow[idx],0))
    for side in (0,1):
        cells=o if side==0 else n;sign=1 if side==0 else -1
        idx=np.flatnonzero((cells>=0)&channel[np.maximum(cells,0)]&~both);cc=cells[idx]
        distance=a['do'][idx] if side==0 else a['dn'][idx]
        tangent=a['face_centers'][idx]-a['centers'][cc]-sign*distance[:,None]*a['normal'][idx]
        k=np.where(face['outlet'][idx],0.,mu[cc]*a['area'][idx]/distance);q=sign*mass_flow[idx]
        correction=np.einsum('ijk,ik->ij',gradients[cc],tangent)
        momentum=(np.maximum(q,0)[:,None]*u[cc]+np.minimum(q,0)[:,None]*velocity_bc[idx]
                  +k[:,None]*(u[cc]-velocity_bc[idx]+correction))
        np.add.at(residual,cc,momentum);np.add.at(diagonal,cc,k+np.maximum(q,0))
        np.add.at(boundary_force,cc,(k-np.minimum(q,0))[:,None]*velocity_bc[idx]-k[:,None]*correction)
    mass_div=np.bincount(o,weights=mass_flow,minlength=nc)-np.bincount(n[inter],weights=mass_flow[inter],minlength=nc)
    transfer=getattr(config,'momentum_mass_transfer_model','comoving')
    if transfer not in ('comoving','zero_velocity'):raise ValueError('Unknown momentum mass-transfer model')
    if transfer=='comoving':
        residual[channel]-=mass_div[channel,None]*u[channel];diagonal[channel]-=mass_div[channel]
    if np.any(diagonal[channel]<=0):raise ValueError('Nonpositive barycentric momentum diagonal')
    relaxation=config.velocity_relaxation if config.momentum_interpolation_model=='legacy_relaxed' else 1.
    rAU=np.ones(nc);H=np.zeros((nc,3))
    rAU[channel]=a['volumes'][channel]*relaxation/diagonal[channel]
    H[channel]=u[channel]-relaxation*residual[channel]/diagonal[channel,None]
    porous=gas&~channel;eps=np.where(cl,config.cl_porosity,geometry['gdl_porosity'])
    permeability=np.where(cl,config.permeability_cl,config.permeability_gdl)
    rAU[porous]=porous_base_mobility(permeability[porous],eps[porous],mu[porous],config)*(1-saturation[porous])**3
    normal=np.zeros(nf);paired=inter&gas[o]&gas[np.maximum(n,0)]
    for side in (0,1):
        cells=o if side==0 else n
        idx=np.flatnonzero((cells>=0)&gas[np.maximum(cells,0)]&~paired)
        normal[idx]=np.einsum('ij,ij->i',H[cells[idx]],a['normal'][idx])/rAU[cells[idx]]
    idx=np.flatnonzero(face['inlet']);normal[idx]-=volume_flow[idx]/(a['area'][idx]*rAU[o[idx]])
    gamma=face['cell_rho']*rAU;driving=face['cell_rho'][:,None]*H
    grad_p=least_squares_gradient(a,p,gas,face['outlet'],np.zeros(nf),gamma,driving,normal)
    expected_mass=np.zeros(nf);idx=np.flatnonzero(paired|(face['outlet']&gas[o]))
    ro=a['do'][idx]/gamma[o[idx]];rn=np.zeros(len(idx));inside=n[idx]>=0
    ro[~inside]=a['do'][idx[~inside]]/(face['rho'][idx[~inside]]*rAU[o[idx[~inside]]])
    rn[inside]=a['dn'][idx[inside]]/gamma[n[idx[inside]]]
    coefficient=a['area'][idx]/(ro+rn)
    drive=ro*np.einsum('ij,ij->i',driving[o[idx]],a['normal'][idx])
    drive[~inside]=ro[~inside]*face['rho'][idx[~inside]]*np.einsum('ij,ij->i',H[o[idx[~inside]]],a['normal'][idx[~inside]])
    drive[inside]+=rn[inside]*np.einsum('ij,ij->i',driving[n[idx[inside]]],a['normal'][idx[inside]])
    tangent=a['face_centers'][idx]-a['centers'][o[idx]]-a['do'][idx,None]*a['normal'][idx]
    jump=np.einsum('ij,ij->i',grad_p[o[idx]],tangent)
    neighbour_p=np.zeros(len(idx));neighbour_p[inside]=p[n[idx[inside]]]
    tangent=a['face_centers'][idx[inside]]-a['centers'][n[idx[inside]]]+a['dn'][idx[inside],None]*a['normal'][idx[inside]]
    jump[inside]-=np.einsum('ij,ij->i',grad_p[n[idx[inside]]],tangent)
    expected_mass[idx]=coefficient*(p[o[idx]]-neighbour_p+drive+jump)
    expected_mass[face['inlet']]=mass_flow[face['inlet']]
    expected_velocity=np.zeros_like(u);expected_velocity[gas]=H[gas]-rAU[gas,None]*grad_p[gas]
    force=a['volumes'][:,None]*grad_p;momentum_residual=residual+force
    scale=(np.abs(boundary_force[channel]).sum()+np.abs(force[channel]).sum()
           +np.abs(diagonal[channel,None]*u[channel]).sum())
    return dict(diagonal=diagonal,rAU=rAU,H=H,pressure_gradient=grad_p,pressure_normal=normal,
                mass_flow=expected_mass,velocity=expected_velocity,velocity_bc=velocity_bc,
                channel_momentum_error=float(np.abs(momentum_residual[channel]).sum()/max(scale,1e-15)))

def saved_audit(case,config,last,latest):
    import numpy as np
    g=json.loads((case/'design.json').read_text());a=mesh_arrays(case,g,config)
    mat=a['material'];nc=len(mat);nf=len(a['o']);o,n=a['o'],a['n'];inter=n>=0
    gas=np.isin(mat,(1,2,3,5,6,7));ion=np.isin(mat,(3,4,5));cl=np.isin(mat,(3,5));an=mat>=5
    channel=np.isin(mat,(1,7));electronic=~np.isin(mat,(1,4,7));v=a['volumes'];checks={}
    water_model=getattr(config,'water_transport_model','conservative_multiphase')
    if water_model not in ('conservative_multiphase','prescribed_wet_vapor'):
        raise ValueError('Unknown water transport model')
    prescribed=water_model=='prescribed_wet_vapor'
    frame=getattr(config,'gas_velocity_frame','molar_average')
    heat_model=getattr(config,'sensible_heat_model','legacy_bulk')
    if frame not in ('mass_average','molar_average'):raise ValueError('Unknown gas velocity frame')
    if heat_model not in ('species_total_flux','legacy_bulk'):raise ValueError('Unknown sensible heat model')
    mass_average=frame=='mass_average'
    names=('p','T','s','lambda','yr','yw','phiS','phiE','iVol','material','heatSource',
           'srcGas','srcReact','srcVapor','srcLiquid','srcMembrane','srcHeat','liquidBaseMobility')
    if mass_average:names+=('srcMass','srcNitrogen')
    texts={k:(latest/k).read_text() for k in names}
    f={k:values(t,'internalField',nc) for k,t in texts.items()}
    utext=(latest/'U').read_text();velocity=values(utext,'internalField',nc,3)
    if not np.array_equal(f['material'],mat):raise ValueError('Saved material differs from prescribed geometry')
    T,s,lam,yr,yw,iv=(f[k] for k in ('T','s','lambda','yr','yw','iVol'))
    if (T.min()<273.15 or T.max()>373.15 or s.min()<-1e-10 or s.max()>=.98
        or min(yr[gas].min(),yw[gas].min())<-1e-8 or (yr[gas]+yw[gas]).max()>1.00001
        or lam[ion].min()<=.326/.5139):raise ValueError('Saved fields violate physical bounds')
    def surface(name):
        text=(latest/name).read_text();out=np.zeros(nf);out[:a['ni']]=values(text,'internalField',a['ni'])
        for patch,indices in a['patches'].items():out[indices]=values(block(text,patch),'value',len(indices))
        return out
    flux={k:surface('phi'+k) for k in ('Gas','React','Vapor','Liquid','Water','Heat')}
    if mass_average:flux.update({k:surface('phi'+k) for k in ('Mass','Volume','Nitrogen')})
    def div(q):
        return np.bincount(o,weights=q,minlength=nc)-np.bincount(n[inter],weights=q[inter],minlength=nc)
    Ic=-float(v[mat==3]@iv[mat==3]);Ia=float(v[mat==5]@iv[mat==5]);water_scale=max(Ic/(2*F),1e-10)
    if min(Ic,Ia)<=0:raise ValueError('Fuel-cell current must be positive')
    ct=config.outlet_pressure/(R*T);eps=np.where(channel,1,np.where(cl,config.cl_porosity,g['gdl_porosity']))
    yw_in=g['humidity_percent']*.01*saturation_pressure(g['temperature_K'])/config.outlet_pressure
    feed=lambda anode: config.reference_current_density*g['active_area_m2']*(config.anode_stoichiometry if anode else g['cathode_stoichiometry'])/((2 if anode else 4)*F*(1-yw_in)*(1 if anode else .21))
    feed_scale=feed(True)+feed(False);heat_scale=max(float(v@np.abs(f['srcHeat'])),1e-10)
    mass_scale=(feed(True)*((1-yw_in)*.002+yw_in*MW)
                +feed(False)*((1-yw_in)*(.21*.032+.79*.028)+yw_in*MW))
    volume_scale=feed_scale/(config.outlet_pressure/(R*g['temperature_K']))
    face=gas_face_state(a,mat,T,yr,yw,flux['Mass'],config,g) if mass_average else None
    for patch,idx in a['patches'].items():
        tblock=block(texts['T'],patch)
        if patch.endswith('Outlet'):
            state=outlet_patch_state(tblock,T,o[idx],face['backflow'][idx] if mass_average else None,g['temperature_K'])
            tb,expected=state['values'],state['expected']
        else:tb=values(tblock,'value',len(idx));expected=g['temperature_K']
        checks[patch+'_temperature_bc']=float(np.max(np.abs(tb-expected))/g['temperature_K']) if len(idx) else 0.
        ub=values(block(utext,patch),'value',len(idx),3) if not patch.endswith('Outlet') else None
        if patch.endswith('Inlet'):
            anode=patch.startswith('anode');speed=feed(anode)/(config.outlet_pressure/(R*g['temperature_K']))/a['area'][idx].sum()
            checks[patch+'_velocity_bc']=float(np.max(np.linalg.norm(ub+a['normal'][idx]*speed,axis=1))/speed)
        elif not patch.endswith('Outlet'):
            checks[patch+'_wall_velocity']=float(np.max(np.linalg.norm(ub,axis=1))) if len(idx) else 0.
        elif mass_average:
            incoming=idx[face['backflow'][idx]]
            if len(incoming):
                reservoir=a['normal'][idx]*(flux['Mass'][idx]/face['rho'][idx]/a['area'][idx])[:,None]
                state=outlet_patch_state(block(utext,patch),velocity,o[idx],face['backflow'][idx],reservoir)
                scale=max(float(np.max(np.linalg.norm(reservoir[face['backflow'][idx]],axis=1))),1e-12)
                checks[patch+'_backflow_velocity_bc']=float(np.max(np.linalg.norm(state['values']-state['expected'],axis=1))/scale)
        if patch.endswith('Terminal'):
            pb=values(block(texts['phiS'],patch),'value',len(idx));target=config.cell_voltage if patch.startswith('cathode') else 0
            checks[patch+'_potential_bc']=float(np.max(np.abs(pb-target))) if len(idx) else 0.
    for key in flux:
        if key=='Volume':continue
        scale=heat_scale if key=='Heat' else feed_scale if key in ('Gas','React') else water_scale
        if key=='Mass':scale=mass_scale
        if key=='Nitrogen':scale=feed_scale;source=f['srcNitrogen']
        else:source=f['src'+('Membrane' if key=='Water' else key)]
        checks['saved_'+key.lower()+'_balance']=float(np.abs(div(flux[key])-v*source).sum()/scale)
    expected_react=np.where(cl,-np.abs(iv)/(np.where(an,2,4)*F),0)
    production=np.where(mat==3,-iv/(2*F),0)
    checks['faraday_reactant']=float(v@np.abs(f['srcReact']-expected_react)/feed_scale)
    checks['total_molar_source']=float(v@np.abs(f['srcGas']-f['srcReact']-f['srcVapor'])/feed_scale)
    checks['total_water_source']=float(v@np.abs(f['srcVapor']+f['srcLiquid']+f['srcMembrane']-production)/water_scale)
    if mass_average:
        expected_mass=np.where(an,.002,.032)*f['srcReact']+MW*f['srcVapor']
        checks['total_mass_source']=float(v@np.abs(f['srcMass']-expected_mass)/mass_scale)
        checks['nitrogen_source_zero']=float(v@np.abs(f['srcNitrogen'])/feed_scale)
        checks['whole_cell_multiphase_mass_source']=abs(float(v@(f['srcMass']+MW*(f['srcLiquid']+f['srcMembrane']))))/mass_scale
        species=np.column_stack((flux['React'],flux['Vapor'],flux['Nitrogen']))
        checks['total_molar_flux']=float(np.max(np.abs(species.sum(axis=1)-flux['Gas']))/feed_scale)
        checks['total_mass_flux']=float(np.max(np.abs(np.sum(face['molar_masses']*species,axis=1)-flux['Mass']))/mass_scale)
        checks['carrier_volume_flux']=float(np.max(np.abs(flux['Volume']-flux['Mass']/face['rho']))/volume_scale)
        sealed=~(gas[o]&(np.where(inter,gas[np.maximum(n,0)],False)|face['inlet']|face['outlet']))
        checks['sealed_mass_flux']=float(np.max(np.abs(flux['Mass'][sealed]))/mass_scale) if np.any(sealed) else 0.
        checks['anode_nitrogen_flux']=float(np.max(np.abs(flux['Nitrogen'][an[o]]))/feed_scale)
    checks['latent_heat_source']=float(v@np.abs(f['srcHeat']-f['heatSource']-f['srcLiquid']*MW*config.latent_heat)/heat_scale)
    checks['current_continuity']=abs(Ia-Ic)/Ic
    checks['anode_composition']=float(np.max(np.abs(yr[gas&an]+yw[gas&an]-1)))
    def diff_flux(k,x,mask):
        return diffusive_flux(a,k,x,mask)
    def adv_flux(q,x,bc):
        result=q*x[np.where((q<0)&inter,n,o)]
        for patch,idx in a['patches'].items():
            if patch.endswith('Inlet'):result[idx]=q[idx]*bc[an[o[idx]].astype(int)]
            elif patch.endswith('Outlet'):result[idx]=q[idx]*np.where(q[idx]>=0,x[o[idx]],bc[an[o[idx]].astype(int)])
            else:result[idx]=0
        return result
    # The water update precedes the final flow update. Its exact base mobility
    # is saved; independently compare it with the final momentum diagonal to
    # verify that this iteration lag has vanished at the accepted steady state.
    mobility=f['liquidBaseMobility'];permeability=np.where(cl,config.permeability_cl,config.permeability_gdl)
    if not np.isfinite(mobility).all() or np.any(mobility[gas]<=0) or np.any(mobility[~gas]!=0):
        raise ValueError('Invalid saved liquid base mobility')
    porous=gas&~channel
    porous_expected=porous_base_mobility(permeability[porous],eps[porous],config.liquid_viscosity,config)
    checks['liquid_porous_mobility']=float(np.max(np.abs(mobility[porous]/porous_expected-1)))
    mu=np.where(an,config.hydrogen_viscosity,config.air_viscosity)
    molar=np.where(an,yr*.002+yw*MW,yr*.032+yw*MW+(1-yr-yw)*.028)
    rho=ct*np.maximum(molar,.002);face_ct=ct[o].copy()
    face_ct[inter]=2/(1/ct[o[inter]]+1/ct[n[inter]])
    carrier_volume=flux['Volume'] if mass_average else flux['Gas']/face_ct
    donor=np.where((carrier_volume<0)&inter,n,o)
    mass=flux['Mass'] if mass_average else flux['Gas']/face_ct*rho[donor]
    diagonal=np.zeros(nc);both=inter&channel[o]&channel[np.maximum(n,0)]
    idx=np.flatnonzero(both);viscous=a['area'][idx]/(a['do'][idx]/mu[o[idx]]+a['dn'][idx]/mu[n[idx]])
    np.add.at(diagonal,o[idx],viscous+np.maximum(mass[idx],0))
    np.add.at(diagonal,n[idx],viscous+np.maximum(-mass[idx],0))
    outlet=np.zeros(nf,dtype=bool)
    for patch,idx in a['patches'].items():
        if patch.endswith('Outlet'):outlet[idx]=True
    for side in (0,1):
        cells=o if side==0 else n
        single=(cells>=0)&channel[np.maximum(cells,0)]&~both;idx=np.flatnonzero(single)
        cc=cells[idx];distance=a['do'][idx] if side==0 else a['dn'][idx]
        viscous=np.where(outlet[idx],0.,mu[cc]*a['area'][idx]/distance)
        np.add.at(diagonal,cc,viscous+np.maximum((1 if side==0 else -1)*mass[idx],0))
    if getattr(config,'momentum_mass_transfer_model','zero_velocity')=='comoving':
        diagonal[channel]-=div(mass)[channel]
    channel_expected=channel_liquid_base_mobility(v[channel],diagonal[channel],mu[channel],config.liquid_viscosity,config)
    checks['liquid_channel_mobility_momentum']=float(np.max(np.abs(mobility[channel]/channel_expected-1)))
    if mass_average:
        momentum=mass_momentum_reconstruction(a,mat,velocity,f['p'],s,mass,face,config,g)
        checks['channel_momentum_constitutive']=momentum['channel_momentum_error']
        for label,mask in (('channel',channel),('darcy',porous)):
            scale=max(float(np.sum(v[mask,None]*np.abs(velocity[mask]))),1e-14)
            checks[label+'_velocity_pressure']=float(np.sum(v[mask,None]*np.abs(velocity[mask]-momentum['velocity'][mask]))/scale)
        checks['mass_pressure_constitutive_divergence']=float(np.abs(div(momentum['mass_flow']-mass)).sum()/mass_scale)
        checks['mass_pressure_constitutive_face']=float(np.max(np.abs(momentum['mass_flow']-mass))/mass_scale)
        pressure_scale=max(float(np.max(np.abs(f['p'][gas]))),1e-8)
        for patch,idx in a['patches'].items():
            if patch.endswith('Outlet'):continue
            take=gas[o[idx]];jj=idx[take]
            if not len(jj):continue
            tangent=a['face_centers'][jj]-a['centers'][o[jj]]-a['do'][jj,None]*a['normal'][jj]
            expected=(f['p'][o[jj]]+np.einsum('ij,ij->i',momentum['pressure_gradient'][o[jj]],tangent)
                      +a['do'][jj]*momentum['pressure_normal'][jj])
            recorded=values(block(texts['p'],patch),'value',len(idx))[take]
            checks[patch+'_pressure_constitutive']=float(np.max(np.abs(recorded-expected))/pressure_scale)
    # Reconstruct the physical liquid flux at final saved fields, including
    # bounded channel dispersion and upwind Darcy relative permeability s^3.
    grad_s=bounded_channel_gradient(a,s,channel)
    capillary=np.zeros(nc)
    capillary[porous]=-config.surface_tension*math.cos(math.radians(config.contact_angle_deg))*np.sqrt(eps[porous]/permeability[porous])
    pc=capillary*(1.417*s-2.120*s*s+1.263*s*s*s);potential=f['p']+pc
    grad_p=least_squares_gradient(a,potential,gas,coefficient=mobility)
    expected=np.zeros(nf);mol_liquid=config.liquid_density/MW
    idx=np.flatnonzero(inter&gas[o]&gas[np.maximum(n,0)])
    owner_tangent=a['face_centers'][idx]-a['centers'][o[idx]]-a['do'][idx,None]*a['normal'][idx]
    neighbour_tangent=a['face_centers'][idx]-a['centers'][n[idx]]+a['dn'][idx,None]*a['normal'][idx]
    in_channel=channel[o[idx]]&channel[n[idx]];jj=idx[in_channel]
    ot=owner_tangent[in_channel];nt=neighbour_tangent[in_channel]
    face_s_o=np.maximum(0.,s[o[jj]]+np.einsum('ij,ij->i',grad_s[o[jj]],ot))
    face_s_n=np.maximum(0.,s[n[jj]]+np.einsum('ij,ij->i',grad_s[n[jj]],nt))
    conductance=config.channel_liquid_dispersion*mol_liquid*a['area'][jj]/(a['do'][jj]+a['dn'][jj])
    expected[jj]=carrier_volume[jj]*mol_liquid*s[donor[jj]]/(1-s[donor[jj]])+conductance*(face_s_o-face_s_n)
    jj=idx[~in_channel];ot=owner_tangent[~in_channel];nt=neighbour_tangent[~in_channel]
    drive=potential[o[jj]]-potential[n[jj]]+np.einsum('ij,ij->i',grad_p[o[jj]],ot)-np.einsum('ij,ij->i',grad_p[n[jj]],nt)
    darcy_donor=np.where(drive>=0,o[jj],n[jj])
    scale=mol_liquid*a['area'][jj]/(a['do'][jj]/mobility[o[jj]]+a['dn'][jj]/mobility[n[jj]])
    expected[jj]=scale*s[darcy_donor]**3*drive
    idx=np.flatnonzero(outlet&gas[o]);expected[idx]=np.maximum(carrier_volume[idx],0)*mol_liquid*s[o[idx]]/(1-s[o[idx]])
    checks['liquid_constitutive_divergence']=float(np.abs(div(expected-flux['Liquid'])).sum()/water_scale)
    checks['liquid_constitutive_face']=float(np.max(np.abs(expected-flux['Liquid']))/water_scale)
    if mass_average:
        base=gas_base_diffusion(a,mat,T,yr,yw,s,config,g)
        transformed=mass_frame_fluxes(mass,face['mole_fractions'],base,face['molar_masses'])
        checks['base_diffusion_molar_sum']=float(np.max(np.abs(base.sum(axis=1)))/feed_scale)
        checks['mass_frame_diffusion_mass_sum']=float(np.max(np.abs(np.sum(transformed['mass_frame_diffusion']*face['molar_masses'],axis=1)))/mass_scale)
        for column,key in enumerate(('React','Vapor','Nitrogen')):
            defect=transformed['species'][:,column]-flux[key]
            scale=water_scale if key=='Vapor' else feed_scale
            checks[key.lower()+'_constitutive_divergence']=float(np.abs(div(defect)).sum()/scale)
            checks[key.lower()+'_constitutive_face']=float(np.max(np.abs(defect))/scale)
    for key,x in (() if mass_average else (('React',yr),('Vapor',yw))):
        nitrogen=np.maximum(1-yr-yw,0)
        numerator=yr+nitrogen if key=='Vapor' else yw+nitrogen
        denominator=(yr/config.oxygen_water_diffusivity+nitrogen/config.nitrogen_water_diffusivity if key=='Vapor'
                     else yw/config.oxygen_water_diffusivity+nitrogen/config.oxygen_nitrogen_diffusivity)
        mixture=np.full(nc,config.oxygen_water_diffusivity)
        np.divide(numerator,denominator,out=mixture,where=denominator>1e-20)
        D=np.where(an,config.hydrogen_diffusivity,mixture)
        k=ct*D*(T/config.diffusion_reference_temperature)**1.5*101325/config.outlet_pressure*(eps*(1-s))**1.5
        bc=np.array([.21,1])*(1-yw_in) if key=='React' else np.array([yw_in,yw_in])
        expected=diff_flux(k,x,gas)+adv_flux(flux['Gas'],x,bc)
        # L1 divergence of the constitutive defect checks local conservation;
        # max face defect guards cancellation of oppositely corrupted faces.
        scale=feed_scale if key=='React' else water_scale
        checks[key.lower()+'_constitutive_divergence']=float(np.abs(div(expected-flux[key])).sum()/scale)
        checks[key.lower()+'_constitutive_face']=float(np.max(np.abs(expected-flux[key]))/scale)
    sigmaS=np.where(np.isin(mat,(0,8)),config.electronic_conductivity_bp,np.where(cl,config.electronic_conductivity_cl,config.electronic_conductivity_gdl))
    sigmaE=proton_conductivity(mat,T,lam,config)
    terminal_fixed=np.zeros(nf,dtype=bool);terminal_bc=np.zeros(nf)
    for patch,potential in (('cathodeTerminal',config.cell_voltage),('anodeTerminal',0)):
        idx=a['patches'][patch];terminal_fixed[idx]=True;terminal_bc[idx]=potential
    qs=diffusive_flux(a,sigmaS,f['phiS'],electronic,terminal_fixed,terminal_bc)
    qe=diff_flux(sigmaE,f['phiE'],ion)
    joule=np.zeros(nc)
    for q,x in ((qs,f['phiS']),(qe,f['phiE'])):
        power=q[inter]*(x[o[inter]]-x[n[inter]])
        joule+=np.bincount(o[inter],weights=power/2,minlength=nc)+np.bincount(n[inter],weights=power/2,minlength=nc)
    for patch,potential in (('cathodeTerminal',config.cell_voltage),('anodeTerminal',0)):
        idx=a['patches'][patch];delta=f['phiS'][o[idx]]-potential
        joule+=np.bincount(o[idx],weights=qs[idx]*delta,minlength=nc)
    current_scale=max(Ic,1e-10)
    checks['electronic_charge_balance']=float(np.abs(div(qs)+iv*v).sum()/current_scale)
    checks['protonic_charge_balance']=float(np.abs(div(qe)-iv*v).sum()/current_scale)
    eta=f['phiS']-f['phiE']-np.where(an,0,config.open_circuit_voltage)
    expected_heat=np.where(cl,iv*eta+np.abs(iv)*.5*(config.thermoneutral_voltage-config.open_circuit_voltage-MW*config.latent_heat/(2*F)),0)+joule/v
    checks['reaction_joule_heat']=float(v@np.abs(expected_heat-f['heatSource'])/heat_scale)
    reaction_voltage=config.thermoneutral_voltage-config.cell_voltage-MW*config.latent_heat/(2*F)
    checks['global_reaction_heat']=abs(float(v@f['heatSource'])-Ic*reaction_voltage)/heat_scale
    # Resolve independently, including old objects in processes that imported
    # the previous kinetics module before this audit code was loaded.
    def concentration_parameter(electrode,parameter):
        value=getattr(config,f'{electrode}_{parameter}',None)
        return getattr(config,parameter) if value is None else value
    an_cref=concentration_parameter('anode','reference_concentration')
    ca_cref=concentration_parameter('cathode','reference_concentration')
    an_gamma=concentration_parameter('anode','concentration_exponent')
    ca_gamma=concentration_parameter('cathode','concentration_exponent')
    cref=np.where(an,an_cref,ca_cref);gamma=np.where(an,an_gamma,ca_gamma)
    pref=np.where(an,config.exchange_current_anode,config.exchange_current_cathode)*np.exp(np.where(an,config.activation_energy_anode,config.activation_energy_cathode)/R*(1/config.kinetic_reference_temperature-1/T))
    an_ox,an_red=transfer_coefficients(config,'anode')
    ca_ox,ca_red=transfer_coefficients(config,'cathode')
    arg_ox=np.where(an,an_ox,ca_ox)*F/(R*T)*eta
    arg_red=-np.where(an,an_red,ca_red)*F/(R*T)*eta
    if max(np.max(np.abs(arg_ox[cl])),np.max(np.abs(arg_red[cl])))>=50:
        raise ValueError('Kinetic exponential limiter is active')
    # Independent NumPy evaluation, without the solver's exponential caps.
    predicted_iv=np.zeros(nc)
    predicted_iv[cl]=pref[cl]*(1-s[cl])**1.5*(ct[cl]*yr[cl]/cref[cl])**gamma[cl]*(np.expm1(arg_ox[cl])-np.expm1(arg_red[cl]))
    checks['butler_volmer']=float(v@np.abs(predicted_iv-iv)/current_scale)
    if prescribed:
        coefficient=config.net_water_transport_coefficient
        expected=coefficient*qe/F
        vapor_source,membrane_source=prescribed_water_sources(mat,iv,coefficient)
        checks['prescribed_hydration']=float(np.max(np.abs(lam-np.where(ion,14.003,0)))/14.003)
        checks['prescribed_no_liquid']=float(np.max(np.abs(s)))
        checks['prescribed_no_phase_change']=float(v@np.abs(f['srcLiquid'])/water_scale)
        checks['prescribed_vapor_source']=float(v@np.abs(vapor_source-f['srcVapor'])/water_scale)
        checks['prescribed_membrane_source']=float(v@np.abs(membrane_source-f['srcMembrane'])/water_scale)
        checks['prescribed_water_face_flux']=float(np.max(np.abs(expected-flux['Water']))/water_scale)
    else:
        cap=config.membrane_dry_density/config.membrane_equivalent_weight*np.where(mat==4,1,config.ionomer_fraction)
        k=cap*config.membrane_diffusivity*np.exp(2416*(1/303-1/T))
        expected=diff_flux(k,lam,ion);idx=np.flatnonzero(inter&ion[o]&ion[np.maximum(n,0)])
        expected[idx]+=2.5*(lam[o[idx]]+lam[n[idx]])/(2*22)*qe[idx]/F
        activity=ct*yw/(np.array([saturation_pressure(t) for t in T])/(R*T))+2*s
        equilibrium=np.array([equilibrium_water(z) for z in activity]);sorption=np.where(cl,cap*config.sorption_rate*(equilibrium-lam),0)
        checks['sorption_closure']=float(v@np.abs(production+sorption-f['srcMembrane'])/water_scale)
        excess=ct*yw-np.array([saturation_pressure(t) for t in T])/(R*T)
        phase=np.where(gas,config.phase_change_rate*eps*np.where(excess>=0,excess,excess*s/(s+1e-4)),0)
        checks['phase_change_closure']=float(v@np.abs(phase-f['srcLiquid'])/water_scale)
    checks['membrane_transport']=float(np.abs(div(expected-flux['Water'])).sum()/water_scale)
    solid_k=np.array([100,0,1.5,1,.2,1,1.5,0,100])[mat]
    conductivity=np.where(gas,(1-eps)*solid_k+eps*((1-s)*np.where(an,.19,.028)+s*config.liquid_conductivity),solid_k)
    carrier=flux['Gas'];donor=np.where((carrier<0)&inter,n,o)
    heat_adv=(sensible_capacity_flow(carrier,flux['Vapor'],flux['Liquid'],heat_model)
              if heat_model=='species_total_flux' else carrier*(29+5*yw[donor])+flux['Liquid']*MW*4180)
    heat_fixed=np.zeros(nf,dtype=bool);heat_bc=np.full(nf,g['temperature_K'])
    for patch,idx in a['patches'].items():
        if not patch.endswith(('Inlet','Outlet')):
            heat_fixed[idx]=True
    expected=diffusive_flux(a,conductivity,T,np.ones(nc,dtype=bool),heat_fixed,heat_bc)+adv_flux(heat_adv,T-g['temperature_K'],np.zeros(2))
    checks['heat_transport']=float(np.abs(div(expected-flux['Heat'])).sum()/heat_scale)
    if heat_model=='species_total_flux':
        checks['heat_constitutive_face']=float(np.max(np.abs(expected-flux['Heat']))/heat_scale)
    in_idx=a['patches']['cathodeInlet'];out_idx=a['patches']['cathodeOutlet']
    pin=values(block(texts['p'],'cathodeInlet'),'value',len(in_idx));pout=values(block(texts['p'],'cathodeOutlet'),'value',len(out_idx))
    for patch in ('cathodeOutlet','anodeOutlet'):
        idx=a['patches'][patch];checks[patch+'_pressure_bc']=float(np.max(np.abs(values(block(texts['p'],patch),'value',len(idx)))))
    dp=float(np.average(pin,weights=a['area'][in_idx])-np.average(pout,weights=a['area'][out_idx]))
    Q=(-float(flux['Volume'][in_idx].sum()) if mass_average else
       -float(flux['Gas'][in_idx].sum())/(config.outlet_pressure/(R*g['temperature_K'])))
    pump=dp*Q;net=config.cell_voltage*Ic-pump
    for patch,anode in (('anodeInlet',True),('cathodeInlet',False)):
        idx=a['patches'][patch];checks[patch+'_flow']=abs(-float(flux['Gas'][idx].sum())/feed(anode)-1)
        if mass_average:
            mean=(1-yw_in)*(.002 if anode else .21*.032+.79*.028)+yw_in*MW
            checks[patch+'_mass_flow']=abs(-float(flux['Mass'][idx].sum())/(feed(anode)*mean)-1)
    if min(dp,Q,config.cell_voltage*Ic)<=0:raise ValueError('Nonpositive output power, pressure drop, or inlet flow')
    for key,value in (('net_power_W',net),('current_cathode_A',Ic),('current_anode_A',Ia),('pressure_drop_Pa',dp),('inlet_flow_m3_s',Q),('pumping_power_W',pump)):
        checks[key+'_history']=abs(value-last[key])/max(abs(value),1e-12)
    if any(not math.isfinite(z) or z>config.balance_tolerance for z in checks.values()):
        raise ValueError('P011 saved-field verification failed: '+repr({k:z for k,z in checks.items() if not math.isfinite(z) or z>config.balance_tolerance}))
    return dict(net_power_W=net,current_cathode_A=Ic,current_anode_A=Ia,pressure_drop_Pa=dp,
        inlet_flow_m3_s=Q,pumping_power_W=pump,mean_membrane_water=float(np.average(lam[mat==4],weights=v[mat==4])),
        mean_cathode_liquid_saturation=float(np.average(s[(mat==2)|(mat==3)],weights=v[(mat==2)|(mat==3)])),
        max_temperature_K=float(T.max()),cells=nc,iteration=int(last['iteration']),checks=checks,
        gas_transport=dict(velocity_frame=frame,sensible_heat_model=heat_model,
            momentum_mass_transfer_model=getattr(config,'momentum_mass_transfer_model','zero_velocity'),
            outlet_backflow_faces=int(np.count_nonzero(face['backflow'])) if mass_average else None,
            outlet_backflow_mass_kg_s=float(-flux['Mass'][face['backflow']].sum()) if mass_average else None,
            independent_momentum_pressure_audit=mass_average),
        audit_scope=('Saved local mass/molar/species and water balances; independently reconstructed mass-frame diffusion, '
            'channel momentum, Darcy velocity, pressure faces/boundaries, liquid carrier and constitutive fluxes; '
            'charge, kinetics, source identities, sensible enthalpy, heat production and objective; plus final solver histories. '
            'No mesh independence or paper validation.' if mass_average else
            'Saved local balances, charge, kinetics, species diffusion/advection, membrane transport, source identities, heat production and objective; momentum and liquid constitutive convergence also require solver histories. No mesh independence or paper validation.'))

def extract_metrics(case,config):
    case=Path(case);mesh_log=(case/'log.checkMesh').read_text()
    if 'Mesh OK.' not in mesh_log or re.search(r'Failed\s+\d+\s+mesh checks',mesh_log):
        raise ValueError('P011 mesh is not qualified')
    manifest=json.loads((case/'case.json').read_text());root=case/'postProcessing/p011'
    status=json.loads((root/'status.json').read_text())
    with (root/'history.csv').open() as stream:rows=[{k:float(v) for k,v in row.items()} for row in csv.DictReader(stream)]
    if len(rows)<5 or any(row['iteration']!=i+1 or not all(math.isfinite(v) for v in row.values()) for i,row in enumerate(rows)):
        raise ValueError('Missing, restarted or nonfinite P011 history')
    last=rows[-1];log=(case/'log.flowfieldP011Foam').read_text();latest=case/str(int(last['iteration']))
    if (status.get('converged') is not True or status.get('cells')!=manifest['cells'] or status.get('processes')!=1
        or status.get('iteration')!=last['iteration'] or not 0 < last['iteration'] <= config.iterations
        or not isinstance(status.get('voltage_V'),(int,float))
        or not math.isclose(status['voltage_V'],config.cell_voltage,rel_tol=5e-6) or 'CONVERGED: P011 full coupled model' not in log
        or not re.search(r'^End\s*$',log,re.M) or 'FOAM FATAL' in log or not latest.is_dir()):
        raise ValueError('P011 has not completed with qualified final fields')
    # The compact C++ status marker has six significant digits; the full
    # history independently qualifies the actual imposed voltage to 1e-12.
    for row in rows[-5:]:
        if (row['iteration']<config.minimum_iterations or abs(row['voltage_V']-config.cell_voltage)>1e-12
            or not 0<=row['field_change']<config.field_tolerance or not 0<=row['charge_residual']<1e-7
            or any(not 0<=row[k]<config.balance_tolerance for k in BALANCES)):
            raise ValueError('Last five P011 iterations fail qualification')
        if getattr(config,'gas_velocity_frame','molar_average')=='mass_average':
            if 'mass_balance' not in row or not 0<=row['mass_balance']<config.balance_tolerance:
                raise ValueError('Last five P011 iterations fail mass-continuity qualification')
    metrics=saved_audit(case,config,last,latest)
    output = config.cell_voltage*metrics['current_cathode_A']
    objective = config.objective_scale*metrics['pumping_power_W']/output
    metrics.update(output_power_W=output, current_density_A_cm2=metrics['current_cathode_A']/40e-6/1e4,
                   power_density_mW_cm2=output/40e-6*.1, pumping_output_ratio=objective/config.objective_scale,
                   paper_objective=objective, paper_validated=False,
                   kinetic_model=kinetic_provenance(config),water_model=water_provenance(config))
    return dict(objective=objective,unpenalized_objective=objective,metrics=metrics,
                objectives=dict(pumping_power_W=metrics['pumping_power_W'],negative_output_power_W=-output),
                constraints={},feasible=True,paper_validated=False)
