"""Qualification from histories AND independent saved finite-volume fields.

All area integrals are per metre depth. This verifies the reconstructed model;
it does not turn its estimated inputs into a quantitative paper validation.
"""
import csv
import json
import math
from pathlib import Path
import re
from ..p007.metrics import values, block
from ...level1_small_continuous.p009.verification import mesh_list

COLUMNS=('iteration,heat_transfer,dissipation,pumping_power,inlet_flow,outlet_flow,pressure_drop,'
         'volume_error,local_continuity,momentum_residual,energy_balance,field_change,min_T,max_T,volume_fraction').split(',')
BALANCES=('volume_error','local_continuity','momentum_residual','energy_balance')


def scalarize(heat,dissipation,volume,config):
    if not all(math.isfinite(v) for v in (heat,dissipation,volume)) or min(heat,dissipation)<=0 or not 0<=volume<=1+1e-12:
        raise ValueError('Invalid physical objectives')
    w1,w2=config.weights
    raw=-w1*heat/config.heat_scale+w2*dissipation/config.dissipation_scale
    g=volume-config.volume_limit
    return dict(objective=raw+config.volume_penalty*max(g,0),unpenalized_objective=raw,
        objectives=dict(negative_heat_transfer=-heat,dissipation=dissipation),
        constraints=dict(fluid_volume=g),feasible=g<=1e-12)


def verify_saved(case,config,latest,geometry,last):
    import numpy as np
    poly=case/'constant/polyMesh';n=len(geometry['indicator'])
    owner=mesh_list(poly/'owner',int);nei=mesh_list(poly/'neighbour',int);ni=len(nei)
    raw=mesh_list(poly/'faces',int,5);points=mesh_list(poly/'points',float,3)
    if not np.all(raw[:,0]==4):raise ValueError('Expected Cartesian quadrilateral faces')
    xyz=points[raw[:,1:]];fc=xyz.mean(axis=1)
    sf=.5*np.sum(np.cross(xyz,np.roll(xyz,-1,axis=1)),axis=1);area=np.linalg.norm(sf,axis=1)
    if len(owner)!=len(sf) or min(owner)<0 or max(owner)>=n or min(nei)<0 or max(nei)>=n:
        raise ValueError('Invalid saved mesh addressing')
    lo=np.full((n,3),np.inf);hi=np.full((n,3),-np.inf)
    np.minimum.at(lo,owner,xyz.min(axis=1));np.maximum.at(hi,owner,xyz.max(axis=1))
    np.minimum.at(lo,nei,xyz[:ni].min(axis=1));np.maximum.at(hi,nei,xyz[:ni].max(axis=1))
    centers=(lo+hi)/2;vol=np.prod(hi-lo,axis=1);depth=config.depth
    if np.any(vol<=0) or not np.allclose(vol/depth,geometry['cell_areas'],rtol=1e-10):
        raise ValueError('Saved mesh volumes differ from design')
    texts={k:(latest/k).read_text() for k in ('T','p','U','gamma','brinkman','conductivity','designMask','phi')}
    f={k:values(texts[k],'internalField',n,3 if k=='U' else 1) for k in texts if k!='phi'}
    dimensions={'p':(0,2,-2,0,0,0,0),'U':(0,1,-1,0,0,0,0),'T':(0,0,0,1,0,0,0),
        'gamma':(0,0,0,0,0,0,0),'brinkman':(0,0,-1,0,0,0,0),
        'conductivity':(1,1,-3,-1,0,0,0),'designMask':(0,0,0,0,0,0,0),'phi':(0,3,-1,0,0,0,0)}
    for key,expected in dimensions.items():
        match=re.search(r'dimensions\s*\[([^]]+)\]',texts[key])
        if not match or tuple(float(v) for v in match[1].split())!=expected:
            raise ValueError('Unexpected physical dimensions for saved '+key)
    for key,stored in (('gamma','indicator'),('brinkman','brinkman'),('conductivity','conductivity'),('designMask','design_mask')):
        if not np.allclose(f[key],geometry[stored],rtol=1e-11,atol=1e-12):raise ValueError('Saved material differs from design: '+key)
    T,U,p,gamma,alpha,k,mask=(f[s] for s in ('T','U','p','gamma','brinkman','conductivity','designMask'))
    if min(T)<config.inlet_temperature-1e-7 or max(T)>config.source_temperature+1e-7:
        raise ValueError('Temperature outside inlet/source bounds')
    flux=np.zeros(len(owner));flux[:ni]=values(texts['phi'],'internalField',ni)
    uf=np.zeros((len(owner),3));tf=np.zeros(len(owner));pf=np.zeros(len(owner))
    patches={};boundary=(poly/'boundary').read_text();coverage=np.zeros(len(owner)-ni,dtype=int)
    for patch in ('inlet','outlet','walls','frontBack'):
        b=block(boundary,patch);count=int(re.search(r'nFaces\s+(\d+)',b)[1]);start=int(re.search(r'startFace\s+(\d+)',b)[1]);idx=np.arange(start,start+count)
        if start<ni or start+count>len(owner):raise ValueError('Invalid patch range')
        coverage[idx-ni]+=1;patches[patch]=idx
        if patch=='frontBack':
            # Empty patches have no scalar/vector values; lateral z gradients vanish.
            uf[idx]=U[owner[idx]];tf[idx]=T[owner[idx]];pf[idx]=p[owner[idx]]
            continue
        flux[idx]=values(block(texts['phi'],patch),'value',count)
        for name,dest in (('U',uf),('T',tf),('p',pf)):
            bfield=block(texts[name],patch)
            dest[idx]=f[name][owner[idx]] if 'zeroGradient' in bfield else values(bfield,'value',count,3 if name=='U' else 1)
    if not np.all(coverage==1):raise ValueError('Incomplete boundary coverage')
    o=owner[:ni];d0=np.linalg.norm(fc[:ni]-centers[o],axis=1);d1=np.linalg.norm(fc[:ni]-centers[nei],axis=1)
    weight=d1/(d0+d1)
    uf[:ni]=weight[:,None]*U[o]+(1-weight[:,None])*U[nei]
    tf[:ni]=weight*T[o]+(1-weight)*T[nei]
    pf[:ni]=weight*p[o]+(1-weight)*p[nei]
    grad=np.zeros((n,3,3));terms=sf[:,:,None]*uf[:,None,:]
    np.add.at(grad,owner,terms);np.add.at(grad,nei,-terms[:ni]);grad/=vol[:,None,None]
    strain=grad+grad.swapaxes(-1,-2)
    diss=float(np.sum(mask*(config.dynamic_viscosity*.5*np.sum(strain*strain,axis=(1,2))+config.density*alpha*np.sum(U*U,axis=1))*vol)/depth)
    source=mask*(1-gamma)*config.heat_coefficient*(config.source_temperature-T)
    heat=float(source@vol/depth);fraction=float((mask*gamma)@vol/(mask@vol))
    inlet,outlet=patches['inlet'],patches['outlet']
    qi=-float(flux[inlet].sum())/depth;qo=float(flux[outlet].sum())/depth
    dp=config.density*(float(pf[inlet]@area[inlet]/area[inlet].sum())-float(pf[outlet]@area[outlet]/area[outlet].sum()))
    power=-config.density*float(pf[inlet]@flux[inlet]+pf[outlet]@flux[outlet])/depth
    if min(qi,qo,dp,power,heat,diss)<=0:raise ValueError('Nonpositive flow, heat, pressure or dissipation')
    net=np.bincount(owner,weights=flux,minlength=n)-np.bincount(nei,weights=flux[:ni],minlength=n)
    advflux=flux*tf;advflux[:ni]=flux[:ni]*np.where(flux[:ni]>=0,T[o],T[nei])
    adv=np.bincount(owner,weights=advflux,minlength=n)-np.bincount(nei,weights=advflux[:ni],minlength=n)
    kface=weight*k[o]+(1-weight)*k[nei]
    diff_flux=np.zeros(len(owner));diff_flux[:ni]=kface*area[:ni]/(d0+d1)*(T[nei]-T[o])
    diff_flux[inlet]=k[owner[inlet]]*area[inlet]/np.linalg.norm(fc[inlet]-centers[owner[inlet]],axis=1)*(tf[inlet]-T[owner[inlet]])
    diff=np.bincount(owner,weights=diff_flux,minlength=n)-np.bincount(nei,weights=diff_flux[:ni],minlength=n)
    energy=config.density*config.specific_heat*gamma*adv-diff-source*vol
    # Independently reassemble the unrelaxed NS-Brinkman equation. The
    # diagnostic in the solver history alone cannot detect a stale/corrupted
    # interior pressure field, which does not affect the port observables.
    adv_u_flux=flux[:,None]*uf
    adv_u_flux[:ni]=flux[:ni,None]*np.where(flux[:ni,None]>=0,U[o],U[nei])
    adv_u=np.zeros((n,3))
    np.add.at(adv_u,owner,adv_u_flux);np.add.at(adv_u,nei,-adv_u_flux[:ni])
    nu=config.dynamic_viscosity/config.density
    diff_u_flux=np.zeros((len(owner),3))
    diff_u_flux[:ni]=nu*(area[:ni]/(d0+d1))[:,None]*(U[nei]-U[o])
    for patch in ('inlet','walls'):
        idx=patches[patch]
        distance=np.linalg.norm(fc[idx]-centers[owner[idx]],axis=1)
        diff_u_flux[idx]=nu*(area[idx]/distance)[:,None]*(uf[idx]-U[owner[idx]])
    diff_u=np.zeros((n,3))
    np.add.at(diff_u,owner,diff_u_flux);np.add.at(diff_u,nei,-diff_u_flux[:ni])
    pressure_force=np.zeros((n,3))
    np.add.at(pressure_force,owner,pf[:,None]*sf)
    np.add.at(pressure_force,nei,-pf[:ni,None]*sf[:ni])
    drag=alpha[:,None]*U*vol[:,None]
    momentum=adv_u-diff_u+drag+pressure_force
    momentum_scale=float(np.linalg.norm(pressure_force,axis=1).sum()+np.linalg.norm(drag,axis=1).sum())
    imposed=config.inlet_speed*area[inlet].sum()/depth
    def rel(a,b):return abs(a-b)/max(abs(a),1e-30)
    checks=dict(saved_local_continuity=float(np.abs(net).sum())/(qi*depth),
        saved_energy_balance=float(np.abs(energy).sum())/(heat*depth),
        saved_momentum_residual=float(np.linalg.norm(momentum,axis=1).sum())/max(momentum_scale,1e-30),
        global_mass_error=abs(qi-qo)/qi,imposed_flow_error=rel(qi,imposed),
        sealed_wall_flux=float(np.abs(flux[patches['walls']]).sum())/(qi*depth),
        outlet_backflow=float(np.maximum(-flux[outlet],0).sum())/(qi*depth),
        wall_velocity_error=float(np.max(np.linalg.norm(uf[patches['walls']],axis=1)))/config.inlet_speed,
        inlet_flux_error=float(np.abs(flux[inlet]-np.sum(uf[inlet]*sf[inlet],axis=1)).sum())/(qi*depth),
        inlet_temperature_error=float(np.max(np.abs(tf[inlet]-config.inlet_temperature)))/(config.source_temperature-config.inlet_temperature),
        inlet_velocity_error=float(np.max(np.linalg.norm(uf[inlet]+config.inlet_speed*sf[inlet]/area[inlet,None],axis=1)))/config.inlet_speed,
        heat_history_error=rel(heat,last['heat_transfer']),dissipation_history_error=rel(diss,last['dissipation']),
        power_history_error=rel(power,last['pumping_power']),pressure_history_error=rel(dp,last['pressure_drop']),
        flow_history_error=rel(qi,last['inlet_flow']),volume_history_error=abs(fraction-last['volume_fraction']),
        temperature_history_error=max(abs(min(T)-last['min_T']),abs(max(T)-last['max_T']))/(config.source_temperature-config.inlet_temperature),
        outlet_pressure=float(np.max(np.abs(pf[outlet]))))
    if any(not math.isfinite(v) or v>config.balance_tolerance for v in checks.values()):
        raise ValueError('P012 saved-field verification failed: '+str(checks))
    return dict(heat_transfer=heat,dissipation=diss,inlet_flow=qi,outlet_flow=qo,pressure_drop=dp,
        pumping_power=power,volume_fraction=fraction,min_temperature=float(min(T)),max_temperature=float(max(T)),
        iteration=int(last['iteration']),cells=n,checks=checks,
        units=dict(heat_transfer='W/m',dissipation='W/m',inlet_flow='m2/s',pressure_drop='Pa',pumping_power='W/m',temperature='K'))


def extract_metrics(case,config):
    case=Path(case);manifest=json.loads((case/'case.json').read_text())
    status=json.loads((case/'postProcessing/p012/status.json').read_text())
    with (case/'postProcessing/p012/history.csv').open() as stream:
        reader=csv.DictReader(stream)
        if reader.fieldnames!=COLUMNS:raise ValueError('Unexpected P012 history columns')
        rows=[{k:float(v) for k,v in r.items()} for r in reader]
    if len(rows)<5 or any(r['iteration']!=i+1 or not all(math.isfinite(v) for v in r.values()) for i,r in enumerate(rows)):
        raise ValueError('Missing, restarted or nonfinite history')
    last=rows[-1];log=(case/'log.flowfieldP012Foam').read_text()
    times=[p for p in case.iterdir() if p.is_dir() and re.fullmatch(r'\d+(?:\.\d+)?',p.name)]
    latest=max(times,key=lambda p:float(p.name))
    meshlog=(case/'log.checkMesh').read_text()
    if 'Mesh OK.' not in meshlog or re.search(r'Failed\s+\d+\s+mesh checks',meshlog):raise ValueError('Mesh failed qualification')
    if (status.get('converged') is not True or status.get('processes')!=1 or status.get('cells')!=manifest['cells']
        or status.get('iteration')!=last['iteration'] or float(latest.name)!=last['iteration']
        or 'CONVERGED: P012 flow and heat qualified.' not in log or not re.search(r'^End\s*$',log,re.M)):
        raise ValueError('P012 is unconverged, stale or missing final fields')
    for row in rows[-5:]:
        if row['iteration']<30 or not 0<=row['field_change']<config.outer_tolerance or any(not 0<=row[k]<config.balance_tolerance for k in BALANCES):
            raise ValueError('Last five iterations fail qualification')
    geometry=json.loads((case/'design.json').read_text())
    metrics=verify_saved(case,config,latest,geometry,last)
    result=scalarize(metrics['heat_transfer'],metrics['dissipation'],metrics['volume_fraction'],config)
    result['metrics']=metrics
    return result
