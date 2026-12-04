import json, hashlib, math
from pathlib import Path
import numpy as np
from flowfield.problems.level1_small_continuous.p011.config import TaperedConfig
from flowfield.problems.level1_small_continuous.p011.metrics import mesh_arrays, diffusive_flux, values, block, F, R
from flowfield.problems.level1_small_continuous.p011.case import saturation_pressure

report=json.loads(Path('benchmarks/P011/xia2021-validation.json').read_text())
labels={0:'cathode_plate',1:'cathode_channel',2:'cathode_gdl',3:'cathode_cl',4:'membrane',5:'anode_cl',6:'anode_gdl',7:'anode_channel',8:'anode_plate'}
results=[]
for observation in report['observations']:
 case=Path(observation['case_directory']);manifest=json.loads((case/'case.json').read_text());cfg=TaperedConfig(**manifest['config']);g=json.loads((case/'design.json').read_text())
 final=case/str(observation['iterations']);a=mesh_arrays(case,g,cfg);m=a['material'];v=a['volumes'];o,n=a['o'],a['n'];inter=n>=0;nc=len(m);nf=len(o)
 f={k:values((final/k).read_text(),'internalField',nc) for k in ('T','s','lambda','yr','yw','phiS','phiE','iVol')}
 T,s,lam,yr,yw,ps,pe,iv=(f[k] for k in ('T','s','lambda','yr','yw','phiS','phiE','iVol'))
 ion=np.isin(m,(3,4,5));cl=np.isin(m,(3,5));an=m>=5;electronic=~np.isin(m,(1,4,7))
 I=-v[m==3]@iv[m==3];Ia=v[m==5]@iv[m==5];ct=cfg.outlet_pressure/(R*T)
 sigmaE=np.where(ion,(.5139*lam-.326)*np.exp(1268*(1/303-1/T))*np.where(m==4,1,cfg.ionomer_fraction**1.5),1)
 sigmaS=np.where(np.isin(m,(0,8)),cfg.electronic_conductivity_bp,np.where(cl,cfg.electronic_conductivity_cl,cfg.electronic_conductivity_gdl))
 fixed=np.zeros(nf,dtype=bool);bc=np.zeros(nf)
 for patch,potential in [('cathodeTerminal',cfg.cell_voltage),('anodeTerminal',0)]:
  fixed[a['patches'][patch]]=True;bc[a['patches'][patch]]=potential
 qe=diffusive_flux(a,sigmaE,pe,ion);qs=diffusive_flux(a,sigmaS,ps,electronic,fixed,bc)
 def stats(x,mask,weight=None):
  z=x[mask];w=v[mask] if weight is None else weight[mask]
  return dict(min=float(z.min()),volume_mean=float(np.average(z,weights=w)),max=float(z.max()))
 def dissipation(q,x,k,active,is_electronic=False):
  indices=np.flatnonzero(inter&active[o]&active[np.maximum(n,0)])
  ro=a['do'][indices]/(k[o[indices]]*a['area'][indices]);rn=a['dn'][indices]/(k[n[indices]]*a['area'][indices]);power=q[indices]*(x[o[indices]]-x[n[indices]])
  local=np.bincount(o[indices],weights=power*ro/(ro+rn),minlength=nc)+np.bincount(n[indices],weights=power*rn/(ro+rn),minlength=nc)
  if is_electronic:
   idx=np.flatnonzero(fixed);local+=np.bincount(o[idx],weights=q[idx]*(x[o[idx]]-bc[idx]),minlength=nc)
  return local
 je=dissipation(qe,pe,sigmaE,ion);js=dissipation(qs,ps,sigmaS,electronic,True)
 eta=ps-pe-np.where(an,0,cfg.open_circuit_voltage)
 activation={side:float(np.average(sign*eta[m==mat],weights=np.abs(iv[m==mat])*v[m==mat])) for side,mat,sign in [('anode',5,1),('cathode',3,-1)]}
 ionic={labels[mat]:float(je[m==mat].sum()/I) for mat in (3,4,5)}
 electronic_losses={labels[mat]:float(js[m==mat].sum()/I) for mat in (0,2,3,5,6,8)}
 loss=sum(activation.values())+sum(ionic.values())+sum(electronic_losses.values())
 # CFC is orthogonal: partition q*DeltaPhi by each face's exact half-resistance.
 tangents=a['face_centers']-a['centers'][o]-a['do'][:,None]*a['normal'];max_tangent=float(np.linalg.norm(tangents,axis=1).max())
 interfaces={}
 cap=cfg.membrane_dry_density/cfg.membrane_equivalent_weight*np.where(m==4,1,cfg.ionomer_fraction)
 water_k=cap*cfg.membrane_diffusivity*np.exp(2416*(1/303-1/T))
 water_diff=diffusive_flux(a,water_k,lam,ion)
 water_drag=np.zeros(nf);active=np.flatnonzero(inter&ion[o]&ion[np.maximum(n,0)])
 water_drag[active]=2.5*(lam[o[active]]+lam[n[active]])/(2*22)*qe[active]/F
 for left,right,name in [(3,4,'cathode_cl_membrane'),(4,5,'membrane_anode_cl')]:
  idx=np.flatnonzero(inter&(((m[o]==left)&(m[np.maximum(n,0)]==right))|((m[o]==right)&(m[np.maximum(n,0)]==left))))
  ro=a['do'][idx]/(sigmaE[o[idx]]*a['area'][idx]);facephi=pe[o[idx]]-qe[idx]*ro
  direction=np.where(m[o[idx]]>m[n[idx]],1.,-1.)
  interfaces[name]=dict(diffusive_water_anode_to_cathode_mol_s=float(direction@water_diff[idx]),electroosmotic_water_anode_to_cathode_mol_s=float(direction@water_drag[idx]),net_water_anode_to_cathode_mol_s=float(direction@(water_diff[idx]+water_drag[idx])),area_mean_potential_V=float(np.average(facephi,weights=a['area'][idx])),current_weighted_potential_V=float(np.average(facephi,weights=np.abs(qe[idx]))),current_A=float(np.abs(qe[idx]).sum()),area_m2=float(a['area'][idx].sum()))
 yw_in=g['humidity_percent']*.01*saturation_pressure(g['temperature_K'])/cfg.outlet_pressure
 c_in=.21*(1-yw_in)*cfg.outlet_pressure/(R*g['temperature_K']);h_in=(1-yw_in)*cfg.outlet_pressure/(R*g['temperature_K'])
 oxygen_feed=cfg.reference_current_density*g['active_area_m2']*cfg.cathode_stoichiometry/(4*F)
 hydrogen_feed=cfg.reference_current_density*g['active_area_m2']*cfg.anode_stoichiometry/(2*F)
 # Symmetric-alpha exact fixed-rate diagnostic: replace only concentration,
 # then saturation in kinetic prefactor, holding local T and iVol unchanged.
 mask=m==3;beta=cfg.cathode_reduction_transfer_coefficient*F/(R*T[mask]);jbase=cfg.exchange_current_cathode*np.exp(cfg.activation_energy_cathode/R*(1/cfg.kinetic_reference_temperature-1/T[mask]));gamma=cfg.cathode_concentration_exponent;cref=cfg.cathode_reference_concentration
 conc=ct[mask]*yr[mask];rate=np.abs(iv[mask]);weights=rate*v[mask]
 pref=jbase*(1-s[mask])**1.5*(conc/cref)**gamma
 no_depletion=jbase*(1-s[mask])**1.5*(c_in/cref)**gamma
 no_depletion_dry=jbase*(c_in/cref)**gamma
 etalocal=np.arcsinh(rate/(2*pref))/beta;etafresh=np.arcsinh(rate/(2*no_depletion))/beta;etafreshdry=np.arcsinh(rate/(2*no_depletion_dry))/beta
 lossdiag={key:float(np.average(value,weights=weights)) for key,value in {'concentration_equivalent_V':etalocal-etafresh,'liquid_blockage_equivalent_V':etafresh-etafreshdry,'fresh_inlet_dry_activation_V':etafreshdry,'actual_activation_from_rate_V':etalocal}.items()}
 ionic_asr=sum(ionic.values())/(I/g['active_area_m2']/1e4)
 sourcefiles=[case/'case.json',case/'design.json',*[final/k for k in f]]
 result=dict(label=observation['label'],case_directory=str(case),iteration=observation['iterations'],current_A=float(I),anode_current_A=float(Ia),current_density_A_cm2=float(I/g['active_area_m2']/1e4),power_density_mW_cm2=observation['power_density_mW_cm2'],ionic_area_specific_resistance_ohm_cm2=float(ionic_asr),inlet_oxygen_concentration_mol_m3=c_in,inlet_hydrogen_concentration_mol_m3=h_in,oxygen_feed_mol_s=oxygen_feed,oxygen_utilization=float(I/(4*F*oxygen_feed)),hydrogen_utilization=float(Ia/(2*F*hydrogen_feed)),voltage_budget_V=dict(available=cfg.open_circuit_voltage-cfg.cell_voltage,activation=activation,ionic_ohmic=ionic,electronic_ohmic=electronic_losses,total=float(loss),closure_error=float(loss-(cfg.open_circuit_voltage-cfg.cell_voltage))),kinetic_fixed_rate_diagnostic=lossdiag,interfaces=interfaces,maximum_owner_face_tangent_m=max_tangent,layer_statistics={},source_sha256={str(p.relative_to(case)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sourcefiles})
 for mat in (1,2,3,4,5,6,7):
  mask=m==mat;data={name:stats(f[name],mask) for name in ('T','s','lambda','yr','yw','phiS','phiE')}
  if mat!=4:data['reactant_concentration_mol_m3']=stats(ct*yr,mask)
  if mat in (3,4,5):data['proton_conductivity_S_m']=stats(sigmaE,mask)
  if mat in (3,5):data['activation_abs_V']=stats(abs(eta),mask);data['absolute_current_density_A_m3']=stats(abs(iv),mask)
  result['layer_statistics'][labels[mat]]=data
 results.append(result)
output=dict(scope='Read-only coarse saved-field diagnostic; no new CFD and no model parameter changes. Numerical identity and loss attribution within the reconstructed model, not paper validation.',method='Reaction-weighted activation loss plus ionic/electronic Joule dissipation divided by current. Orthogonal CFC face dissipation partitioned by harmonic half-resistances, including interface halves. Concentration/water penalty is an exact symmetric-BV fixed-rate sensitivity at existing local T; it is not an independently rerun transport-free model.',interpretation=['Cathode activation consumes about 79% of the available voltage; ionic resistance consumes about 20%. This is the implemented physical loss budget, not proof either closure matches the paper.', 'At fixed local reaction rates, restoring inlet oxygen reduces required cathode activation by only 28-29 mV; liquid blockage accounts for about .27 mV. These are diagnostic substitutions, not predicted gains from new CFD.', 'Membrane conductivity has the correct S/m conversion of the commonly used Springer form; no demonstrated factor-of-100 conductivity bug. Hydration and CL ionomer factors remain unverified target inputs.', 'The 0.7 V loss budget closes within 1.6e-7 V, so there is no missing voltage loss or unexplained charge-energy factor in these saved cases.', 'Two coarse CFC profiles do not establish mesh independence, design rankings, or paper replication.'],assumed_closures=['I_ref=10000 A/m2 fixes inlet supply; not specified numerically in Li/Xia','Springer-form sigmaPEM=(0.5139 lambda-0.326) exp[1268(1/303-1/T)] S/m; no full target closure given','CL proton conductivity=sigmaPEM*ionomer_fraction^1.5 with ionomer_fraction=.3','Hydration diffusion/drag/sorption and two-phase laws remain reconstruction assumptions'],results=results)
out=Path('/private/tmp/p011-references/xia-field-diagnosis.json');out.write_text(json.dumps(output,indent=2,allow_nan=False)+'\n')
for r in results:
 print(r['label']);print(json.dumps({k:r[k] for k in ['current_density_A_cm2','oxygen_utilization','voltage_budget_V','kinetic_fixed_rate_diagnostic','interfaces','maximum_owner_face_tangent_m']},indent=2))
 for layer in ('membrane','cathode_cl','anode_cl'):
  print(layer, {k:r['layer_statistics'][layer][k] for k in ('T','lambda','proton_conductivity_S_m','s')})
print(out)
