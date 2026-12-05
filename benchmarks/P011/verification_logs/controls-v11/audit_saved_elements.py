#!/usr/bin/env python3
"""Supplementary H/O/N atom conservation, including mobile membrane protons.

Read-only: this does not change model fields or the production qualification
schema. Atom flows have units mol-atoms/s, not mass units.
"""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from flowfield.problems.level1_small_continuous.p011.metrics import (
    F, block, diffusive_flux, mesh_arrays, proton_conductivity, values,
)
from flowfield.problems.level1_small_continuous.p011.case import saturation_pressure


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(case):
    case=Path(case).resolve();manifest=json.loads((case/'case.json').read_text())
    config=SimpleNamespace(**manifest['config']);geometry=json.loads((case/'design.json').read_text())
    status=json.loads((case/'postProcessing/p011/status.json').read_text())
    if status['converged'] is not True:raise ValueError('Elemental audit requires converged saved fields')
    latest=case/str(status['iteration']);a=mesh_arrays(case,geometry,config)
    o,n=a['o'],a['n'];internal=n>=0;material=a['material'];nc=len(material);nf=len(o)
    def cell(name):return values((latest/name).read_text(),'internalField',nc)
    def surface(name):
        text=(latest/name).read_text();q=np.zeros(nf);q[:a['ni']]=values(text,'internalField',a['ni'])
        for name,idx in a['patches'].items():q[idx]=values(block(text,name),'value',len(idx))
        return q
    def divergence(q):return np.bincount(o,weights=q,minlength=nc)-np.bincount(n[internal],weights=q[internal],minlength=nc)
    species={name:surface('phi'+name) for name in ('React','Vapor','Liquid','Water','Nitrogen')}
    source={name:cell('src'+name) for name in ('React','Vapor','Liquid','Membrane','Nitrogen')}
    ionic=np.isin(material,(3,4,5));sigma=proton_conductivity(material,cell('T'),cell('lambda'),config)
    proton=diffusive_flux(a,sigma,cell('phiE'),ionic)/F
    anode=material>=5;anode_face=anode[o]
    all_water=species['Vapor']+species['Liquid']+species['Water']
    all_water_source=source['Vapor']+source['Liquid']+source['Membrane']
    atom_flux={
        'H':2*(np.where(anode_face,species['React'],0.)+all_water)+proton,
        'O':2*np.where(anode_face,0.,species['React'])+all_water,
        'N':2*species['Nitrogen'],
    }
    # div(proton)=iVol/F follows from ionic charge conservation. At the anode
    # it balances H2 consumption; at the cathode it balances product-water H.
    atom_source={
        'H':2*(np.where(anode,source['React'],0.)+all_water_source)+cell('iVol')/F,
        'O':2*np.where(anode,0.,source['React'])+all_water_source,
        'N':2*source['Nitrogen'],
    }
    water=geometry['humidity_percent']*.01*saturation_pressure(geometry['temperature_K'])/config.outlet_pressure
    feed_an=config.reference_current_density*geometry['active_area_m2']*config.anode_stoichiometry/(2*F*(1-water))
    feed_ca=config.reference_current_density*geometry['active_area_m2']*geometry['cathode_stoichiometry']/(4*F*.21*(1-water))
    scales={'H':2*feed_an+2*water*feed_ca,'O':water*feed_an+(2*.21*(1-water)+water)*feed_ca,
            'N':2*.79*(1-water)*feed_ca}
    rows={}
    for element,q in atom_flux.items():
        residual=divergence(q);scale=scales[element]
        rows[element]=dict(inlet_atom_flow_mol_s=scale,
            local_L1_flux_defect_relative=float(np.abs(residual).sum()/scale),
            global_external_flux_defect_relative=float(abs(q[~internal].sum())/scale),
            source_identity_L1_relative=float(np.dot(a['volumes'],np.abs(atom_source[element]))/scale),
            source_identity_global_relative=float(abs(np.dot(a['volumes'],atom_source[element]))/scale),
            phase_flux_balance_relative=float(np.abs(residual-a['volumes']*atom_source[element]).sum()/scale))
    omitted_proton=divergence(atom_flux['H']-proton)
    return dict(case_directory=str(case),model_revision=manifest['model_revision'],iteration=status['iteration'],
        supplementary_only=True,production_qualification_schema_changed=False,
        equations={'H':'2*(anode React+Vapor+Liquid+MembraneWater)+ionicCurrent/F',
                   'O':'2*cathode React+Vapor+Liquid+MembraneWater','N':'2*Nitrogen'},
        units='mol-atoms/s for face flux; mol-atoms/(m3 s) for source',
        interpretation='Steady local atom conservation includes proton transport through ionomer. The external proton flux is zero; proton omission therefore breaks local H conservation while potentially leaving the global balance unchanged.',
        atoms=rows,
        hydrogen_without_proton_local_defect_relative=float(np.abs(omitted_proton).sum()/scales['H']),
        hydrogen_proton_external_flow_mol_s=float(proton[~internal].sum()),
        all_local_flux_defects_within_configured_balance_tolerance=all(r['local_L1_flux_defect_relative']<config.balance_tolerance for r in rows.values()),
        configured_balance_tolerance=config.balance_tolerance,
        input_sha256=manifest['input_sha256'],
        saved_field_sha256={str(p.relative_to(case)):sha(p) for p in latest.iterdir() if p.is_file()},
        manifest_sha256=sha(case/'case.json'),result_sha256=sha(case/'result.json'),solver_binary_sha256=sha(case/'bin/flowfieldP011Foam'))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('case',type=Path);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():parser.error('Refusing to overwrite an existing audit')
    report=audit(args.case);args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:report[k] for k in ('atoms','hydrogen_without_proton_local_defect_relative','all_local_flux_defects_within_configured_balance_tolerance')},indent=2))


if __name__=='__main__':main()
