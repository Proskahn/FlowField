#!/usr/bin/env python3
"""Conservative steady gas/water budgets at the reported paper currents.

No CFD is executed. Outlet molar-flow bounds follow from elemental/species
balances. Pressure estimates additionally assume one-pass unidirectional
water transport and local fully developed gas-only rectangular-duct resistance.
Those extra assumptions are explicit; the pressure estimates do not bound an
unknown two-phase model with capillary blockage or internal water circulation.
"""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
R = 8.314462618
F = 96485.33212


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    evidence_path=HERE/'pressure-reconstruction.json'
    evidence=json.loads(evidence_path.read_text())
    by_label={case['label']:case for case in evidence['cases']}
    baseline=by_label['default-CFC-fine']
    case=Path(baseline['case_directory'])
    cfg=json.loads((case/'case.json').read_text())['config']
    geometry=json.loads((case/'design.json').read_text())
    T=cfg['temperature_K'];p=cfg['outlet_pressure'];t=T-273.15
    psat=101325*10**(-2.1794+.02953*t-9.1837e-5*t*t+1.4454e-7*t*t*t)
    water_fraction=cfg['humidity_percent']*.01*psat/p
    Nc=-baseline['ports']['cathodeInlet']['signed_molar_flux_mol_s']
    Na=-baseline['ports']['anodeInlet']['signed_molar_flux_mol_s']
    Wc=Nc*water_fraction;Wa=Na*water_fraction
    oxygen_in=Nc*(1-water_fraction)*.21
    nitrogen_in=Nc*(1-water_fraction)*.79
    ct=p/(R*T)
    rows=[]
    for name in ('CFC','GA','IGA'):
        published=evidence['source_consistency']['paper'][name]
        I=published['j_A_cm2']*1e4*geometry['active_area_m2']
        oxygen_reacted=I/(4*F)
        water_produced=I/(2*F)
        dry_out=nitrogen_in+oxygen_in-oxygen_reacted
        assert dry_out>0 and oxygen_reacted<oxygen_in
        water_all_out=Wc+Wa+water_produced
        max_out=dry_out+water_all_out
        assert abs(max_out-(Nc+Wa+I/(4*F)))<1e-18
        minimum_out=dry_out
        match=by_label['default-'+name+('-medium' if name=='GA' else '-fine')]
        duct_dp=match['local_duct_scale']['constant_inlet_flow_dp_Pa']
        row=dict(design=name, paper_current_density_A_cm2=published['j_A_cm2'],
            reconstructed_active_area_m2=geometry['active_area_m2'],current_A=I,
            oxygen_consumed_mol_s=oxygen_reacted,water_produced_mol_s=water_produced,
            residual_oxygen_mol_s=oxygen_in-oxygen_reacted,
            invariant_nonwater_cathode_outflow_mol_s=dry_out,
            cathode_outlet_gas_molar_bounds_mol_s=[minimum_out,max_out],
            cathode_outlet_gas_volume_bounds_m3_s_at_inlet_T_p=[minimum_out/ct,max_out/ct],
            maximum_cathode_outlet_to_inlet_molar_flow_ratio=max_out/Nc,
            maximum_net_anode_to_cathode_water_mol_s=Wa,
            maximum_net_water_per_proton_mol_mol=Wa/(I/F),
            net_water_coefficient_caveat='Net membrane water flux, not the microscopic electroosmotic drag coefficient. Electroosmotic drag can be larger if diffusion/hydraulic counterflux returns water.',
            conditional_one_pass_local_Poiseuille_upper_estimate_Pa=duct_dp*max_out/Nc,
            fixed_inlet_flow_local_Poiseuille_estimate_Pa=duct_dp,
            paper_pressure_drop_Pa=published['dp_Pa'],
            paper_dp_divided_by_conditional_estimate=published['dp_Pa']/(duct_dp*max_out/Nc),
            saturation_equilibrium_outlet_molar_flow_if_T343p14_mol_s=dry_out/(1-water_fraction))
        rows.append(row)
    report=dict(
        scope='Global steady species/water balance bounds and explicitly conditional hydraulic scale checks; no new CFD or parameter fitting.',
        fixed_feed=dict(T_K=T,p_Pa=p,saturation_pressure_Pa=psat,inlet_water_mole_fraction=water_fraction,
            cathode_total_mol_s=Nc,anode_total_mol_s=Na,cathode_water_mol_s=Wc,anode_water_mol_s=Wa,
            cathode_oxygen_mol_s=oxygen_in,cathode_nitrogen_mol_s=nitrogen_in,
            cathode_volume_m3_s=Nc/ct,anode_volume_m3_s=Na/ct),
        global_assumptions=['Steady state with no accumulation of membrane or liquid water.',
            'Only the recorded humidified gas inlets supply water; no liquid inlet, external hydration reservoir or water crossover through outside walls.',
            'Standard H2+0.5O2 -> H2O electrochemistry; no anode water-generating side reaction or nonwater crossover.',
            'Nonnegative total anode and cathode water outlet fluxes; no water enters through nominal outlets.',
            'The reported currents are integrated over the reconstructed40mm2 repeat active area. Source active area remains a reconstruction assumption.',
            'No vapor saturation cap is imposed for the upper bound. Even supersaturated gas may carry all available water; this makes the upper bound generous.'],
        derivation=dict(
            cathode_dry_out='N2_out=N2_in; O2_out=O2_in-I/(4F). Therefore dry_out=Nc_in-Wc_in-I/(4F).',
            anode_water='Wa_out=Wa_in-Jwater_net, with Wa_out>=0; hence Jwater_net<=Wa_in.',
            cathode_water='Wc_out=Wc_in+I/(2F)+Jwater_net. Vapor_out<=total_water_out.',
            upper_outlet_gas='Nc_gas,out<=dry_out+Wc_in+I/(2F)+Wa_in=Nc_in+I/(4F)+Wa_in.',
            lower_outlet_gas='Nc_gas,out>=dry_out, attained only as an algebraic limit in which all cathode water leaves in liquid form or through the membrane.',
            volume_conversion='Qout=Ngas,out*R*Tout/pout; tabulated Q uses343.14K and101325Pa. Molar bounds do not depend on unknown outlet temperature.',
            saturated_outlet='If outlet vapor is also exactly saturated at343.14K, Nout=dry_out/(1-ywater,sat). This smaller value is conditional and is not imposed in the generous bound.'),
        pressure_scope=dict(
            extra_assumptions='For a one-pass axial channel, require nonnegative downstream total water flux in each electrode and liquid phase, no counterflow/internal water recirculation, constant gas viscosity2e-5Pa.s and prescribed rectangular geometry. Then a bound by the outlet maximum also holds for gas flow on every axial cut.',
            integral='Under local Poiseuille theory, dp=integral_0^L Rprime(x)*Qgas(x) dx. Rprime is positive, so setting Qgas=Qmax along the entire channel bounds this reduced hydraulic functional.',
            omitted='Entrance/inertial effects, porous exchange effects on momentum, changing temperature/viscosity, liquid obstruction, contact-line and capillary stresses are omitted.',
            key_limit='The global outlet bound is not a bound on every local cathode flow if water circulates axially or evaporates upstream and condenses downstream. Global conservation alone does not bound local pressure or interfacial resistance.',
            conclusion='Conservative rerouting of finite inlet/product water cannot triple the net cathode gas outlet flow. Under the additional one-pass gas-only resistance model it cannot reach the paper14.23/16.05Pa either. It does NOT prove that every conservative two-phase model is incapable of those pressure drops; slugs, blockage, capillary stresses or internal circulation require distinct physical evidence and equations.'),
        cases=rows,
        figure9_observable_scope=dict(
            source_pdf='/Users/zhuang/Desktop/Flow_Field/1-s2.0-S0960148126003563-main.pdf',
            source_figure='Page10Figure9(a,b), with explanatory text onpage9.',
            visually_reviewed_full_page=True,
            plot='Velocity is shown on multiple selected transverse channel sections; separate panels(c,d) show the channel/GDL interfaces. The cathode color scale runs0to0.9m/s.',
            text='Page9 calls0.824 and0.909m/s maximum cathode velocities, but neither an exact section coordinate list nor the computational maximum selection/domain is supplied.',
            comparison_limit='Our saved-field maximum is over all cell centers in the cathode channel. The published maximum might refer to displayed sections or a larger selection; equality of observable support is unestablished. Do not interpret the inverse Poiseuille calculation as an exact recovered inlet flow or a strict inconsistency proof.',
            inverse_profile_use='The square-duct inverse-peak result is a conditional order-of-magnitude check requiring a fully developed square profile at the reported maximum location, not a direct measurement of Q.'),
        input_sha256={'pressure-reconstruction.json':sha(evidence_path),'case.json':sha(case/'case.json'),'design.json':sha(case/'design.json')},
        script_sha256=sha(Path(__file__)))
    (HERE/'water-flow-bounds.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    for row in rows:
        print(row['design'],'Qout/Qin <=',row['maximum_cathode_outlet_to_inlet_molar_flow_ratio'],
              'conditional duct dp <=',row['conditional_one_pass_local_Poiseuille_upper_estimate_Pa'])


if __name__=='__main__':
    main()
