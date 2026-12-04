#!/usr/bin/env python3
"""Independent 1D BV/ionic-conduction resolution study; no production edits.

x=0 is the PEM interface; x=L is the gas-side CL boundary. Electronic potential,
hydration, hydrogen concentration and temperature are fixed. The ionic current
entering at x=0 is J; its value at x=L is zero. This isolates anode reaction-layer
resolution and cannot validate the fully coupled three-dimensional PEMFC.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.integrate import solve_bvp, quad
from scipy.optimize import root

F = 96485.33212
R = 8.314462618


def parameters():
    temperature, hydration, ionomer_fraction = 343.14, 6., .3
    relative_humidity = .7586104098903242  # v8 fine CFC ACL volume mean
    t = temperature-273.15
    psat = 101325*10**(-2.1794+.02953*t-9.1837e-5*t*t+1.4454e-7*t*t*t)
    xh2 = 1-relative_humidity*psat/101325
    concentration = 101325*xh2/(R*temperature)
    sigma = (.5139*hydration-.326)*np.exp(1268*(1/303-1/temperature))*ionomer_fraction**1.5
    beta = F/(R*temperature)
    prefactor = 1.05e10*(concentration/40.88)**.5
    penetration = np.sqrt(sigma/(2*prefactor*beta))
    return dict(temperature_K=temperature, hydration=hydration, ionomer_fraction=ionomer_fraction,
                gas_relative_humidity=relative_humidity, hydrogen_concentration_mol_m3=concentration,
                conductivity_S_m=float(sigma), beta_per_V=beta, BV_prefactor_A_m3=prefactor,
                linear_penetration_m=float(penetration), thickness_m=12.9e-6,
                electronic_conductivity_S_m=1250.,
                assumptions='Uniform fixed coefficients; zero liquid saturation; constant electronic potential; symmetric effective BV coefficients 1; ideal interface-imposed current.')


def reference(p, current):
    sigma, beta, pref, delta, length = (p[k] for k in ('conductivity_S_m','beta_per_V',
        'BV_prefactor_A_m3','linear_penetration_m','thickness_m'))
    extent = length/delta
    g = beta*current*delta/sigma
    grid = np.linspace(0, extent, 300)
    guess = np.vstack((g*np.cosh(extent-grid)/np.sinh(extent),
                       -g*np.sinh(extent-grid)/np.sinh(extent)))
    def fun(t,y): return np.vstack((y[1], np.sinh(y[0])))
    def jac(t,y):
        result = np.zeros((2,2,len(t)));result[0,1]=1;result[1,0]=np.cosh(y[0]);return result
    solution = solve_bvp(fun, lambda ya,yb: np.array([ya[1]+g,yb[1]]), grid, guess,
                         fun_jac=jac, tol=1e-10, bc_tol=1e-12, max_nodes=50000)
    if not solution.success: raise RuntimeError(solution.message)
    eta = lambda t: solution.sol(t)[0]/beta
    prime = lambda t: solution.sol(t)[1]/(beta*delta)
    activation = quad(lambda t: 2*pref*np.sinh(beta*eta(t))*eta(t)*delta/current,
                      0, extent, epsabs=1e-12, epsrel=1e-10)[0]
    ohmic = quad(lambda t: sigma*prime(t)**2*delta/current,
                 0, extent, epsabs=1e-12, epsrel=1e-10)[0]
    interface = float(eta(0))
    integrated = quad(lambda t: 2*pref*np.sinh(beta*eta(t))*delta,
                      0, extent, epsabs=1e-8, epsrel=1e-10)[0]
    semi_infinite = 2/beta*np.arcsinh(current*np.sqrt(beta/(8*sigma*pref)))
    assert abs(integrated/current-1)<1e-8
    assert abs(interface-activation-ohmic)<1e-10
    return dict(interface_loss_V=interface, activation_loss_V=activation, ionic_ohmic_loss_V=ohmic,
                semi_infinite_interface_loss_V=float(semi_infinite),
                integrated_current_A_m2=integrated, energy_balance_error_V=interface-activation-ohmic,
                bvp_mesh_nodes=len(solution.x), bvp_max_rms_residual=float(solution.rms_residuals.max())), solution


def finite_volume(p, current, count, expansion, ref):
    sigma, beta, pref, length = (p[k] for k in ('conductivity_S_m','beta_per_V','BV_prefactor_A_m3','thickness_m'))
    widths = expansion**(np.arange(count)/max(count-1,1))
    widths = widths/widths.sum()*length  # smallest cell adjacent to PEM
    centers = np.cumsum(widths)-widths/2
    conductance = sigma/np.diff(centers)
    A = np.zeros((count,count))
    for i,k in enumerate(conductance):
        A[i,i]+=k;A[i+1,i+1]+=k;A[i,i+1]-=k;A[i+1,i]-=k
    rhs = np.zeros(count);rhs[0]=current
    def residual(eta): return (A@eta+2*pref*np.sinh(beta*eta)*widths-rhs)/current
    def jac(eta): return (A+np.diag(2*pref*beta*np.cosh(beta*eta)*widths))/current
    guess = ref.sol(centers/p['linear_penetration_m'])[0]/beta
    sol = root(residual,guess,jac=jac,tol=1e-11)
    if np.max(np.abs(residual(sol.x)))>1e-9: raise RuntimeError(sol.message)
    eta = sol.x
    reaction = 2*pref*np.sinh(beta*eta)*widths
    face_current = conductance*(eta[:-1]-eta[1:])
    activation = float(reaction@eta/current)
    interface_half_cell = current*widths[0]/(2*sigma)
    ohmic = float((face_current**2/conductance).sum()/current+interface_half_cell)
    interface = float(eta[0]+interface_half_cell)
    assert abs(reaction.sum()/current-1)<1e-9
    assert abs(interface-activation-ohmic)<1e-10
    return dict(cells=count, end_to_end_expansion=expansion,
                widths_um=(widths*1e6).tolist(), first_cell_over_penetration=float(widths[0]/p['linear_penetration_m']),
                interface_loss_V=interface, activation_loss_V=activation, ionic_ohmic_loss_V=ohmic,
                first_half_cell_ohmic_loss_V=float(interface_half_cell),
                reaction_fraction=(reaction/current).tolist(),
                cell_overpotentials_V=eta.tolist(),
                integrated_current_A_m2=float(reaction.sum()), energy_balance_error_V=interface-activation-ohmic)


def run():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();p=parameters();cases=[]
    for current in (9147.935114408465,10000.,12021.):
        baseline,ref=reference(p,current)
        fv=[finite_volume(p,current,n,1.,ref) for n in (2,3,4,8,16,64)]
        fv += [finite_volume(p,current,n,8.,ref) for n in (2,3,4,8,16,64)]
        for row in fv:
            row['excess_interface_loss_V']=row['interface_loss_V']-baseline['interface_loss_V']
            row['relative_interface_loss_error']=row['excess_interface_loss_V']/baseline['interface_loss_V']
        cases.append(dict(current_A_m2=current,reference=baseline,finite_volume=fv))
        print(f'J={current/1e4:.6f} A/cm2 BVP interface/activation/ionic {baseline["interface_loss_V"]:.8f} / {baseline["activation_loss_V"]:.8f} / {baseline["ionic_ohmic_loss_V"]:.8f} V')
        for row in fv:
            print(f' n={row["cells"]:2d} ratio={row["end_to_end_expansion"]:g} first={row["widths_um"][0]:.4f}um excess={row["excess_interface_loss_V"]*1000:.5f}mV ionic={row["ionic_ohmic_loss_V"]*1000:.5f}mV')
    result=dict(scope='Independent fixed-coefficient 1D anode reaction-layer verification; no full CFD validation or parameter fit.',
                parameters=p,cases=cases,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    args.output.write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__': run()
