"""Independent Python checks of mass-frame transport and saved momentum fields."""
from types import SimpleNamespace
import unittest

import numpy as np

from flowfield.problems.level1_small_continuous.p011.case import saturation_pressure
from flowfield.problems.level1_small_continuous.p011.metrics import (
    F, R, gas_face_state, least_squares_gradient, mass_frame_fluxes,
    mass_momentum_reconstruction, outlet_patch_state, sensible_capacity_flow,
)
from test_p011_metrics import bricks


def duct(shape=(3,1,1)):
    a=bricks(shape)
    outer=a['n']<0
    inlet=outer&(a['normal'][:,0]<-.9)
    outlet=outer&(a['normal'][:,0]>.9)
    a['patches']={'cathodeInlet':np.flatnonzero(inlet),
                  'cathodeOutlet':np.flatnonzero(outlet),
                  'walls':np.flatnonzero(outer&~inlet&~outlet)}
    return a


def state_config(speed=1., viscosity=.2):
    temperature=343.14;pressure=101325.;humidity=50.
    water=humidity*.01*saturation_pressure(temperature)/pressure
    ct=pressure/(R*temperature)
    config=SimpleNamespace(outlet_pressure=pressure,reference_current_density=speed*ct*4*F*(1-water)*.21/2,
        anode_stoichiometry=2.,hydrogen_viscosity=viscosity,air_viscosity=viscosity,
        velocity_relaxation=.5,momentum_interpolation_model='physical_diagonal',
        momentum_mass_transfer_model='comoving',porous_mobility_model='darcy_superficial',
        cl_porosity=.3,permeability_gdl=viscosity,permeability_cl=2*viscosity)
    geometry=dict(temperature_K=temperature,humidity_percent=humidity,active_area_m2=1.,
                  cathode_stoichiometry=2.,gdl_porosity=.4)
    return config,geometry


class P011MassAuditTests(unittest.TestCase):
    def test_binary_counterdiffusion_has_nonzero_molar_flow_at_zero_mass_flow(self):
        x=np.array([[.5,.5,0.]])
        base=np.array([[1.,-1.,0.]])
        result=mass_frame_fluxes(np.array([0.]),x,base,np.array([.002,.018,.028]))
        # Analytic barycentric binary conversion: unequal species molar flows
        # carry equal and opposite mass. Molar flow is not the carrier flow.
        np.testing.assert_allclose(result['species'],[[1.8,-.2,0.]],atol=1e-14)
        np.testing.assert_allclose(result['total_molar'],[1.6],atol=1e-14)
        np.testing.assert_allclose(result['species']@np.array([.002,.018,.028]),0.,atol=1e-16)
        np.testing.assert_allclose(result['mass_frame_diffusion']@np.array([.002,.018,.028]),0.,atol=1e-16)

    def test_ternary_species_close_both_weighted_mass_and_molar_sources(self):
        x=np.array([[.2,.3,.5],[.4,.1,.5]])
        base=np.array([[-.7,.3,.4],[.6,-.2,-.4]])
        masses=np.array([.032,.018,.028]);flow=np.array([.02,-.01])
        result=mass_frame_fluxes(flow,x,base,masses)
        np.testing.assert_allclose(result['species']@masses,flow,atol=1e-16)
        np.testing.assert_allclose(result['mass_frame_diffusion']@masses,0,atol=1e-16)
        expected=(flow-base@masses)/(x@masses)
        np.testing.assert_allclose(result['total_molar'],expected,rtol=1e-14)
        # A zero-gradient mixture reduces exactly to mass-fraction advection.
        uniform=mass_frame_fluxes(flow,x,np.zeros_like(base),masses)
        np.testing.assert_allclose(uniform['species'],x*(flow/(x@masses))[:,None])

    def test_face_composition_uses_mass_donor_and_reservoir_state(self):
        a=duct((2,1,1));config,g=state_config()
        nf=len(a['o']);flow=np.ones(nf);inside=a['n']>=0
        flow[inside]=-.01
        flow[a['patches']['cathodeInlet']]=-.2
        flow[a['patches']['cathodeOutlet']]=-.3
        yr=np.array([.1,.4]);yw=np.array([.2,.3]);temperature=np.array([330.,360.])
        face=gas_face_state(a,np.ones(2,dtype=int),temperature,yr,yw,flow,config,g)
        np.testing.assert_allclose(face['mole_fractions'][inside],[[.4,.3,.3]])
        np.testing.assert_allclose(face['ct'][inside],2/(R*temperature.sum()/config.outlet_pressure))
        water=g['humidity_percent']*.01*saturation_pressure(g['temperature_K'])/config.outlet_pressure
        feed=np.array([.21*(1-water),water,.79*(1-water)])
        ports=np.r_[a['patches']['cathodeInlet'],a['patches']['cathodeOutlet']]
        np.testing.assert_allclose(face['mole_fractions'][ports],np.tile(feed,(len(ports),1)))
        np.testing.assert_allclose(face['ct'][ports],config.outlet_pressure/(R*g['temperature_K']))
        self.assertEqual(np.count_nonzero(face['backflow']),1)
        flow[a['patches']['cathodeOutlet']]=.3
        out=gas_face_state(a,np.ones(2,dtype=int),temperature,yr,yw,flow,config,g)
        np.testing.assert_allclose(out['mole_fractions'][a['patches']['cathodeOutlet']],[[.4,.3,.3]])
        np.testing.assert_allclose(out['ct'][a['patches']['cathodeOutlet']],config.outlet_pressure/(R*360.))

    def test_fixed_internal_interface_and_prescribed_normal_gradient_are_reconstructed(self):
        a=bricks((2,2,2),lambda x:np.array([x[0]+.3*x[2],x[1]-.2*x[2],x[2]]))
        grad=np.array([.4,-.7,1.3]);value=2+a['centers']@grad;bc=2+a['face_centers']@grad
        normal=a['normal']@grad
        for parity in (0,1):
            active=np.arange(8)%2==parity
            fixed=a['n']>=0  # one-active internal faces, both possible owner sides
            result=least_squares_gradient(a,value,active,fixed,bc,normal_derivative=normal)
            np.testing.assert_allclose(result[active],np.tile(grad,(4,1)),atol=1e-14)
            np.testing.assert_array_equal(result[~active],0.)
        wrong=least_squares_gradient(a,value,np.arange(8)%2==0)
        self.assertGreater(np.max(np.abs(wrong[np.arange(8)%2==0]-grad)),.2)

    def test_discrete_channel_manufacture_reconstructs_momentum_pressure_and_no_slip(self):
        # Constant cell velocity in a one-cell transverse duct has four
        # no-slip wall conductances 2*mu each. The exact DISCRETE pressure
        # gradient is -8*mu*U; this is not a resolved Poiseuille continuum test.
        a=duct();config,g=state_config(speed=.7,viscosity=.2);nc=3;nf=len(a['o'])
        velocity=np.tile([.7,0.,0.],(nc,1));pressure=8*.2*.7*(3-a['centers'][:,0])
        mass=.7*a['area_vectors'][:,0]
        face=dict(rho=np.ones(nf),cell_rho=np.ones(nc),
                  inlet=np.isin(np.arange(nf),a['patches']['cathodeInlet']),
                  outlet=np.isin(np.arange(nf),a['patches']['cathodeOutlet']),backflow=np.zeros(nf,dtype=bool))
        result=mass_momentum_reconstruction(a,np.ones(nc,dtype=int),velocity,pressure,np.zeros(nc),mass,face,config,g)
        self.assertLess(result['channel_momentum_error'],2e-15)
        np.testing.assert_allclose(result['velocity'],velocity,atol=5e-15)
        np.testing.assert_allclose(result['mass_flow'],mass,atol=5e-15)
        np.testing.assert_allclose(result['pressure_gradient'],np.tile([-8*.2*.7,0.,0.],(nc,1)),atol=5e-15)
        damaged=pressure.copy();damaged[1]+=.01
        corrupted=mass_momentum_reconstruction(a,np.ones(nc,dtype=int),velocity,damaged,np.zeros(nc),mass,face,config,g)
        self.assertGreater(np.max(np.abs(corrupted['mass_flow']-mass)),1e-4)
        self.assertGreater(corrupted['channel_momentum_error'],1e-4)

    def test_heterogeneous_darcy_pressure_uses_harmonic_cell_density_times_mobility(self):
        a=duct((2,1,1));config,g=state_config(speed=1.);nf=len(a['o'])
        # rho=(1,4), mobility=(1,2), hence Gamma=(1,8). Unit mass
        # flow needs gradients (-1,-1/8), while U=(1,1/4).
        mat=np.array([2,3]);velocity=np.array([[1.,0.,0.],[.25,0.,0.]])
        pressure=np.array([.625,.0625]);mass=a['area_vectors'][:,0].copy()
        density=np.full(nf,1.6);density[a['patches']['cathodeInlet']]=1.;density[a['patches']['cathodeOutlet']]=4.
        face=dict(rho=density,cell_rho=np.array([1.,4.]),
                  inlet=np.isin(np.arange(nf),a['patches']['cathodeInlet']),
                  outlet=np.isin(np.arange(nf),a['patches']['cathodeOutlet']),backflow=np.zeros(nf,dtype=bool))
        result=mass_momentum_reconstruction(a,mat,velocity,pressure,np.zeros(2),mass,face,config,g)
        np.testing.assert_allclose(result['mass_flow'],mass,atol=1e-14)
        np.testing.assert_allclose(result['velocity'],velocity,atol=1e-14)
        np.testing.assert_allclose(result['pressure_gradient'],[[-1,0,0],[-.125,0,0]],atol=1e-14)
        # Multiplying the old volume coefficient by a harmonic face density
        # is NOT equivalent when both density and mobility jump.
        wrong=1.6/(.5/1+.5/2)*(pressure[0]-pressure[1])
        self.assertGreater(abs(wrong-1),.1)

    def test_outlet_backflow_and_comoving_diagonal_are_explicit(self):
        a=duct((1,1,1));config,g=state_config(speed=.7,viscosity=.2);nf=len(a['o'])
        mass=np.zeros(nf);mass[a['patches']['cathodeInlet']]=-.7
        mass[a['patches']['cathodeOutlet']]=-.2
        outlet=np.isin(np.arange(nf),a['patches']['cathodeOutlet'])
        face=dict(rho=np.ones(nf),cell_rho=np.ones(1),
                  inlet=np.isin(np.arange(nf),a['patches']['cathodeInlet']),
                  outlet=outlet,backflow=outlet.copy())
        result=mass_momentum_reconstruction(a,np.ones(1,dtype=int),np.array([[.4,.2,.3]]),
            np.zeros(1),np.zeros(1),mass,face,config,g)
        np.testing.assert_allclose(result['velocity_bc'][outlet],[[-.2,0.,0.]],atol=1e-14)
        # Five no-slip/Dirichlet faces each contribute mu/(half cell);
        # outlet viscosity is zero. Subtracting div(F) adds .7+.2 kg/s.
        np.testing.assert_allclose(result['diagonal'],[10*.2+.9],atol=1e-14)
        config.momentum_mass_transfer_model='zero_velocity'
        historical_source=mass_momentum_reconstruction(a,np.ones(1,dtype=int),np.array([[.4,.2,.3]]),
            np.zeros(1),np.zeros(1),mass,face,config,g)
        np.testing.assert_allclose(historical_source['diagonal'],[10*.2],atol=1e-14)

    def test_zero_gradient_serialization_does_not_replace_reservoir_inflow_states(self):
        raw='type zeroGradient;'
        owners=np.array([0,1]);incoming=np.array([True,False])
        velocity=np.array([[.4,.2,.3],[.6,0.,0.]])
        reservoir=np.array([[-.2,0.,0.],[.6,0.,0.]])
        state=outlet_patch_state(raw,velocity,owners,incoming,reservoir)
        self.assertFalse(state['serialized'])
        np.testing.assert_array_equal(state['values'],velocity)
        np.testing.assert_array_equal(state['values'],state['expected'])
        self.assertFalse(np.array_equal(state['values'][0],reservoir[0]))
        temperature=outlet_patch_state(raw,np.array([350.,351.]),owners,incoming,343.14)
        np.testing.assert_array_equal(temperature['values'],[350.,351.])
        np.testing.assert_array_equal(temperature['values'],temperature['expected'])
        # An explicitly serialized reservoir override is a distinct valid
        # output representation; the incoming momentum operator is tested
        # independently above, with velocity (-.2,0,0), never (.4,.2,.3).
        written='type calculated; value nonuniform List<vector> 2 ((-.2 0 0) (.6 0 0));'
        state=outlet_patch_state(written,velocity,owners,incoming,reservoir)
        self.assertTrue(state['serialized'])
        np.testing.assert_array_equal(state['values'],state['expected'])
        with self.assertRaisesRegex(ValueError,'zeroGradient'):
            outlet_patch_state('type calculated;',velocity,owners,incoming,reservoir)

    def test_species_diffusion_carries_sensible_enthalpy_and_obeys_reference_shift(self):
        # Equimolar counterdiffusion at zero net molar flow transports heat
        # because vapor and reactant have different molar heat capacities.
        capacity=sensible_capacity_flow(np.array([0.]),np.array([.2]),np.array([0.]),'species_total_flux')
        np.testing.assert_allclose(capacity,[1.])
        temperature=350.;reference=340.;shift=7.
        heat=capacity*(temperature-reference)
        np.testing.assert_allclose(heat,[10.])
        np.testing.assert_allclose(capacity*(temperature-reference-shift),heat-shift*capacity)
        liquid=sensible_capacity_flow(np.array([1.]),np.array([.2]),np.array([.01]),'species_total_flux')
        np.testing.assert_allclose(liquid,[29+1+.01*.018*4180])


if __name__=='__main__':
    unittest.main()
