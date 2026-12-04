# Supplemental water budget and velocity-observable scope

This calculation uses the unchanged feed and the paper's reported currents.
It executes no CFD and changes no model parameters. Reproduce it with:

```bash
.venv/bin/python benchmarks/P011/verification_logs/pressure-definition-reconstruction-v9/water_flow_bounds.py
```

## A global bound independent of the water-routing closure

At 343.14 K, the configured saturation correlation gives an inlet water mole
fraction of 0.306964. The conserved inlet fluxes are:

| Quantity | mol/s |
|---|---:|
| Cathode total gas, Nc | 1.424274925e-5 |
| Anode total gas | 5.981954684e-6 |
| Cathode incoming water, Wc | 4.372016241e-6 |
| Anode incoming water, Wa | 1.836246821e-6 |

Let `Jw` denote net membrane water transport from anode to cathode. At steady
state, with no external water reservoir, no liquid inlet, no water accumulation
and no water entering through nominal outlets:

```
anode water out = Wa - Jw >= 0
therefore Jw <= Wa.

cathode dry gas out = Nc - Wc - I/(4F)
cathode total water out = Wc + I/(2F) + Jw
cathode vapor out <= cathode total water out

Nc - Wc - I/(4F) <= cathode gas out <= Nc + I/(4F) + Wa.
```

The upper bound puts **all** incoming cathode water, **all** incoming anode
water and **all** electrochemically produced water into cathode outlet vapor.
It subtracts the oxygen consumed by that reaction. It allows supersaturated
vapor, making it more generous than an equilibrium condensation constraint.
It uses the reconstructed 40 mm2 repeat active area to convert reported
current density to total current.

| Design | Paper current, A | Maximum outlet/inlet molar flow | Maximum outlet volume at 343.14 K, m3/s |
|---|---:|---:|---:|
| CFC | 0.48084 | 1.216400 | 4.878196e-7 |
| GA | 0.54916 | 1.228829 | 4.928041e-7 |
| IGA | 0.57228 | 1.233035 | 4.944908e-7 |

The inlet volume is 4.010354e-7 m3/s. Thus conservative routing of the finite
feed and product water cannot triple the net cathode gas outlet flow. The
molar bounds are independent of outlet temperature; the tabulated conversion
to volume assumes the stated operating temperature and pressure.

The largest possible **net** water transport per proton is 0.36846 for CFC
and 0.30959 for IGA. These numbers do not bound the microscopic electroosmotic
drag coefficient. A larger electroosmotic flux requires an opposing diffusive
or hydraulic flux, otherwise the anode has insufficient incoming water at
steady state. A prescribed fully wetted state does not, by itself, introduce
an unlimited external water supply.

## What this does and does not establish about pressure

Add the following assumptions: flow of total water in each electrode and
liquid phase remains downstream on every axial cut; no internal water loop
recirculates material upstream; gas viscosity remains 2e-5 Pa s; the reported
rectangular geometry remains unchanged. Then every axial gas flow is bounded
by the generous maximum above. In the local fully developed gas-only model,

```
delta_p = integral_0^L Rprime(x) Qgas(x) dx
        <= Qmax * integral_0^L Rprime(x) dx,
```

because the local hydraulic resistance is positive. Taking the maximum flow
over the **entire** channel gives 5.55220 Pa for CFC and 7.14767 Pa for IGA
(7.15334 Pa for GA). These generous reduced-model estimates remain well below
14.23 and 16.05 Pa. Merely moving product water into vapor is therefore not a
sufficient explanation within this one-pass gas-flow mechanism.

**This is not a rigorous bound on an arbitrary conservative two-phase CFD
model.** Outlet inventory bounds do not bound local flow when water circulates
internally: upstream evaporation, downstream condensation and liquid return
can circulate water without violating the global budget. Nor do inventory
bounds limit pressure losses from droplets, slugs, blockage, contact lines or
capillary stresses. Such mechanisms can change hydraulic resistance without
tripling net gas flow. They require explicit physical equations and source
support; this calculation cannot establish that they occur in the paper.

The inference is therefore limited and falsifiable: a phase-routing correction
that changes only net gas amount, while retaining one-pass free-channel gas
resistance, cannot account for the complete pressure gap. A correction that
changes interfacial resistance, flow blockage or local circulation belongs to
a different hypothesis and needs separate validation.

## Figure 9 does not identify a certified whole-volume maximum

The full target page 10 was visually reviewed and is archived as
`source/li2026-page10.png`. Fig. 9(a,b) displays velocity on several selected
transverse channel sections. Panels (c,d) separately display the channel/GDL
interfaces. The source does not give the section coordinates or the selection
used to compute its scalar maximum. Page 9 calls 0.824 and 0.909 m/s maximum
cathode velocities, but it does not explicitly say whether the maximum is
over all channel points, the displayed sections, or another selection.

Our diagnostic maximum is over all saved cathode-channel cell centers. These
are useful comparison quantities, but their spatial supports have not been
shown identical. The inversion of a square-duct peak into a flow rate is only
a scale check assuming a fully developed profile at that point. It is not an
exact recovered feed or, by itself, a proof that the published velocity and
pressure are inconsistent. The independent inlet-flow and global-water-budget
checks above do not require treating that reported maximum as a global one.
