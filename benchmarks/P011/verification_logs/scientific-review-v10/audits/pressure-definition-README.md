# Pressure-definition reconstruction, 4 December 2026

This evidence bundle reads the seven completed v8 cases without changing or
executing them. It resolves several pressure-definition hypotheses before the
fully wetted membrane experiments. It does **not** establish agreement with
Li et al. or qualify the optimization benchmark.

`pressure-reconstruction.json` contains the alternative observables, conserved
port and axial fluxes, analytic checks, original field hashes and input paths.
`primary-source-audit.json` distinguishes the exact source statements from
inferences and records the access results for the objective's cited Zeng paper.

## The pressure symbol is a difference

Li Eq. 19 on page 6 uses pressure drop times inlet velocity times inlet area.
Its stated pressure unit is Pa. Thus `Pa * m/s * m2 = W`; substituting a pressure
gradient would instead give W/m. On the same page, Fig. 6 explicitly labels the
COMSOL output with **delta p**, even though Eq. 19 uses a nabla. A length factor
does not belong in postprocessing. See `source/li2026-page6.png`.

For uniform inlet normal velocity and zero gauge outlet pressure,

```
pressure work = integral_inlet(p u_n,in dA) - integral_outlet(p u_n,out dA)
              = Qin * area_mean(pin).
```

Here `u_n,in=-U.n_outward` and `u_n,out=U.n_outward` are positive port speeds.
The saved-field calculation verifies this identity. Volume-flow and conserved
mass-flow weighted static means agree with the inlet area mean to numerical
precision. A common absolute-pressure offset cancels in a pressure difference.
It must not be added as an artificial pumping loss.

The optional integrated mechanical-work diagnostic uses the saved zero-outlet
gauge. With reacting inlet and outlet flows differing, it is not a complete
mechanical-energy balance; source-volume and reaction work would also be needed.

Neither Li nor the accessible Zeng text specifies the precise pressure average
or point probe. The pressure-work identity supports keeping the existing port
mean. Xia's Eq. 28 uses the same pumping expression, and Fig. 10 explicitly
plots **static pressure**; see `source/xia2021-page8.png`.

## Alternative observables from the seven saved cases

All values are Pa. Total pressure below means volume-flow weighted
`p + rho |U|^2 / 2`; density and weights use the recorded incoming species
fluxes, outlet fields and prescribed temperature, as documented in the script.

| Case | Port static mean | Port total mean | Inlet point maximum | Whole cathode gas range |
|---|---:|---:|---:|---:|
| CFC coarse | 4.68737 | 4.62469 | 5.62084 | 8.11022 |
| CFC medium | 4.89672 | 4.82726 | 6.37948 | 8.55589 |
| CFC fine | 4.96644 | 4.89458 | 6.83531 | 8.94051 |
| IGA coarse | 5.94524 | 5.89230 | 7.01625 | 9.10978 |
| IGA medium | 6.21619 | 6.15598 | 7.91816 | 9.43928 |
| IGA fine | 6.31079 | 6.24772 | 8.45214 | 9.82962 |
| GA medium | 6.25704 | 6.19469 | 8.04216 | 9.44352 |

The paper reports 14.23 Pa for CFC, 15.88 Pa for GA and 16.05 Pa for IGA.
Changing from static to total pressure slightly **reduces** the present port
drop. For any positive normalized port weighting, the change is bounded by the
largest saved port dynamic pressure: less than 0.294 Pa for every case. This
is a mathematical bound for these saved states, far smaller than the gap.

Inlet maxima grow much faster with refinement than the mean. A uniform inlet
touching no-slip walls introduces incompatible corner data; COMSOL's own
example explicitly avoids this intersection. Maxima therefore cannot be
substituted for pumping-work pressure. The whole cathode range includes
Darcy-pressure variation inside catalyst layers. The whole-cell range also
mixes two disconnected electrode gas domains; its closer numbers (12.46 Pa
CFC fine and 14.14 Pa IGA fine) do not make it the cathode pumping loss.

No pressure extraction defect was found. All original mean pressures were
reproduced from raw mesh faces and fields using frozen read-only parsers.

## Independent flow and geometry checks

The recorded inlet flow is 4.01035435e-7 m3/s and the port is 1 mm2, giving a
uniform inlet speed of 0.401035 m/s. Exact square-duct Fourier theory predicts
`Umax/Umean = 2.096256` and a fully developed pressure drop of 4.56445 Pa for
the 20 mm channel with viscosity 2e-5 Pa s. V8 CFC fine gives peak speed
0.846019 m/s; the paper reports 0.824 m/s. Applying the same analytic profile
to the reported peak gives 4.47392 Pa. Making that idealized calculation give
14.23 Pa would require viscosity 6.3613e-5 Pa s. This is a scale diagnostic,
not an inferred material property or permission to fit viscosity.

Observable qualification: Fig. 9 displays selected transverse sections, and
the source does not specify the selection for its scalar maximum. Our maximum
uses all saved channel cell centers. The inverse-profile calculation is only
a scale check, not an exact recovered feed or a proof that these spatial
supports coincide. See `water-flow-bounds.md` for the full-page visual audit.

Mortensen, Okkels and Bruus provide the exact rectangular profile and hydraulic
resistance in Eqs. 10-11, visually checked on page 2. The public primary PDF is
archived under `source/mortensen2005.pdf`. A local slowly varying duct estimate
integrated along the prescribed taper gives 5.79681 Pa for IGA and 5.82126 Pa
for GA at fixed inlet flow. It omits entrance, reaction and porous coupling.

For IGA, inlet and outlet areas are both 1 mm2, while the maximum intermediate
area is 1.009346 mm2. The increasing width and decreasing depth therefore do
not produce an area contraction. The fully developed peak/mean factor falls
from 2.02442 at the IGA inlet section to 1.91099 at the outlet section. At fixed
flow this predicts declining peak speed. The saved fine IGA/CFC peak ratio is
0.95308, while the paper's ratio is 1.10316. Reaction, water transport and
changing gas flow must be checked before interpreting the source's claimed
acceleration as a geometric effect.

The saved fine outlet gas flows are 3.97795e-7 m3/s for CFC and 4.07716e-7 m3/s
for IGA. The axial CSV files provide exact mesh-plane sums of conserved gas,
vapor and liquid fluxes for testing the new water closure. They do not infer
flux by multiplying a cell velocity by area.

Current channel liquid saturation is small: the maximum in CFC fine is
1.84310e-4. A *conditional* linear mixture viscosity
`mu_mix=(1-s)*mu_g+s*mu_l` would change the maximum local channel viscosity by
only 0.354%. Xia calls viscosity a liquid-gas mixture property but does not
provide that mixing rule. This rules out that particular mixing rule on the
present state as a factor-three explanation; it does not rule out a different
two-phase state or resolved slug/capillary effects.

## The published fitness numbers do not recover one exact feed

Combining Li Eqs. 17-19 gives `Q/A = f * power_density / (1e5 * dp)` independent
of the assumed active area. GA implies 0.0107788212 m/s and IGA implies
0.0105802271 m/s, a 1.877% difference. Conservative rounding intervals using
half the final displayed digit of fitness, power density and pressure are
disjoint. With the reconstructed 40 mm2 active area, these correspond to
4.31153e-7 and 4.23209e-7 m3/s, only 7.51% and 5.53% above the current feed.

The source's printed values therefore cannot uniquely determine the feed.
Tripling flow to fit CFC pressure would also violate the separate velocity and
fitness scale checks. This discrepancy must remain explicit rather than
being hidden by a fitted pressure multiplier.

## Actions supported by this audit

1. Keep the port-mean static pressure and pumping-work definition. Record total
   pressure, point extrema and whole-electrode extrema as distinct diagnostics.
2. Run the independently justified fully wetted closure with the same geometry
   and feed. Recheck CFC, GA and IGA against current, pressure, peak velocity and
   axial gas/water fluxes. The new water assumption must conserve water and
   explicitly account for electroosmotic transport; a conductivity change
   alone does not test the printed mass-source assumption.
3. If pressure remains low, distinguish gas-only momentum from the reference's
   named mixture momentum before changing viscosity or relative permeability.
   A physically justified closure must be tested on all three designs, without
   fitting the reported CFC pressure and calling the holdouts validated.
4. Use the actual paper comparison as the benchmark gate. Resolving notation or
   satisfying numerical residuals is not quantitative paper validation.

The exact Zeng DOI is 10.1016/j.ijheatmasstransfer.2016.09.068. The accessible
publisher text establishes the objective's lineage and a single-phase model,
but not a pressure averaging operator. Publisher PDF/XML routes and repository
searches did not yield full text. This access limit does not prevent the
dimensional, field and independent hydraulic checks above, or continued CFD
experiments without the authors' COMSOL model.

## Reproduce the read-only extraction

From the checkout, with the original cases still at their recorded paths:

```bash
.venv/bin/python benchmarks/P011/verification_logs/pressure-definition-reconstruction-v9/reconstruct.py --replace-report
```

The script imports only NumPy and frozen local parsing/geometry functions,
not mutable current P011 defaults. It checks convergence, port flux direction,
pressure-work equivalence, the dynamic-pressure bound, the square-duct series,
agreement with the final solver history and, for the seven default cases,
exact agreement with the previous raw-field static-pressure audit.
`input_sha256` inventories every mesh/field input used for each case.

For new converged states, pass one or more `--case LABEL=/absolute/case/path`
arguments and `--output /absolute/new/evidence/directory`. Use a separate
directory to preserve this immutable v8 comparison. A one-case invocation was
checked against the default extraction and reproduced all pressure definitions.

Primary contextual sources:

- [COMSOL pressure definitions and incompatible inlet/wall corners](https://www.comsol.com/blogs/how-to-assign-fluid-pressure-in-cfd-simulations)
- [COMSOL static and total pressure boundary conditions](https://doc.comsol.com/6.4/doc/com.comsol.help.fce/fce_ug_fluidflow.09.155.html)
- [Mortensen et al., exact rectangular duct theory](https://doi.org/10.1103/PhysRevE.71.057301)
- [Zeng et al., objective lineage](https://www.sciencedirect.com/science/article/pii/S0017931016320804)
