# Default v9 pressure and water-flow audit

All seven cases passed their saved successful-result and convergence gates before any field extraction. No CFD was launched or production/case file changed by this audit. These diagnostics do not establish paper validation.

| Design / mesh | j A/cm² | Cathode static port Δp Pa | Cathode total port Δp Pa | Both-electrode gas range Pa | Global cathode max speed m/s | Cathode outlet Q m³/s |
|---|---:|---:|---:|---:|---:|---:|
| CFC / coarse | 0.973036 | 4.702685 | 4.640270 | 12.207467 | 0.806552 | 4.00362329e-07 |
| CFC / medium | 1.025152 | 4.914359 | 4.845290 | 13.005481 | 0.838664 | 3.99060641e-07 |
| CFC / fine | 1.050908 | 4.985308 | 4.913913 | 13.614460 | 0.850949 | 3.98470348e-07 |
| IGA / coarse | 1.070636 | 5.979762 | 5.926909 | 14.168526 | 0.768131 | 4.11016263e-07 |
| IGA / medium | 1.149175 | 6.256388 | 6.196522 | 15.106891 | 0.800438 | 4.09756104e-07 |
| IGA / fine | 1.189903 | 6.354073 | 6.291536 | 15.812222 | 0.813596 | 4.09116166e-07 |
| GA / medium | 1.149302 | 6.297185 | 6.235289 | 15.162312 | 0.803769 | 4.09164032e-07 |

Paper reference values: CFC j = 1.2021 A/cm², Δp = 14.23 Pa, reported maximum velocity = 0.824 m/s; IGA j = 1.4307 A/cm², Δp = 16.05 Pa, reported maximum velocity = 0.909 m/s; GA j = 1.3729 A/cm² and Δp = 15.88 Pa.

The static port difference is the area-mean cathode inlet pressure minus the outlet mean. Area, conserved volume-flow, conserved mass-flow static means and inlet-normalized static pressure work agree for the uniform inlet/zero-gauge outlet states. Total pressure uses p + ρ|U|²/2 and positive conserved volume-flow weights. It remains a separate diagnostic.

Across these seven cases, changing from static to total pressure changes the volume-weighted port drop by at most 0.071395 Pa. The rigorous saved-state dynamic-pressure bound for any of the positive normalized area/volume/mass weightings is at most 0.292190 Pa. This change cannot supply the roughly 9–10 Pa missing from the cathode port comparison.

The whole-electrode range combines the maximum and minimum across both disconnected gas domains. Exact extrema and their coordinates are in `extrema-audit.json`. Even an apparent match to the paper would be an undocumented-observable hypothesis, not a match of cathode pumping work. Li2026 Eq19 and Fig6 specify the cathode pressure drop; Xia2021 Eq28 likewise uses cathode pressure difference times cathode inlet flow. Neither justifies adding an anode CL pressure excursion. Source evidence is in the neighboring `pressure-definition-reconstruction-v9` archive.

Li Fig9 shows selected transverse sections and separate channel/GDL interface plots. Its text does not state the selection/domain used for its reported maxima or the exact section coordinates. The maximum here includes all saved cathode-channel cell centers. Their spatial supports are unestablished; the numerical velocity comparison is a scale check, and peak velocity cannot be inverted into an exact recovered inlet flow.

The paper fitness, power density and pressure imply Q/A = f·PD/(10⁵·Δp). At the reconstructed 40 mm² active area, GA implies Q = 4.31153×10⁻⁷ m³/s and IGA implies 4.23209×10⁻⁷ m³/s, differing by 1.88% beyond printed rounding; the configured feed is 4.01035×10⁻⁷ m³/s. These values cannot recover one exact common author feed or justify tripling it. The ideal square-duct peak/mean factor is 2.096256, so the 0.824 m/s reported CFC peak would imply Q ≈ 3.93082×10⁻⁷ m³/s and Δp ≈ 4.47 Pa only under a fully developed square-profile interpretation. That inverse is a conditional scale check, not an exact flow identification. See the [primary source/definition reconstruction](../pressure-definition-reconstruction-v9/README.md).

That roughly 4.5 Pa laminar hydraulic scale is compatible with the computed approximately 5 Pa CFC port loss. The reported 14.23 Pa remains unrecovered by ordinary static/total reporting; viscosity and feed have not been fitted to force agreement. Separately, Fig4a reads approximately 1.099 A/cm² at 0.4 V, while Fig7f CFC power implies 1.2021 A/cm². The former is a visual approximation, not an exact digitized target. Unreported setup differences are possible; this observation does not establish a paper error. The source notes are frozen in `source/reference-observable-notes.json` and the [reference specification](../../reference.json).

A separate constitutive limitation is the velocity frame. This reduced model applies Newtonian/Darcy bulk closures to a molar-average velocity. Its species-weighted flux conserves gas mass, but it does not retain every frame correction needed for the paper’s ordinary mass-average momentum system. The [velocity-frame audit](../velocity-frame-v9/assessment.txt) finds small channel corrections and zero direct diffusive-mass contribution at the audited ports, but much larger relative differences inside CLs. Those frozen-field scales do not support a factor-three port correction; they are not a rigorous bound on a coupled re-solve. This limitation also weakens interpretations based on porous-layer point extrema.

| Design / mesh | Outlet/inlet gas molar flow | Net water per proton, anode→cathode | Global water relative residual |
|---|---:|---:|---:|
| CFC / coarse | 0.98800635 | 0.29590237 | 2.510e-05 |
| CFC / medium | 0.98459806 | 0.28819838 | 2.118e-05 |
| CFC / fine | 0.98305579 | 0.28460115 | 1.735e-05 |
| IGA / coarse | 1.01146569 | 0.28763338 | 5.065e-06 |
| IGA / medium | 1.00803662 | 0.27895705 | 1.555e-05 |
| IGA / fine | 1.00634665 | 0.27473582 | 1.424e-05 |
| GA / medium | 1.00658441 | 0.27962225 | 1.503e-05 |

Water quantities use conserved molar port fluxes. Net crossover follows minus the total outward anode water flux; a separate cathode balance subtracts ORR product I/(2F). The global residual is total outward water flux minus I/(2F), normalized by the larger of product flow and total inlet water. The gas outlet bound Nc,out ≤ Nc,in + I/(4F) + Wa,in generously allows all incoming water from both electrodes and all ORR product to exit the cathode as vapor. It assumes steady inventory and no external reservoir or inward water at the nominal outlets. The bound is on integrated outlet flow, not on pressure loss with unknown liquid blockage, capillary forces, or internal phase-circulation loops.

The paper supplies no independently measured/tabulated cathode outlet gas or water flow. These are conservation and budget checks, not outlet-flow validation against experimental data. Bounds at both the model current and the published current are recorded in `water-flow-audit.json`; the earlier source-derived bounds are in `pressure-definition-reconstruction-v9/water-flow-bounds.md`.

At the published CFC/IGA currents, this global inventory bound permits at most 1.2164/1.2330 times the inlet gas molar flow. Under the additional one-pass, no-internal-water-loop, fixed-viscosity local-Poiseuille approximation, applying that maximum flow along the entire channel gives 5.55/7.15 Pa. It cannot close the pressure gap through simple net gas/water routing. This is not a bound on every conservative two-phase model: liquid slugs, contact lines, capillary resistance, and evaporation/condensation with return liquid may alter local resistance or flow without comparable net outlet-flow changes. See the [water-budget derivation and limitations](../pressure-definition-reconstruction-v9/water-flow-bounds.md).

| Design | Mesh change | j change | Static Δp change | Both-electrode range change |
|---|---|---:|---:|---:|
| CFC | coarse → fine | +8.003% | +6.010% | +11.526% |
| CFC | medium → fine | +2.512% | +1.444% | +4.682% |
| IGA | coarse → fine | +11.140% | +6.260% | +11.601% |
| IGA | medium → fine | +3.544% | +1.561% | +4.669% |

The full v8-to-v9 comparison and recorded configuration differences are in `summary.json`. The v8 manifests predate the explicit water-model fields; the v9 recorded net-water coefficient 0.2 is inactive in conservative-multiphase mode and is not the measured net crossover shown above. These comparisons preserve the old archived fields; they do not reinterpret a different pressure observable as a model correction.

Reproduce from the repository root, retaining the raw cases in `cases.json` and the previous audit archive:

```bash
.venv/bin/python benchmarks/P011/verification_logs/pressure-default-v9/run_audit.py
```

The runner checks all seven successful results before extraction, re-creates the reports/logs, and updates `inventory.json`. Parsers are frozen local copies, with provenance in `source/extractor-provenance.json`; they import no mutable production defaults. Raw final fields, mesh, status, history and case configuration are hashed in the reports.
