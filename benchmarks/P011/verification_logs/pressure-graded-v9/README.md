# Graded v9 warm-start pressure audit

All seven `graded-warm` cases passed saved-result and convergence gates before field extraction. No CFD run, case edit, physical-parameter change, or production edit was made by this audit. Actual revisions and initialization records are preserved; these diagnostics do not establish paper agreement.

| Design / mesh | Static cathode port Δp Pa | Total cathode port Δp Pa | Cathode-only gas range Pa | Both-electrode gas range Pa |
|---|---:|---:|---:|---:|
| CFC / coarse | 4.712161 | 4.649711 | 9.878242 | 12.749532 |
| CFC / medium | 4.920557 | 4.851506 | 10.626645 | 13.455468 |
| CFC / fine | 4.989605 | 4.918240 | 11.071216 | 13.942199 |
| IGA / coarse | 6.003367 | 5.950584 | 9.855764 | 15.125705 |
| IGA / medium | 6.271885 | 6.212181 | 10.144972 | 15.720427 |
| IGA / fine | 6.364949 | 6.302578 | 10.525308 | 16.226758 |
| GA / medium | 6.312700 | 6.251021 | 10.134257 | 15.810266 |

Static Δp is the area-mean cathode inlet pressure minus outlet pressure. Total Δp uses positive conserved volume-flow weighting of p + ρ|U|²/2. All computed static area/volume/mass averages and the inlet-normalized static pressure-work expression agree for the uniform inlet/zero-gauge outlet states.

The largest saved-state dynamic-pressure bound for any of the positive normalized port weightings is 0.292135 Pa. Static versus total pressure cannot supply the approximately 9–10 Pa remaining gap to the paper’s cathode drops (CFC 14.23 Pa, IGA 16.05 Pa, GA 15.88 Pa).

The cathode-only range additionally samples porous GDL/CL values; the both-electrode range also crosses into the separate anode circuit. Neither is cathode inlet-to-outlet pumping loss. A whole-cell range close to a printed number remains an undocumented-observable hypothesis. Li2026 Eq19/Fig6 and Xia2021 Eq28 specify cathode pressure difference times cathode inlet flow; they do not justify subtracting an anode CL minimum from a cathode CL maximum.

| Design / mesh | Cathode-only minimum / maximum region | Both-electrode minimum / maximum region |
|---|---|---|
| CFC / coarse | cathode_CL / cathode_CL | anode_CL / cathode_CL |
| CFC / medium | cathode_CL / cathode_CL | anode_CL / cathode_CL |
| CFC / fine | cathode_CL / cathode_CL | anode_CL / cathode_CL |
| IGA / coarse | cathodeOutlet / cathode_CL | anode_CL / cathode_CL |
| IGA / medium | cathodeOutlet / cathode_CL | anode_CL / cathode_CL |
| IGA / fine | cathodeOutlet / cathode_CL | anode_CL / cathode_CL |
| GA / medium | cathodeOutlet / cathode_CL | anode_CL / cathode_CL |

All extrema values, cell-center/boundary support, and exact three-dimensional coordinates are in `extrema-audit.json` and `summary.json`. Fine-case both-electrode extrema are:

- CFC: minimum -4.531087 Pa in anode_CL at (0.208333, 1.562500, 1.921330) mm; maximum 9.411112 Pa in cathode_CL at (0.208333, 1.343750, 1.811287) mm.
- IGA: minimum -5.701449 Pa in anode_CL at (0.208146, 0.061509, 1.673775) mm; maximum 10.525308 Pa in cathode_CL at (0.208506, 1.034326, 1.563732) mm.

The actual recorded model revision(s) are `tapered-pemfc-two-phase-v9-graded-probe`, and mesh policy/policies `body-fitted-fixed-topology-v3-graded-probe`. Warm fields were linearly interpolated in z within matching logical i,j/material columns, with recorded endpoint extrapolation and shared convex weights; destination boundaries were retained. All seven use voltage ramp **1 iteration**. They are not represented as cold-start ramp80 runs. Cold-start controls belong to the separate study audit.

`protocol-audit.json` preserves each complete initialization record and verifies the recorded source saved-field/input hashes, target initial-field hashes, target input hashes, actual binary, geometry/configuration identities, and successful final result/status. Source and target case paths and source iteration/revision remain explicit. Compact copies of each actual case/result/status are under `cases/`. Final pressure/flow/mesh hashes are in `pressure-reconstruction.json`.

The [ungraded v9 investigation](../pressure-default-v9/README.md) provides the quantitative pressure-definition, feed/current consistency, global water-budget, and velocity-frame discussion. The [primary-source pressure audit](../pressure-definition-reconstruction-v9/README.md) preserves Eq19/Fig6 and cited-source evidence. The reported CFC velocity provides an approximately 4.5 Pa laminar hydraulic scale compatible with approximately 5 Pa port losses, only as a conditional scale check; it is not an exact inlet-flow inference. The [velocity-frame audit](../velocity-frame-v9/assessment.txt) and unspecified spatial selection of the paper’s plotted maxima remain limitations.

Same-mesh differences from the previous ungraded v9 states and refinement changes are recorded in `summary.json`; no output scaling or observable substitution was applied.

Reproduce after retaining all source and target cases and the neighboring prior audit:

```bash
.venv/bin/python benchmarks/P011/verification_logs/pressure-graded-v9/run_audit.py
```

The runner refuses unsuccessful/inconsistent runs or changed recorded provenance, rebuilds this archive’s reports, and updates `inventory.json`. Parsers are frozen local copies; no mutable production defaults are imported.
