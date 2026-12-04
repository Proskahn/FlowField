# Coarse v9 pressure-observable audit

All eight completed coarse cases were read independently from their final saved
OpenFOAM fields. No CFD was launched, no source model was changed, and these
results do not establish agreement with the paper. Raw case paths are recorded in
`cases.json`; field/mesh/configuration hashes are in `pressure-reconstruction.json`.

The higher current does increase some porous-layer pressure excursions. A range
across both electrodes comes closer to the paper's numbers than the cathode port
pressure difference, but no case matches both published pressure values. Every
combined range joins a cathode CL maximum to an anode CL minimum: it is not the
pressure loss between the cathode inlet and outlet.

| Reconstruction | Design | Current A/cm² | Cathode port static drop Pa | All cathode gas range Pa | Both-electrode gas range Pa | Both range vs paper cathode drop |
|---|---|---:|---:|---:|---:|---:|
| Default: wetted PEM, conservative multiphase water | CFC | 0.97304 | 4.70269 | 9.30620 | 12.20747 | −14.21% |
| Default: wetted PEM, conservative multiphase water | IGA | 1.07064 | 5.97976 | 9.63050 | 14.16853 | −11.72% |
| All ionomer wetted conductivity, conservative multiphase water | CFC | 1.04251 | 4.71839 | 10.32183 | 12.75906 | −10.34% |
| All ionomer wetted conductivity, conservative multiphase water | IGA | 1.21374 | 6.01414 | 10.06736 | 15.03170 | −6.34% |
| Ideal wet vapor, net water coefficient 0 | CFC | 1.04034 | 4.83852 | 6.72647 | 8.44762 | −40.64% |
| Ideal wet vapor, net water coefficient 0 | IGA | 1.21863 | 6.08693 | 7.94961 | 10.34686 | −35.53% |
| Ideal wet vapor, net water coefficient 0.2 | CFC | 1.01487 | 4.99650 | 8.53939 | 11.23141 | −21.07% |
| Ideal wet vapor, net water coefficient 0.2 | IGA | 1.19918 | 6.31742 | 9.85448 | 13.50451 | −15.86% |

Paper values: CFC 1.2021 A/cm² and 14.23 Pa; IGA 1.4307 A/cm² and
16.05 Pa. Comparing the final column is deliberately a comparison of different
observables, testing a possible undocumented postprocessing choice. It does not
authorize replacing the objective or labeling the model pressure-validated.

For example, the default CFC combined range is
8.53172 − (−3.67575) = 12.20747 Pa; default IGA is
9.63050 − (−4.53802) = 14.16853 Pa. With all-ionomer wet conductivity these
become 8.94839 − (−3.81067) = 12.75906 Pa and
10.06736 − (−4.96435) = 15.03170 Pa. Exact coordinates and region-resolved
extrema are in `extrema-audit.json`. The all-cathode range can itself span negative
cathode CL pressure to positive cathode CL pressure, which explains why its
minimum need not be the zero-gauge outlet.

Li2026 Eq19 explicitly describes a **cathode pressure drop** multiplied by
cathode inlet velocity and area. Its Fig6 writes the output as Δp_c. Xia2021
Eq28 likewise defines cathode pumping power using cathode pressure difference
and inlet flow; its Fig10 labels static pressure. The exact source evidence is
preserved in the neighboring `pressure-definition-reconstruction-v9` archive.
Neither primary paper supports using the anode minimum in cathode pumping work.

For these saved zero-outlet-gauge states, integrating inlet static pressure times
inward-positive volume flux gives exactly Qin times the area-mean cathode drop.
Area, conserved volume-flow and conserved mass-flow static averages agree.
Total-pressure port drops remain slightly lower (4.64027–4.90168 Pa for CFC,
5.92691–6.23562 Pa for IGA); a kinetic-pressure definition does not close the gap.
Whole-electrode ranges also depend on how the two separate gas-domain reference
pressures are aligned, whereas each port pressure difference is unchanged by a
constant reference offset in its own domain. Both outlet pressures are aligned
to zero in these saved cases; that alignment does not make the combined range a
hydraulic loss along a connected cathode flow path.

The generic extractor historically included both electrode cell values plus
cathode ports in its combined range. The supplementary extrema audit explicitly
adds both anode ports. This changes **none** of these eight combined ranges;
there is no discovered cathode pressure-extraction defect. It reports the
addition separately rather than hiding that scope check.

Run from the repository root with its Python environment:

```bash
.venv/bin/python benchmarks/P011/verification_logs/pressure-closure-coarse-v9/run_audit.py
```

The extractor is a frozen copy of the previous audit, with only its explanatory
docstring updated. It does not import current production defaults. Reproduction
requires retaining the raw cases named in `cases.json`. `run_audit.py` replaces
only this archive's computed reports/logs and rebuilds its inventory hashes.
Checks include convergence, final history/status
agreement, independent pressure/history agreement, positive port flux weights,
static averaging/work equality, and total/static dynamic-pressure bounds.
