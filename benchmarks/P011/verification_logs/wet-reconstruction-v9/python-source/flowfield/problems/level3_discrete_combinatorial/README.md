# Level III — Discrete and combinatorial optimization

P004 implements the 28,348-member 7×7 Hamiltonian path library from Zhou et al.
(2025), DOI 10.1016/j.jpowsour.2024.235753. Designs are 49-integer permutations
with explicit graph constraints; the IOH wrapper uses its INTEGER class.

The source current-density objective at 0.475 V is supported through explicit
external labels or a model trained from them. The coupled current-density CFD
model remains unavailable because the user does not have supplementary Table S1
or the author's data. Decoding, exact enumeration, Figure 4 layouts, geometry
features and the MLP training/ranking workflow are implemented.

`P004-hydraulic` is a separate executable channel-only pressure-drop model.
Its real OpenFOAM validation must not be presented as fuel-cell validation.
See `benchmarks/P004/README.md`, `docs/P004-model.md` and
`docs/P004-replication-report.md` at the repository root.

Other Level III members may use paths, graph edges, categorical layouts or mixed
integer/continuous variables. Define the valid domain and adapter explicitly;
never silently round or repair a real-valued vector into a different design.
