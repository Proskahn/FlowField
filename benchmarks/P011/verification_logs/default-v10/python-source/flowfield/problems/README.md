# Optimization problems

Own variables, geometry/meshing, physics, case generation, objective extraction,
constraints, and scalarization here. Put algorithms in `flowfield.optimization`
and comparisons/logging in `flowfield.benchmarking`. See the
[architecture guide](../../../docs/architecture.md) for the boundaries and APIs.

## Four optimization levels

Implement each benchmark in the package matching its optimization formulation:

| Level | Package | Scope | Current implementation |
|---|---|---|---|
| I | `level1_small_continuous` | 2–5 continuous variables | P005 dual-layer VOF (2 variables); P000 verification is in `problems/p000` |
| II | `level2_medium_parametric` | 6–20 continuous geometric parameters | P001 PPFC (6 variables), P002 PEM electrolyzer (7 variables); provisional |
| III | `level3_discrete_combinatorial` | Paths, connections, integer counts, categorical layouts | P004 exact 7×7 path library; data-dependent current and separate auxiliary hydraulics |
| IV | `level4_high_dimensional_topology` | Spatial design/material fields | P003 PEMFC cathode (2,145 nodal variables); provisional |

All implementations share `FlowFieldProblem`; these folders are organizational
levels, not four competing base classes. Physics fidelity is a separate variant
within each level. Keep configurations, reference cases and verification records
in `benchmarks/<problem-ID>/`.

P000's canonical module is
`flowfield.problems.p000`, containing its configuration, case generator and
result extraction. P005 is the executable Level I physics problem.

Read the [classification report](../../../docs/problem-levels-report.md) before
adding a new benchmark. Register executable problems explicitly; research folders are not executable by discovery.
