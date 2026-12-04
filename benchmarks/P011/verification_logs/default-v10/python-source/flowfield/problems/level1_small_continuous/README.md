# Level I — Small-scale continuous optimization

Normally 2–5 continuous design variables: channel width, height/depth, a shared
branching angle, or a few header dimensions. Variables describe a prescribed
geometry family. P000 varies normalized width and height and belongs here.

Each implementation subclasses `FlowFieldProblem`. `decode` must document
physical units and geometry validity; `evaluate_raw` must preserve objectives,
constraints and provenance. Use the shared CFD/runtime and IOH machinery.

Keep per-problem assets in `benchmarks/<ID>/`, and register a concrete class
only after its geometry, solver and objective have been verified. Any future
physics-fidelity variants must have distinguishable configuration identities.

P009 implements Chen et al. (2025) as a three-variable porous hydrodynamic
reconstruction with a fixed dimensional V/delta-p objective and a separate
published-data RSM audit. See `benchmarks/P009/README.md`.
