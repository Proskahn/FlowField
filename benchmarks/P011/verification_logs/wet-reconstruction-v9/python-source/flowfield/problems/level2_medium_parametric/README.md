# Level II — Medium-dimensional parametric optimization

Normally 6–20 continuous parameters: separate channel spacings, obstacle sizes
or positions, and several branching parameters within a prescribed geometry
family. Fix the parameter ordering and geometric constraints in the problem
specification. A 12-parameter version must not be logged as the same objective
as a differently parameterized version without an explicit dimension convention.

This package contains **P001**, a six-variable alkaline partitioned point flow
channel based on Zhao et al. (2025). It is an executable provisional geometry
reconstruction, not a paper-validated result. Its model, generator, evaluator and
CLI live in `p001/`. See [the specification](../../../../benchmarks/P001/README.md)
and [replication report](../../../../docs/P001-replication-report.md).

Target study themes from the supplied plan: scalability, variable importance,
parameter interactions and surrogate sample efficiency.

P002 adds the seven-variable complete PEM cell from Zhuang et al. (2024):
`W1..W5, Ha, Hc`. The widths are shared between electrodes, while the two
heights vary separately. The package `p002/` contains the generator, bundled
C++ solver, strict evaluation pipeline, independent field verification and CLI.
See `benchmarks/P002/README.md` and `docs/P002-replication-report.md` at the
repository root. Numerical verification does not imply paper validation.
