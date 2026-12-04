Fresh production v10 controls

CFC and IGA coarse cases were generated through the default direct CLI, without a config override, and executed locally using OpenFOAM 2312 in Docker. Both use fresh initial conditions and the unchanged 80-iteration voltage ramp. Full independent saved-field audits pass.

Both production cases reproduce the corresponding graded-probe cold case exactly: all physical input hashes, all saved metrics, both objective forms, every final field and complete numerical history are identical. See production-probe-comparison.json. The separate six-geometry promotion proof establishes identical physical inputs at coarse, medium and fine levels.

This two-case integration check is not a standalone mesh-independence study. Refined results are in graded-reconstruction-validation.json and preserve their explicit warm-start protocol. Neither numerical equivalence nor convergence establishes paper agreement; the primary published current and pressure screens fail.
