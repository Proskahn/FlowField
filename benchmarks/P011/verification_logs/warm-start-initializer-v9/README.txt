P011 guarded initial-field transfer and graded warm protocol

scripts/initialize_p011_from_case.py SOURCE DESTINATION transfers only internal
U, p, T, s, lambda, yr, yw, phiS and phiE into a freshly generated destination.
It parses the actual written polyMesh, material labels and polyhedral centres.
It does not rebuild the source using a different mesher. Logical i,j columns
are inferred from vertex topology; interpolation uses z within the SAME
material, with constant endpoint extrapolation. Common convex weights preserve
species sums and bounds. All target boundaries and material bytes are retained.

The source must have status=ok, converged status, matching final iteration,
matching manifest/result/input hashes and the recorded solver binary hash.
Design and physical parameters must match; only the explicit numerical
allow-list may differ. Solver input hashes must also match. Used destinations,
prior initialization, changed inputs or incompatible columns are refused.
Mutation occurs only after checks; caught write failures restore original files.
An interruption marker protects against reuse following a process crash.

The initializer records source case/iteration/config/binary/input/field hashes,
mapping method, logical shapes, numerical changes and target original/new
initial hashes in case.json. Initialization is explicitly unqualified: every
destination still requires a complete new CFD solve and independent audit.

Verification:
  Seven focused tests pass (test-initializer.log). They cover a discontinuous
  material-wise affine profile on a tapered mesh with changed z topology,
  vector mapping, endpoint extrapolation, species sums, exact boundary/material
  preservation, source immutability, repeat/used-case rejection, bad source
  hashes/status, physical mismatches, column incompatibility and write rollback.
  Fixtures use synthetic qualification records solely to exercise the guards;
  no fixture binary is executed or presented as CFD validation.

  Real converged v9 CFC coarse and fine fields were also transferred into
  temporary graded cases. Fine logical shape changed [48,24,77] -> [48,24,79].
  The isolated graded snapshot's CaseEvaluator accepted both initialized cases.
  No builds or CFD solves were launched by these tests or this preparation task.

Protocol:
  benchmarks/P011/configs/v9/graded-warm-protocol.json differs from the frozen
  default only in voltage_ramp_iterations=1. The production default remains 80.
  Cases use the immutable v9-graded-probe snapshot; requested mesh is selected
  separately. Warm/cold agreement must be checked before interpreting warm
  results as independent confirmation. A faster solve is not an accuracy claim.

Prepared run cases use:
  runs/p011-graded-cl-probe-v9-20261204/warm-DESIGN-MESH/P011-warm-DESIGN-MESH
  Requested set: CFC coarse/medium/fine, IGA coarse/medium/fine, GA medium.
  A case is prepared only after its matching uniform v9 source result qualifies.
  Each warm-*/ directory here stores the pre-launch manifest/design and mapping
  provenance. Case execution, if any, is performed separately by the root task.

source/ contains immutable copies of the initializer, tests and geometry/parser
dependencies. prepare_graded_warm_case.py generates one case with the snapshot,
initializes it and validates its execution inputs; it never invokes CFD.
inventory.json records exact files, hashes and preparation status.
