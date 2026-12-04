Separate membrane-grid control: full independent saved-field audit

Control: v9-graded-probe-uniform-membrane, CFC coarse, 10800 cells.
Reference: v9-graded-probe, CFC coarse, 9360 cells.
Both use the same physical parameters, numerical settings (ramp80) and solver
sources. The difference is the membrane grid: nine uniform cells versus three
symmetric graded cells. The anode CL grading is identical.

The control was independently extracted using its own immutable Python snapshot:
  /private/tmp/p011-graded-model-uniform-membrane/src
The graded reference reuses its separately audited extraction and rechecks every
saved-output/input hash. Neither mesh was parsed with the other's geometry code.
Both pass the saved constitutive/flux conservation, convergence-history and
qualification checks. Source/result/binary identities were verified.

Quantity                     Three graded    Nine uniform     Relative change
Current density [A/cm2]       1.0398987721     1.0407029016      +0.0773277%
Port pressure drop [Pa]       4.7121727561     4.7112812486      -0.0189192%
Scalar objective             1.1357765662     1.1346842609      -0.0961725%
Mean membrane hydration      8.3385141571     8.6519758528      +3.75920%

The control supports weak current/port-pressure sensitivity to this coarse
membrane-grid choice. It does not show that the full transported-water field is
mesh independent; mean hydration changes appreciably. It also does not qualify
other designs, finer meshes or agreement with the paper.

report.json contains the full independent extracts, comparison and final-field
hashes. python-source/ preserves the actual imported uniform-membrane snapshot.
The distinct model revision is retained. This control is deliberately excluded
from the nine-case graded-reconstruction study, which has a different parser.
No CFD was launched or production/active case modified by this audit.
