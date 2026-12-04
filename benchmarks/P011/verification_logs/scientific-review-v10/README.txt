Scientific review of the explicit P011 v10 reconstruction

The supported claim is numerical verification of an explicit reconstruction
under declared constitutive approximations. It is not replication or validation
of the paper's quantitative CFD results. Numerical qualification, mesh
sensitivity, reference-observable agreement and recovery of author inputs are
distinct questions. Only completed and independently audited cases can support
numerical claims; passing tests alone is not a coupled CFD validation result.

Retain the chosen wet-PEM conductivity default as an explicit approximation.
Li2026 applies full wetting to the PEM, without specifying water content or a
conductivity law. Springer saturated-vapor conductivity is therefore a
source-informed reconstruction choice, not a recovered author parameter. The
Sivertsen/Djilali primary paper separately demonstrates the legitimate modeling
practice of fixing hydrated conductivity while retaining water transport.
The chosen implementation evaluates the PEM conductivity at lambda_sigma=14.003
and local temperature, while transported water and CL conductivity remain local.
It does not impose a uniformly saturated transported membrane state. The graded
CFC coarse result has mean transported membrane lambda about 8.34; calling this
a literally fully hydrated water-state model would be incorrect. No source
requires saturation of all CL ionomer. Intrinsic drag must not be relabelled net
crossover; the net 0 and 0.2 cases remain diagnostic assumptions.

No additional source/sign/unit or pressure-extraction defect was confirmed by
this review. The paired water sources, I/(2F) total reaction water, species
Faraday factors and S/cm-to-S/m conductivity conversion are consistent. The
existing port-mean static pressure difference is supported by pumping-work
dimensions and the paper's delta-p workflow. Static/total and extrema choices
are different observables; they must not be switched to force a target match.
The completed pressure audits find no reporting change that closes the gap.
Whole-electrode extrema additionally mix two disconnected gas domains.

The velocity frame is a known model-form limitation, separate from missing
author parameters. The solver's sum-zero diffusive molar flux identifies its
bulk velocity as molar-average. Species-weighted mass flux is conservative.
However, standard Newtonian and porous bulk closures are applied to that
velocity without all stress/drag corrections required to express ordinary
mass-average momentum in the molar frame. This is a declared reduced closure,
not an exact change of variables. It is not an algebraic contradiction in the
defined reduced equations, nor evidence of lost species mass. It is also not
a fully consistent reconstruction of the paper's ordinary barycentric momentum
model, and must not be dismissed as merely an unidentified material parameter.

Low Reynolds number suppresses inertia, not the viscous/porous corrections.
The frozen-field audit found small relative channel frame differences but much
larger CL differences. It therefore does not justify a universal small-error
claim. Conversely, it does not demonstrate that a coupled mass-frame re-solve
would recover the missing factor-three port pressure. Changing only continuity,
renaming U, or postprocessing the old velocity is not a valid correction.
transform-outline.txt specifies the minimum scope of a future consistent
mass-frame experiment. No such model branch, source edit or CFD solve was made
for this review.

The graded mesh addresses a demonstrated discretization limitation: a thin
anode reaction layer was poorly resolved by uniform CL cells. The promotion
preserves the physically tested probe inputs exactly, retains every quality
threshold, and has 103 passing P011 tests. The separate membrane-grid control
shows weak current/port-pressure sensitivity for CFC coarse, but appreciable
mean-hydration sensitivity; it does not prove all water fields mesh independent.
The final graded refinement/ranking matrix and fresh-v10 cold controls are
separate campaign evidence. This review does not pre-empt their outcome.

There is no source contradiction requiring replacement of the v10 wet-PEM
conductivity choice with prescribed hydration everywhere. Missing CL phase
fraction, membrane transport, sorption, phase exchange and mixture closures
remain declared reconstruction assumptions. Changing them to match one current
or pressure datum would be calibration, not recovery of missing author inputs.

Artifacts:
  review.json              Decisions, limitations and reviewed case snapshot
  transform-outline.txt    Face units, equations and necessary change/audit scope
  sources.json             Primary source and code/audit paths with SHA-256 hashes
  audits/                  Frozen copies of the reviewed evidence summaries
  inventory.json           SHA-256 inventory, excluding itself

The root task owns the final documentation and user-facing conclusion. This
review makes no new model edit and grants no paper-benchmark readiness claim.
