P011 production mesh promotion to v10

The production mesh now uses exactly the physically tested graded-probe mesh:
anode catalyst-layer cells graded 8:1 away from the PEM, symmetric 8:1 PEM
center-to-interface grading, and 3/5/7 membrane cells for coarse/medium/fine.
The negative-expansion sentinel was replaced by an explicit symmetric=True
argument with finite positive expansion. Degenerate one/two-cell symmetric
requests remain uniform; production PEM counts are all odd and at least three.
The cathode catalyst layer remains uniform. All other geometry, physical
parameters, solver sources, control defaults and quality thresholds are fixed.

Model revision: tapered-pemfc-two-phase-v10
Mesh policy: body-fitted-fixed-topology-v3
Cells coarse/medium/fine: 9,360 / 33,984 / 91,008

Before promotion, CFC and IGA cases at all three levels were generated using
the candidate source and compared against the immutable graded probe. All
34 physical input files per case (204 comparisons) were byte-identical.
This includes mesh coordinates/topology/materials, initial fields, physical
properties, numerical dictionaries, meshQualityDict and copied solver sources.
Only manifest revision/fingerprint/source/policy metadata differs. The exact
proven candidate geometry/config files were then copied into production.
default.json is byte-identical to the frozen v9 physical default configuration;
the new model revision changes instance identity and configuration fingerprints.
Old v9 and probe cases cannot be resumed or reinterpreted as production v10.

Validation

All 103 tests selected by test_p011*.py pass. The exact command and output hash
are in report.json; full output is p011-tests.txt. The new manufactured-source
regression integrates exp(-z/1.5 um) through the 12.9 um ACL independently of
the grading formula. Graded midpoint integration improves on the same-count
uniform grid at each resolution and converges monotonically under refinement.
It checks the source-localization discretization, not a fitted fuel-cell current.
Other new checks cover symmetric PEM grading/counts, positive API validation,
unchanged physical defaults, new identity, and rejection of earlier revisions.

The previous exact probe meshes passed the existing production command
checkMesh -allTopology -meshQuality for CFC/IGA at all three levels and all
16 design-bound corners at coarse resolution. No gate was relaxed. That
archive also discloses a failing extra -allGeometry determinant diagnostic
for thin high-aspect cells, which was present in the unchanged uniform control;
it must not be presented as a passing extra diagnostic. See
../graded-mesh-probe-v9/README.txt for the complete quality evidence.

This promotion launched no CFD. Fresh production-v10 cold-start controls and
the graded mesh study are being validated separately. Neither byte equivalence
nor the passing tests establish agreement with the paper. report.json keeps
paper_validated=false; no validation claims or published target values changed.

Artifacts
  report.json                     Promotion facts, source hashes and test command
  physical-input-equivalence.json  Original six-case proof, copied without edits
  default.json                    Frozen unchanged physical configuration
  p011-tests.txt                  Complete output: 103 tests, OK
  tests/                          Exact P011 test sources used
  python-source/flowfield/         Applied production source snapshot
  inventory.json                  SHA-256 inventory, excluding itself

Documentation/paper-spec files and all historical v9/probe cases were left
unchanged by this promotion task.
