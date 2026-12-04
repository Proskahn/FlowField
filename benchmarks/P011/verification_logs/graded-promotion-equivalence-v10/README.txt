Unapplied candidate equivalence evidence, prepared before production promotion

prepare_and_compare.py reconstructed the exact tested graded-probe source from
the archived v9 imported source plus the graded-mesh-probe-v9 source overlay.
It verified every recorded probe source hash before constructing the candidate.
Only geometry.py and the model-revision string in config.py were changed.

The candidate replaces the negative-expansion sentinel with an explicit
symmetric argument. Positive expansion 8 is used for both symmetric PEM
grading and one-sided ACL grading toward the PEM. The tested membrane counts
remain 3/5/7; every other resolution count remains the tested probe value.
The proposed identities are model tapered-pemfc-two-phase-v10 and mesh policy
body-fitted-fixed-topology-v3. Physical configuration defaults are unchanged.

CFC and IGA candidate cases were generated at coarse, medium and fine levels.
For all six cases, all 34 declared physical input files match the original
probe hashes and actual original file bytes: 204 direct byte comparisons.
This includes the complete polyMesh, ten initial fields, modelProperties,
solver sources, design.json and all four system dictionaries. Mesh-quality
thresholds and numerical solver inputs are therefore unchanged. Cell counts
are 9,360 / 33,984 / 91,008. Only manifest metadata changes: model revision,
configuration fingerprint, geometry-source hash, and mesh-policy label.

No production file was changed during this proof. No checkMesh or CFD solve
was launched. Existing 22-mesh production-quality results remain in
../graded-mesh-probe-v9; input equivalence does not add accuracy evidence.
The independent original v9 numerical results remain in ../wet-reconstruction-v9.

After this proof passed, production promotion was explicitly authorized.
The separate ../promotion-v10 archive records the exact applied sources,
unchanged physical default configuration, 103 passing P011 tests, and source
hashes. The candidate_only flag in this historical report describes the
state at the time of this proof, before that later promotion.

Artifacts:
  report.json                    Six-case input hashes and source provenance
  geometry.py.candidate           Exact proposed production geometry
  config.py.candidate             Exact proposed production configuration
  *.proposed.patch               Reviewable diffs against production v9
  prepare_and_compare.py          Reproducible preparation and comparison
  inventory.json                 SHA-256 inventory, excluding itself

Historical evidence is not overwritten by the script. Its generated candidate
source/cases are under the work_directory recorded in report.json. Existing
source archives and original cases are never edited by the reproduction.
