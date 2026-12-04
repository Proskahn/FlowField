Isolated graded ACL/PEM mesh probe, v9

All 22 meshes pass the existing production check:
    checkMesh -allTopology -meshQuality

Coverage: CFC and IGA at coarse/medium/fine, plus all 16 corners of the four
normalized design variables at coarse resolution. No CFD solves were launched
by this verification task and no production or active case was modified.
Only the separate /private/tmp/p011-graded-model-snapshot/src model was used.

Reference-design results:
Mesh         Cells    Minimum face weight   Max nonorth [deg]   Max skewness
CFC coarse    9360          0.111111                0              2.82e-14
CFC medium   33984          0.118169                0              4.55e-14
CFC fine     91008          0.117848                0              8.27e-14
IGA coarse    9360          0.109248               22.1647          0.161150
IGA medium   33984          0.117746               22.1768          0.197746
IGA fine     91008          0.117530               22.1854          0.220990

Across all 22 meshes:
    Minimum face weight: 0.10785463 > required 0.1
    Maximum nonorthogonality: 40.29594 degrees < required 65
    Maximum skewness: 0.8004494 < required 1
All configured meshQualityDict checks report zero failing faces. The dictionary
is byte-for-byte identical to the existing production v9 dictionary. Every
case's input hashes were checked before and after the utilities; unchanged.
The isolated model source hashes were also checked unchanged. Maximum utility
concurrency was two Docker containers; no image was pulled.

Additional diagnostic, explicitly separate from production qualification

To print minimum face interpolation weights, an additional run used:
    checkMesh -allTopology -allGeometry -meshQuality
That optional -allGeometry mode reports one failed cell-determinant diagnostic
for the thin high-aspect cells, on all 22 meshes. The configured meshQualityDict
section still reports zero failures. This is not hidden or relabelled as a pass.
The untouched uniform-production CFC coarse control fails the same additional
diagnostic: 980 cells below its 0.001 threshold, versus 1448 in graded CFC coarse.
Its maximum aspect ratio is 155.0, versus 697.7 after ACL refinement. Thus the
optional diagnostic is not a new production gate, and it does not by itself
establish that grading broke mesh validity. Higher aspect ratio remains a
conditioning consideration for the separate coupled convergence checks.

Minimum face weights from -allGeometry agree with independent normal-distance
reconstruction within 1e-10. No threshold was relaxed, including the existing
0.1 minimum face weight. Neither test establishes current-density accuracy,
mesh-independent ranking or agreement with the paper; those require CFD runs.

Artifacts:
  summary.json                 Exact production results and complete hashes
  summary-extended.json        Original additional-diagnostic results
  <case>/log.checkMesh         Exact production check logs
  <case>/log.checkMesh.extended Additional diagnostic logs, including failures
  <case>/case.json             Original generated manifest and input hashes
  <case>/quality*.json         Parsed quality and independent face-weight check
  source/                     Copied isolated geometry/config/case generation
  uniform-CFC-coarse/          Unchanged production control's extra diagnostic
  check_graded_meshes.py       Reproducible generation/check harness

The immutable snapshot uses ACL grading ratio 8 toward PEM, symmetric membrane
grading ratio 8, and membrane counts 3/5/7. This archive is a probe, not a change
to the default production mesh or authorization to resume optimization.
