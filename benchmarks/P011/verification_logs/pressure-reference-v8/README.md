# V8 final-case pressure and velocity diagnostics

This archive records all seven required final default-model cases: CFC and IGA
on coarse/medium/fine meshes, and GA on medium. The source and final fields were
read without modifying or executing any CFD case. The diagnostic distinguishes
port area-mean pressure (the unchanged objective observable), internal pressure
extrema, and peak channel velocity. Axial CSVs contain channel slab-volume means.

Source pressure/velocity claims are traced to the exact target PDF hash and its
page3/8/9 observations in source-pressure-audit.json; visual page evidence lives
in the existing pressure-reference-v7 archive. That source audit's earlier CFD
numbers are historical context, not the current v8 results.

No volume fields are archived. Their hashes, mesh hashes, final input metadata,
verification checks, exact case/design/result/status JSON, and raw case paths are retained for independent traceability. The recorded solver source snapshot is checked identical across all seven cases.
Numerical completion is not an assertion of paper agreement or benchmark readiness.
