# Pressure observable and source consistency audit

The source PDF pages and source-pressure-audit.json verify the reported geometry,
objective, pressure and maximum cathode velocity. The exact PDF hash is recorded;
no full PDF or saved volume fields are copied here.

pressure-diagnostic.json and its CSV files were generated read-only by the
archived p011_pressure_diagnostic.py from the immutable cases listed inside.
The script distinguishes port area means, local extrema and whole-electrode
ranges. No alternative pressure measure was substituted into the objective.

The corrected-fullywet-E1p18-coarse case is a sensitivity scenario with saturated
conductivity, not the final default local-hydration closure. The old medium
case predates the Darcy correction. These cases are not a controlled mesh pair.

The target's maximum CFC velocity is 0.824 m/s (page 9); the old medium case gives
0.827634 m/s. Increasing inlet flow about threefold to match14.23Pa conflicts
with this independent observation. Corrected Darcy raises catalyst-layer gas
pressure extrema, but the inspected cathode range9.38465Pa and port mean4.79805Pa
still do not match14.23Pa. A pressure-definition ambiguity is not validation.

initial-field-comparison.json preserves the first diagnostic and its plane files.
The reusable diagnostic uses logical axial slabs, including for tapered cases.
All reported source/field distinctions are observations; no pressure fitting,
viscosity fitting or production-source modification was performed by this audit.
