# Momentum interpolation verification

Three immutable source groups are preserved separately: the original relaxed
interpolation, an isolated candidate patch, and the final production mode branch.
Their source and executable hashes differ and are recorded independently.

The original operator changed converged port pressure by2.84% when momentum
relaxation changed from0.5 to0.25. The final physical_diagonal mode agrees in
port pressure, interior pressure gradient, complete saved p/U fields and face
fluxes within2e-8 for the tested stable relaxation settings. The explicit legacy
mode and missing-key control reproduce the original behavior. The final eight
production cases all converged. The earlier legacy0.8 and candidate0.65 runs
diverged; their logs/histories remain visible and are not counted as passes.

Only compact diagnostics and source are archived. Face CSVs are losslessly gzip
compressed, with uncompressed hashes retained. Full volume fields are omitted;
their hashes and immutable raw directories are recorded in the summary report.
This establishes numerical parameter independence and duct bulk accuracy. It
neither validates14.23Pa against the paper nor changes the pressure observable.
