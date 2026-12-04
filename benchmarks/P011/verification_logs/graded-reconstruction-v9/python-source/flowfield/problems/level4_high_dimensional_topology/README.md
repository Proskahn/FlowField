# Level IV — High-dimensional topology optimization

P003 implements a forward reconstruction of Behrou et al. (2019), DOI
10.1016/j.ijheatmasstransfer.2019.01.050. The design is a nodal field:
`(design_ny+1)*(design_nx+1)` bounded variables, C order with x varying fastest.
The default 33 by 65 nodes give 2,145 variables. The filtered/projected indicator
is 1 for porous channel and 0 for porous rib. It maps to an independent CFD mesh.

`p003/` owns filtering, projection, RAMP/SIMP properties, mesh generation,
coupled OpenFOAM solver, objectives, volume constraint and verification.
The exact volume gradient is available; a CFD objective adjoint and the paper's
GCMMA optimizer are not implemented. This is a numerically checked provisional
forward benchmark, not a validated reproduction of the optimized designs.

See `benchmarks/P003/README.md` and `docs/P003-replication-report.md` at the repo
root. Physics variants and latent-space decoders need their own configuration
identity; dimensionality alone does not decide the problem level.
