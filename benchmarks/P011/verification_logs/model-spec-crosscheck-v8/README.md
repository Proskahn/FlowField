# P011 v8 model-specification cross-check

This archive records a read-only audit performed on 2026-12-04. It compares the
completed v8 fine-grid CFC and IGA fields with the assumptions and observables
reported by Li et al. and related primary sources. It does not change model
parameters, calibrate predictions, or certify agreement with the paper.

`hydration-and-charge-losses.json` contains the calculations, complete original
configurations, field/input hashes and the source and interface evaluations of
the net membrane water flux. `audit_cl_hydration.py` reproduces the calculations:

```bash
.venv/bin/python benchmarks/P011/verification_logs/model-spec-crosscheck-v8/audit_cl_hydration.py \
  --output /private/tmp/p011-v8-hydration-crosscheck-new.json
```

The original v8 case folders are required. The script refuses changed input
files, changed geometry source, a non-v8/local-hydration configuration, absent
convergence status, inconsistent material fields, or imbalanced electrode
currents. This is an additional diagnostic on cases previously qualified by
the full saved-field audit, not a replacement for that audit. Source snapshots
under `audit_dependencies` preserve the Python helper implementations used for
the report. The output cannot overwrite historical evidence.

## Hydration and net water transfer

The local equilibrium comparison uses the gas in the same catalyst-layer
control volume as the ionomer. The implemented v8 activity is RH + 2s; the
report also gives the gas-only equilibrium for comparison with the COMSOL
description. All means in this table are volume-weighted.

| Fine case | Anode CL transported / equilibrium lambda | Cathode CL transported / equilibrium lambda | PEM mean lambda | Net water/proton coefficient |
|---|---:|---:|---:|---:|
| CFC | 5.9989 / 6.3995 | 15.5171 / 14.4428 | 9.2442 | 0.297335 |
| IGA | 5.7625 / 6.1747 | 15.4769 / 14.3561 | 9.0356 | 0.290935 |

The net coefficient is the integrated anode-CL dissolved-water source divided
by Ia/F. Positive means transfer from anode to cathode. It is also independently
evaluated from the anode-CL/PEM face flux. It is **not** the intrinsic
electroosmotic coefficient 2.5 lambda/22: diffusion counteracts intrinsic drag.

At the configured sorption rate of 10/s, the anode ionomer is about 0.40 lambda
below equilibrium, while the cathode ionomer is about 1.1 lambda above it.
Consequently, a faster-sorption sensitivity is useful, but the large anode
drying from lambda 14 to roughly 6 is mainly associated with local gas RH
around 0.75. Setting the CL to gas equilibrium does not imply setting it to
fully saturated lambda 14.003. Faster sorption can improve anode conductivity
while reducing cathode conductivity; the coupled CFD result is needed to
determine its net effect. The sources do not identify 100/s or 1000/s as target
parameters, so those rates are diagnostic approaches toward local equilibrium.

## Charge-loss attribution

| Fine case | PEM loss (V) | Both CL ionic losses (V) | All electronic losses (V) | Bipolar-plate electronic loss (V) |
|---|---:|---:|---:|---:|
| CFC | 0.143440 | 0.038225 | 0.011988 | 0.003011 |
| IGA | 0.153628 | 0.040770 | 0.015743 | 0.003928 |

These losses come from reconstructed conservative charge fluxes times potential
differences, divided by total cell current. Internal face power is split equally
between adjoining cells, so assigning interface loss to a particular material
is conventional; the global sum does not depend on that split. The added plate
domains have a small electrical loss and cannot alone explain the remaining
current-density discrepancy.

## Source interpretation and holdouts

The target's wet-membrane assumption supports avoiding dehydration-dependent
PEM conductivity in its reconstruction. It does not uniquely prescribe CL
ionomer hydration, CL volume fraction, a net water coefficient or a phase-change
rate. The target's own mass-source equations include electroosmotic water, so
the impermeability assumption cannot consistently mean zero water transport.

COMSOL's official electroosmotic-water theory motivates a local gas/ionomer
equilibrium approximation in gas diffusion electrodes because their exchange
area is large and diffusion distance short. It separately describes finite
membrane-interface absorption resistance. This supports evaluating the local
CL equilibrium limit, but does not establish which options Li et al. selected.

The older Berning model cited directly by Li et al. assumes a wet membrane,
constant conductivity and noninteracting water/gas transport. It still includes
electroosmotic and pressure-driven water transport; the uniform water state
removes the concentration-diffusion term. Sivertsen and Djilali later also used
a fixed wet conductivity with an explicit membrane water-flux model. Thus a
wet-conductivity approximation can coexist with conservative water transport,
but its transported hydration and conductive hydration must be reported
separately.

The target Fig. 10(a,d) and adjoining text report cathode-channel oxygen minima
1.441/1.093 mol/m3 and water maxima 18.497/18.512 mol/m3 for CFC/IGA. The v8 fine
channel fields give oxygen minima 2.287/2.349 and water maxima 13.329/13.717.
These spatial observables are additional checks for changed closures. The
paper's displayed cutting planes and interfaces are not provided as datasets,
so this is a comparison with the named channel region, not exact sampling of
the authors' plot. The roughly 18 mol/m3 maximum previously observed across
the whole computed cathode occurs in the catalyst layer, not the channel.

`sources.json` records the primary sources, precise relevant sections and the
distinction between source statements and reconstruction choices.

## Active-area hypothesis

The target never explicitly writes a 2 mm pitch or 40 mm2 active area. These are
reconstruction inferences from the baseline 1 mm channel, 1 mm rib and 20 mm
length. They have additional support: the discussion in section 5.2, p9 says
that increasing outlet width reduces ridge width. This is inconsistent with
holding the rib at 1 mm while expanding the entire MEA. Figures 2, 5 and 8
depict aligned common-width GDL/CL/PEM layers; only the eight channel endpoint
dimensions are designated optimization variables. The drawings are schematic,
so they cannot prove an exact numerical MEA width.

For comparison, a hypothetical cathode-defined pitch of 1 mm plus local channel
width would give GA and IGA active areas of 49.28 and 49.41 mm2, respectively
(23.20% and 23.525% above baseline). The equivalent anode-defined areas would
instead be 35.48 and 37.92 mm2. Those different electrode widths would require
an additional, unreported rule for the common membrane and active area. Using
a rectangular width set by the largest cathode endpoint plus a 1 mm rib would
give still different areas, 50.66 and 52.24 mm2.

At fixed reference current, stoichiometry, inlet composition and 1 mm2 port,
the target inlet equations make velocity proportional to active area. The
cathode-defined variable-area hypothesis therefore increases IGA inlet
velocity by 23.525%, conflicting with the explicit common inlet-velocity
comparison in section 5.2. One could avoid that conflict by changing the
reference current or using a fixed-area feed calculation, but neither extra
rule is reported.

Normalizing a larger integrated current by the old 40 mm2 area could create an
apparent gain close to the reported 19.01%, even without a comparable local
current-density improvement. This numerical resemblance is not evidence that
the authors made that choice. No area or current normalization is changed in
response to this hypothesis. The fixed-pitch reconstruction remains the better
supported interpretation, and the lack of an explicit active-area statement
remains recorded as uncertainty.
