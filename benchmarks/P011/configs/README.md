# Source-informed P011 sensitivity configurations

## Current v10 default and wet-membrane reconstruction

`v10/default.json` is the frozen default shared by direct evaluation,
optimization and benchmarking. Its physical parameters are byte-identical to
`v9/default.json`; v10 changes the catalyst/membrane mesh and model identity.
The inherited v9 correction sets PEM conductivity to the
`saturated_vapor` closure: Springer's conductivity at hydration 14.003 and
the local temperature. Dissolved-water transport remains conservative and
the catalyst-layer ionomer conductivity still follows its local hydration.
This is a wet-PEM **conductivity assumption**, not a prescribed transported
water state. It follows the target's fully wetted assumption without fitting
the current density. The target does not specify a unique numerical wet
conductivity or the catalyst-layer ionomer closure.

The following explicit v9 scenarios test different interpretations; they do
not replace the default:

- `v9/all-wet-conductivity.json` also fixes the constitutive hydration in
  both catalyst layers. The ionomer volume-fraction correction remains.
- `v9/ideal-wet-net0.json` prescribes hydration 14.003, treats product water
  as vapor, omits condensation/liquid transport, and imposes zero net water
  crossover. This is a limiting case, not an inferred author setting.
- `v9/ideal-wet-net02.json` uses the same idealization with net crossover
  0.2 molecules per proton. This literature sensitivity is not the intrinsic
  electro-osmotic drag coefficient and is not a recovered target parameter.

The idealized water modes conserve the paired electrode sources and membrane
water flux; they introduce no hidden water reservoir. All configurations
retain the same reported kinetics, geometry and fixed inlet feeds. Results
must be checked against both CFC and IGA observations and mesh refinement.
Numerical convergence alone does not establish agreement with the paper.
Historical `v7`, `v8` and `v9` snapshots remain unchanged. A configuration alone
does not restore a historical mesher; historical re-audits use the archived
implementation and immutable case inputs. `v9/graded-warm-protocol.json` is a
validation protocol with ramp1 and recorded interpolated initial fields. The
production default retains ramp80 and fresh initialization.

## Historical kinetic scenarios

These full configurations supply selected omitted inputs using the exact reference
cited for the Butler–Volmer equations: Xia et al., *Energy Conversion and
Management* 247 (2021) 114707, DOI
[10.1016/j.enconman.2021.114707](https://doi.org/10.1016/j.enconman.2021.114707),
page 5, Table 2 and Eqs. 14–17. The source PDF's SHA-256 is
`0b92169a55a1b371a0d4dac92be5820339e40e1d7a2b1f1864182156ec87c864`.

The historical kinetic presets are explicit reconstruction scenarios, **not validated benchmark defaults**.
The target Li et al. (2026) paper does not confirm that all these omitted inputs
were inherited unchanged. See [the source audit](../reference-audit.json).

Both retain Li's reported temperature, geometry, transport data, exchange
currents (1.05e10 and 100 A/m³), and concentration references (40.88 mol/m³).
Xia supplies four effective branch coefficients of 1, hydrogen/oxygen reaction
orders 0.5/1, open-circuit voltage 1.1 V and CL porosity 0.3. No extra electron
or catalyst-area factor is applied.

- `li2026-xia2021-constant-j0.json`: zero activation energies implement the
  literal temperature-independent reference currents in the published
  equations. The Butler–Volmer exponents still use local temperature. This
  does not establish the authors' unreported Fluent temperature settings.
- `li2026-xia2021-assumed-arrhenius.json`: the same inputs, with the previous
  reconstruction's assumed activation energies (20/66 kJ/mol) and reference
  temperature (343.14 K), to isolate sensitivity to that unresolved law.

Xia's different cathode current (21500 A/m³) and printed H2/O2 references
(3.39/56.4 mol/m³) are not substituted for Li's explicit values. The inlet
reference current, membrane transport, and other supplementary closures retain
the declared reconstruction assumptions; no parameter is fitted to power or
pressure. Numerical convergence cannot establish quantitative paper replication.

Run either configuration in a fresh directory, for example:

```bash
.venv/bin/python -m flowfield p011 evaluate --design CFC \
  --config benchmarks/P011/configs/li2026-xia2021-constant-j0.json \
  --backend native --timeout 14400 --case runs/p011-xia-sensitivity-new
```
