P011 graded anode catalyst-layer mesh reconstruction study

This archive is a numerical study of an isolated v9 mesh variant, not a claim of paper replication.
The anode catalyst cells grade toward the membrane by a fixed end-to-end ratio of 8.
The membrane uses symmetric ratio-8 grading and 3/5/7 cells on coarse/medium/fine meshes.
Physical parameters remain fixed. The warm protocol changes only voltage ramp iterations from 80 to 1.
Seven cases use verified same-material interpolation from converged original-v9 fields.
Two cold coarse controls independently test CFC/IGA fixed-point consistency.
All nine cases completed full new convergence and independent saved-field audits.

The canonical report matches report.json byte-for-byte:
/Users/zhuang/FlowField/benchmarks/P011/graded-reconstruction-validation.json

Declared gates (reported as obtained, without forcing a pass):
{
  "primary_variant": "graded-warm",
  "complete_CFC_IGA_three_mesh_matrix": true,
  "engineering_refinement_screen": 0.02,
  "caveat": "Refinement differences are numerical sensitivity estimates, not rigorous discretization-error or experimental-uncertainty bounds.",
  "rankings": {
    "current_density_A_cm2": {
      "IGA_minus_CFC": {
        "coarse": 0.16529459681743952,
        "medium": 0.1685061039801714,
        "fine": 0.17042708673981455
      },
      "same_sign_on_all_meshes": true,
      "combined_absolute_medium_fine_changes": 0.027474015407965346,
      "fine_difference_exceeds_combined_changes": true,
      "published_expected_direction_matches": true
    },
    "pressure_drop_Pa": {
      "IGA_minus_CFC": {
        "coarse": 1.2912057104576,
        "medium": 1.3513273940652963,
        "fine": 1.3753445002960882
      },
      "same_sign_on_all_meshes": true,
      "combined_absolute_medium_fine_changes": 0.1621122361882854,
      "fine_difference_exceeds_combined_changes": true,
      "published_expected_direction_matches": true
    },
    "objective": {
      "IGA_minus_CFC": {
        "coarse": 0.11276225228418468,
        "medium": 0.11649605562297394,
        "fine": 0.11784508951805783
      },
      "same_sign_on_all_meshes": true,
      "combined_absolute_medium_fine_changes": 0.00605021727067756,
      "fine_difference_exceeds_combined_changes": true,
      "published_expected_direction_matches": false
    }
  },
  "refinement_screen_passed": true,
  "ranking_resolution_screen_passed": true,
  "expected_published_ranking_screen_passed": false
}

Current and pressure comparisons at 0.4 V:
label | current A/cm2 | pressure Pa | current reference error | pressure reference error
warm-CFC-coarse | 1.03990715 | 4.71216138 | -13.492% | -66.886%
warm-CFC-medium | 1.06696988 | 4.92055711 | -11.241% | -65.421%
warm-CFC-fine | 1.0797464 | 4.98960467 | -10.178% | -64.936%
cold-CFC-coarse | 1.03989877 | 4.71217276 | -13.493% | -66.886%
warm-IGA-coarse | 1.20520175 | 6.00336709 | -15.761% | -62.596%
warm-IGA-medium | 1.23547599 | 6.2718845 | -13.645% | -60.923%
warm-IGA-fine | 1.25017348 | 6.36494917 | -12.618% | -60.343%
cold-IGA-coarse | 1.20520108 | 6.00338484 | -15.761% | -62.596%
warm-GA-medium | 1.23470083 | 6.31270048 | -10.066% | -60.247%

The 2% refinement and 5% paper-comparison screens are engineering thresholds, not rigorous error or experimental-uncertainty bounds.
The three-mesh design-ranking gate covers CFC and IGA. GA has only a medium holdout, so its ranking is not independently mesh resolved.
Coarse cold/warm current and pressure agree within 1e-4 relative for both CFC and IGA.
The separate nine-uniform-cell membrane control is not included: it uses a distinct parser/revision. Its mean transported membrane hydration shifts 3.7592%, despite sub-0.1% current/pressure changes.
The figures show the six warm CFC/IGA mesh cases. They exclude cold controls and the single GA holdout; those remain in the full report.
Spatial water comparisons retain the source phase ambiguity; no vapor/liquid equivalence is asserted.

Independent validation command:
PYTHONPATH=/private/tmp/p011-graded-model-snapshot/src .venv/bin/python scripts/validate_p011_reconstruction.py --study benchmarks/P011/graded-reconstruction-study.json --archive benchmarks/P011/verification_logs/graded-reconstruction-v9
The actual imported Python source, frozen configs, case metadata, source/field/binary hashes, solver sources, logs and independent extraction results are preserved here.
Saved fields stay in their recorded case directories; their SHA256 values are preserved and verified.
No calibration, production source edit, or CFD launch was performed by this archival audit.
