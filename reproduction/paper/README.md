# HiEAF manuscript reproduction package

This release separates **recomputing published tables from saved predictions**,
**rerunning inference with selected weights**, and **retraining models**. Cloning
the repository alone does not provide datasets, trained weights or predictions.

## Current scope

- The main HiEAF/X3A comparison has 54 rows: three sources, three targets, two
  X3D inference conditions and three methods. Original full-precision predictions
  and source-selected checkpoints are collected with historical SHA-256 checks.
- The third method is **an artifact-only baseline with learned score adjustment**.
  Its saved internal key remains `artifact_affine`. HiEAF is `M4` or
  `trainable_final`, depending on the original producer.
- Nine MSOC summary rows are preserved separately. The original prediction ZIP
  was audited previously but is currently unavailable on the disconnected E:
  drive. All three MSOC checkpoints were not supplied; the user requested code
  only for MSOC. Summary values are never passed off as recalculated predictions.
- Supplementary results, saved bootstrap draws, sequence-order predictions,
  selected temporal heads, overlap filters and figure source values are preserved.
  The new entrypoint recomputes the **main point metrics** only. Original analysis
  code is archived for the supplementary analyses; its historical paths/parent
  dependencies have not been converted into an independent new pipeline.
- There is no training, model inference, calibration or new bootstrap run during
  packaging. The builder validates hashes, IDs, labels and score ranges only.

## Files intended for Git

Keep this directory's Python code, requirements, documentation, release inventory
and checksum index in Git. Keep the existing `scripts/`, `src/`, `configs/` and
`reproduction/workstation_sources/` code and source pins. Also include the missing
local subset-builder dependency `scripts/trainable_or_3way/prepare_subset.py` and
the Windows dependency files listed in `GIT_FILES.txt` after review.

`GIT_FILES.txt` is the explicit publication list. Internal commit-history notes
are not part of the public code release.

Do **not** add the output directory, model binaries, prediction files, raw media,
feature caches, virtual environments or workstation-specific path configuration.
No staging, commit, push or history rewrite is performed by these tools.

## Separate distribution

The builder creates a new directory under `reports/`, containing three ZIP files:

| Archive | Contents |
| --- | --- |
| `HiEAF_core_20261201.zip` | Byte-preserved frozen manifests, eligibility and subset selection; portable nine-cohort ID/path views; original main predictions; fusion coefficients and receipts; code snapshot and evaluator |
| `HiEAF_models_20261201.zip` | 12 selected source-specific artifact/emotion checkpoints, frozen HSEmotion/emotion2vec+ seed assets, original workstation loaders/configuration, missing-MSOC manifest |
| `HiEAF_supplementary_20261201.zip` | Saved statistical results/draws, temporal ablation heads/predictions, overlap metadata/filters, figure data and manuscript evidence |

Extract all three into the **same new directory**; they share the identical
`payload/PACKAGE.json`. The provided verifier currently checks the complete
three-archive payload. `ARCHIVES.json` and `SHA256SUMS.txt` describe the ZIP files.
`PACKAGE_COMPLETE.json` reports packaging status, not scientific experiment
completion. `SOURCE_PRESERVATION.json` records original-file hashes and stays local
because it contains machine-specific absolute paths.

The existing archives retain their original source revision. A subsequent
commit-title-only history rewrite changed its ID from `68d1a4e` to `c98fa8a`
without changing any committed file tree. Both IDs are recorded in the release
index; the archive contents and checksums have not been rewritten.

Original metadata retain their historical paths, labels and condition keys.
`cohorts/<dataset>/<split>.jsonl` is an additional portable view, not a replacement
for the frozen originals. Set dataset roots on the recipient machine without
rewriting the historical manifests. This package does not contain video/audio media.
PGF modality labels in the portable view follow the saved metadata-based label
policy; original manifests retain their original unknown labels.

## Conditions and metrics

| Manuscript | Original result key | X3D inference |
| --- | --- | --- |
| A | B | Stored BN statistics, FP32 |
| B | C | Per-video BN statistics, FP32 |

The historical A condition is the separate FP16 diagnostic. AASIST uses stored
statistics in both main conditions. MSOC has its own native stored-statistics
evaluation; it is not an additional A/B experiment.

Fake is positive (1), Real is 0. Fake predictions use `score >= 0.5`.
ROC-AUC uses the unrounded saved scores. Fake F1 is
`2 TP / (2 TP + FP + FN)`; Real FPR is `FP / (FP + TN)`.
Every prediction cohort must match the frozen sample IDs and clip labels exactly.
No unknown-label filtering or new threshold selection occurs in this evaluator.

## Commands for the recipient (not run as an experiment during preparation)

Use this repository's Python environment. For prediction-only evaluation, the
three pinned CPU packages in `requirements.txt` are sufficient; CUDA/PyAV/Torch
are not imported by the evaluator.

```powershell
$python = './.venv/Scripts/python.exe'
$package = './reports/reproduction_package_20261201/payload'

# Verify bytes and prediction ID/label/score structure; no metric recomputation.
& $python './reproduction/paper/reproduce.py' verify --package $package

# Recompute the 54 available rows; explicitly mark the missing 9 MSOC rows.
# Use a new output directory each time.
& $python './reproduction/paper/reproduce.py' evaluate --package $package `
    --available-only --output './reports/recomputed_paper_tables_v1'
```

The output is `TABLE.csv` and `RESULTS.json`. A metric discrepancy larger than
`1e-12` fails instead of silently accepting a different result. Without
`--available-only`, missing published prediction files prevent evaluation.

To add the previously audited MSOC ZIP later, the original-workspace maintainer
can build a **new** package with `--msoc-results <ZIP>`. The archive's stored
SHA-256 must match; this does not train MSOC or substitute for missing weights.

```powershell
& $python './reproduction/paper/build_package.py' `
    --output './reports/reproduction_package_with_msoc_v2' `
    --msoc-results 'E:/MSOC_results_20261126_203308128.zip'
```

## What exact reproducibility means here

Saved-prediction evaluation is portable and does not require the raw media or
GPU. Checkpoint-based inference additionally requires the correct media,
preprocessing, upstream libraries and source-specific normalization policy.
Existing inference scripts are included as a committed source snapshot with the
selected weights and receipts; this package does not introduce a new standalone
raw-media inference runner or bypass their provenance checks.

Retraining is a separate experiment and is not guaranteed to produce identical
tensors or scores on different devices. The recovered FAV trainers are preserved,
but the full historical FAV `src` snapshot is not available. Recovery optimizer
states and very large feature caches are not included in this evaluation release.

Dataset and pretrained-model provider terms still apply. The local archives are
prepared for review; no public upload, repository release, DOI or distribution
permission is implied. Keep provider attribution and access conditions with any
subsequent release.
