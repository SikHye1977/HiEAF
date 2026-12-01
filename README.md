# HiEAF: Hierarchical Emotion–Artifact Fusion

**Audio-visual deepfake detection using emotion-related temporal features and visual/audio artifacts**

HiEAF combines artifact detection scores from X3D-M and AASIST with emotion-based detection scores obtained by processing HSEmotion and emotion2vec+ seed feature sequences through GRU and Temporal Attention heads. It combines the two modalities within each evidence group, then uses learned final score fusion to estimate the probability that a clip is fake.

The study evaluates **three in-domain and six cross-dataset directions** across FakeAVCeleb, AV-Deepfake1M, and PolyGlotFake. This repository documents the completed HiEAF experiments and the MSOC comparison implementation. The manuscript is being reviewed by the authors; it is not yet a published paper.

- **Setup, execution, and resumption:** [QUICKSTART.md](QUICKSTART.md)
- **Common data loaders:** [src/dataloader](src/dataloader)
- **Separate MSOC baseline implementation:** [scripts/msoc_baseline](scripts/msoc_baseline)
- **Archived workstation training sources:** [reproduction/workstation_sources](reproduction/workstation_sources)

> Code and experiment artifacts are managed separately. A Git clone does not include the original media, complete fixed-split metadata, trained weights, feature caches, or manuscript result files. Re-evaluating a reported result requires the artifacts and settings associated with that run.

## 1. Architecture

![HiEAF architecture with video and audio artifact branches, emotion-based temporal heads, and hierarchical score fusion](docs/figures/figure1_architecture.png)

*Figure 1. HiEAF combines artifact and emotion-based detection scores through hierarchical score fusion. The audio emotion encoder shown as emotion2vec uses the emotion2vec+ seed checkpoint in this study.*

| Component | Input and processing | Training and output |
| --- | --- | --- |
| X3D-M | 128 RGB frames sampled uniformly across the video; 256×256 center crops | Initialized from Kinetics pretraining and trained with video manipulation labels; $A_v$ |
| AASIST | 16 kHz mono waveform | Randomly initialized and trained with audio manipulation labels; $A_a$ |
| HSEmotion | 128 frames at the same timestamps and crop regions as X3D | Frozen encoder producing frame-level embeddings and emotion-class probabilities |
| emotion2vec+ seed | 3-second windows of the original waveform with a 1-second hop; the entire waveform for short audio | Frozen encoder producing window-level embeddings and emotion-class probabilities |
| Video/audio temporal heads | Independent GRU + Temporal Attention heads operating on ordered feature sequences | Trained with the corresponding modality's manipulation labels; $E_v$, $E_a$ |
| Final fusion | Artifact-group and emotion-group scores | Coefficients fitted to clip labels from the source development set |

$E_v$ and $E_a$ are **fake-detection probabilities derived from emotion representations**. Emotion-class probabilities, such as happiness or sadness, are not used directly as fake scores. The visual pathway uses video center crops rather than face crops. The emotion encoders retain their respective class vocabularies and temporal sampling schemes.

$$
\widetilde{A}=1-(1-A_v)(1-A_a),\qquad
\widetilde{E}=1-(1-E_v)(1-E_a)
$$

$$
P(\mathrm{fake})=
\sigma\!\left[
w_A\,\mathrm{logit}(\widetilde{A})
+w_E\,\mathrm{logit}(\widetilde{E})+b
\right].
$$

Scores are clipped to $[10^{-6},1-10^{-6}]$ before the logit transform. The coefficients $w_A,w_E,b$ are fitted without sign constraints on the source development set and are not adjusted using target test data. See [fusion.py](scripts/trainable_or/fusion.py) for score fusion and [model.py](scripts/hierarchical_score_fusion_GRU_Temproal_Attention/model.py) for the temporal heads.

## 2. Datasets and evaluation protocol

These are **the clip counts used in this study**, not the sizes of the complete public datasets.

| Dataset | Abbreviation | Train | Dev | Test | Test Real / Fake |
| --- | --- | ---: | ---: | ---: | ---: |
| FakeAVCeleb | FAV | 14,724 | 3,147 | 3,126 | 60 / 3,066 |
| AV-Deepfake1M | AVDF1M | 14,724 | 3,147 | 120,327 | 30,049 / 90,278 |
| PolyGlotFake | PGF | 9,948 | 2,092 | 2,082 | 112 / 1,970 |

- **Training and evaluation:** Models are trained and selected using each source dataset's train/dev sets, then evaluated on its own test set and the other two datasets' test sets. Cross-dataset evaluation does not fine-tune models on target data.
- **AVDF1M partition:** The study uses a fixed research partition constructed from the public train/validation pool. Within this partition, class- and identity-stratified sampling with seed 42 selects train/dev subsets matching the FAV sizes. The research test set retains all 120,327 clips. These results are distinct from official challenge test scores.
- **Labels:** Real=0 and Fake=1. Video/audio branches use modality-specific labels, while final fusion uses clip labels. Unknown modality labels are not filled with inferred labels.
- **Model selection:** Checkpoints are selected by source-dev AUC, and final fusion is fitted on the same source development set. The classification threshold is 0.5.
- **Relationships between splits:** All methods use the same fixed clip lists. Clip-level separation does not necessarily imply complete separation of identities or original recordings. Overlap audits and sensitivity analyses were performed separately.

The fixed-split registry is [configs/fixed_manifests.json](configs/fixed_manifests.json). A machine-local path configuration example is provided in [configs/local_paths.example.yaml](configs/local_paths.example.yaml). Moving data must not regenerate sample IDs, splits, or labels.

## 3. Comparators and A/B conditions

| Name | Definition |
| --- | --- |
| **X3A** | Artifact-only baseline combining X3D-M and AASIST scores with probabilistic OR |
| **An artifact-only baseline with learned score adjustment** | Applies learned score adjustment to the same artifact scores to distinguish the contribution of added emotion information |
| **HiEAF** | Artifact/emotion group OR followed by learned final fusion |
| **MSOC** | External baseline using the ResNet pathway of the [official MSOC implementation](https://github.com/bok-bok/MSOC) on the study's fixed splits |

The score-adjusted comparator is referred to as **an artifact-only baseline with learned score adjustment**. Historical result keys are retained for compatibility.

| Manuscript/documentation label | X3D inference behavior | Precision | Historical code/result key |
| --- | --- | --- | --- |
| **A** | Uses BatchNorm statistics stored in the checkpoint | FP32, TF32 disabled | B |
| **B** | Uses statistics from each video; batch size 1, without updating stored BN statistics | FP32, TF32 disabled | C |
| **FP16 diagnostic** | Earlier numerical-precision diagnostic | FP16 | A |

The two main conditions compare **X3D inference statistics using the same weights**. AASIST uses stored statistics. MSOC is reported under its own native stored-BN/FP32 condition; the X3D-specific A/B intervention is not applied to MSOC.

MSOC is pinned to official commit `0014452f1efd1ca18b38357b0c25f0ff9df87c09`. This comparison uses a 1.2-second prefix containing 30 frames and the corresponding audio features. Its observation window differs from HiEAF/X3A, which use the full clip. This experiment does not reproduce the original MSOC paper's splits or reported numbers. See the [implementation and preprocessing notes](scripts/msoc_baseline/README.md).

## 4. Completed evaluation results

ROC-AUC is reported as a percentage; higher is better. MSOC uses its single native condition, while X3A and HiEAF use A/B as defined above. Values are point estimates from completed runs, rounded to two decimal places.

### In-domain

| Source → Target | MSOC | X3A · A | HiEAF · A | X3A · B | HiEAF · B |
| --- | ---: | ---: | ---: | ---: | ---: |
| FAV → FAV | 95.75 | 99.92 | 99.92 | 99.88 | 99.88 |
| AVDF1M → AVDF1M | 94.24 | 98.89 | 99.33 | 99.95 | 99.96 |
| PGF → PGF | 91.23 | 99.95 | 99.96 | 99.93 | 99.97 |

### Cross-dataset

| Source → Target | MSOC | X3A · A | HiEAF · A | X3A · B | HiEAF · B |
| --- | ---: | ---: | ---: | ---: | ---: |
| FAV → AVDF1M | 60.45 | 81.47 | 81.75 | 91.32 | 89.81 |
| FAV → PGF | 75.84 | 79.98 | 81.12 | 75.95 | 74.12 |
| AVDF1M → FAV | 70.46 | 34.22 | 44.06 | 79.69 | 80.77 |
| AVDF1M → PGF | 35.55 | 49.56 | 35.79 | 78.77 | 77.83 |
| PGF → FAV | 65.98 | 91.94 | 92.29 | 92.77 | 92.30 |
| PGF → AVDF1M | 39.97 | 49.94 | 49.25 | 54.84 | 53.33 |

Performance at a fixed threshold is interpreted separately from ROC-AUC. For example, **AVDF1M → AVDF1M under condition A** yields the following results. Higher Fake F1 and lower Real FPR are better.

| Method | ROC-AUC ↑ | Fake F1 ↑ | Real FPR ↓ |
| --- | ---: | ---: | ---: |
| MSOC | 94.24 | 83.87 | 3.76 |
| X3A | 98.89 | 88.67 | 75.90 |
| An artifact-only baseline with learned score adjustment | 98.89 | 97.06 | 12.40 |
| HiEAF | 99.33 | 97.83 | 10.27 |

HiEAF achieves strong in-domain performance and improvements in some cross-dataset conditions. The added contribution of emotion features is assessed against the score-adjusted artifact-only comparator. The full results also include decreases in performance depending on the transfer direction and normalization condition. GRU + Temporal Attention was not the best temporal aggregation method in every condition.

The preserved analysis artifact `reports/msoc_results_analysis_20261126/ANALYSIS.json` collects **63 evaluations** using matching test IDs and clip labels: nine source–target pairs × two conditions × three methods (X3A, the score-adjusted comparator, and HiEAF), plus nine MSOC evaluations. This file and the manuscript's full ROC-AUC/Fake F1/Real FPR tables are separate result artifacts and are not included in Git. Given the substantial class imbalance, Fake F1 should not be used alone to compare methods.

## 5. Experiment code map

Weights and caches were reused across stages, so no single early script produces all final manuscript results. Historical directory spellings (`attetnion`, `Temproal`, `Tempooral`) are retained to preserve links to run records. Subdirectory READMEs may describe readiness at the time of implementation; the results section above reflects the currently completed evaluation scope.

| Purpose | Entry point | Required prior artifacts |
| --- | --- | --- |
| FAV emotion sequences, GRU/Attention, and fixed-OR stage | [hierarchical_score_fusion_GRU_Temproal_Attention](scripts/hierarchical_score_fusion_GRU_Temproal_Attention/README.md) | FAV artifact results and pretrained emotion encoders |
| FAV learned final fusion | [trainable_or/experiment.py](scripts/trainable_or/experiment.py) | Completed FAV sequence caches and producer records |
| FAV A/B evaluation on FAV and AVDF1M | [reinforcement_p2/experiment.py](scripts/trainable_or_3way/reinforcement_p2/experiment.py) | P0/P1 results, FAV weights, and emotion scores |
| FAV A/B evaluation on PGF | [fav_pgf_bc/experiment.py](scripts/trainable_or_3way/fav_pgf_bc/experiment.py) | P2 results and existing PGF scores/caches |
| Evaluation of AVDF1M workstation weights | [workstation_evaluation/experiment.py](scripts/trainable_or_3way/workstation_evaluation/experiment.py) | Exported weights, settings, and verification bundle |
| Full AVDF1M evaluation including long audio | [workstation_audio_extension/experiment.py](scripts/trainable_or_3way/workstation_audio_extension/experiment.py) | The preceding evaluation and original media |
| AVDF1M emotion and final fusion | [workstation_fusion/experiment.py](scripts/trainable_or_3way/workstation_fusion/experiment.py) | Completed artifact scores and AVDF1M emotion heads/caches |
| PGF training and evaluation on all three test sets | [pgf_source/experiment.py](scripts/trainable_or_3way/pgf_source/experiment.py) | Fixed splits, media, and official pretrained assets |
| Optimized continuation of interrupted PGF training | [pgf_source_optimized/experiment.py](scripts/trainable_or_3way/pgf_source_optimized/experiment.py) | Parent PGF checkpoints, optimizer, and random-number-generator states |
| P0/P1: saved-score validation and statistical analysis | [reinforcement/experiment.py](scripts/trainable_or_3way/reinforcement/experiment.py) | Existing completed results and predictions |
| Temporal aggregation and order analysis | [reinforcement_temporal/experiment.py](scripts/trainable_or_3way/reinforcement_temporal/experiment.py) | Fixed sequences and existing weights/evaluations |
| Statistics and temporal analysis across all six transfer directions | [six_way_figures/experiment.py](scripts/trainable_or_3way/six_way_figures/experiment.py) | The source-specific evaluations and temporal analysis results |
| Identity-overlap sensitivity analysis | [overlap_sensitivity/experiment.py](scripts/trainable_or_3way/overlap_sensitivity/experiment.py) | Existing predictions and split/identity metadata |
| External MSOC training and nine-pair comparison | [msoc_baseline/experiment.py](scripts/msoc_baseline/experiment.py) | Separate environment, matching split metadata, and media |

The earlier [gated feature fusion](scripts/artifact_emotion_gated_attetnion_optimized/README.md) experiment uses 128-dimensional projections and a vector gate. It is separate from the final HiEAF hierarchical **score-fusion** architecture. ACRNN/CRNN is not used in the final emotion branch.

## 6. Reproduction scope and artifact management

- **Re-evaluating reported results:** Restore the run's best weights, BN buffers, fusion coefficients, fixed test lists, preprocessing, and A/B conditions together.
- **Cache-based reanalysis:** Use verified feature/prediction caches for fusion, statistical analysis, and temporal-head comparisons. Some analyses include head training and are not simple CSV aggregation.
- **New training:** Use a new output directory. The historical four-GPU FAV/AVDF1M training runs and single-GPU PGF training are separate runs. Retraining on the current PC is not assumed to produce weights that are bitwise identical to historical weights.

The [workstation source manifest](reproduction/workstation_sources/SOURCE_MANIFEST.json) records the provenance of the archived trainers. It is not a distribution containing all weights, data, and runtime environments. Preserve each run's `RUN.json`, completion records, checkpoints, and code version together.

| Path | Purpose |
| --- | --- |
| `src/` | Common data loaders, media processing, and models |
| `configs/` | Fixed-metadata references, model settings, and local-path examples |
| `scripts/` | Training, feature extraction, evaluation, statistical analysis, and MSOC comparison |
| `reproduction/` | Archived workstation training sources and provenance manifests |
| `tests/` | Shared-component checks |
| `checkpoints/`, `reports/`, `output/` | Separately managed weights, experiment artifacts, and manuscripts; not restored by cloning alone |
| `third_party/` | Official external code pinned by the relevant configuration |

Do not reuse a run's output directory for different settings or remove completion/hash checks. Validation of current Windows files for a new experiment is distinct from provenance verification when restoring a historical run.

## 7. Dataset and external-code sources

Follow each provider's access and usage conditions. Original media are not distributed in this repository.

- [FakeAVCeleb](https://github.com/DASH-Lab/FakeAVCeleb)
- [AV-Deepfake1M](https://github.com/ControlNet/AV-Deepfake1M)
- [PolyGlotFake](https://github.com/tobuta/PolyGlotFake)
- [Official AASIST code](https://github.com/clovaai/aasist), [external-code version pins](configs/third_party.lock.json)
- [emotion2vec+ seed](https://huggingface.co/emotion2vec/emotion2vec_plus_seed)
- [Official MSOC code](https://github.com/bok-bok/MSOC), [MSOC source checksums](scripts/msoc_baseline/upstream.lock.json)

## 8. Reproduction release

[Reproduction package instructions](reproduction/paper/README.md) separate Git code
from three external archives: fixed metadata/predictions, selected model assets,
and supplementary evidence. The portable evaluator verifies original hashes and
sample IDs before recomputing ROC-AUC, Fake F1 and Real FPR from saved predictions.

The prepared local release covers all 54 HiEAF/X3A-family main comparison rows.
MSOC code and its previously audited nine-row summary are preserved; the original
MSOC prediction ZIP and three checkpoints are currently unavailable locally.
Missing predictions are reported explicitly rather than replaced with summary values.
See the [release index](reproduction/paper/RELEASE_INDEX.json) for archive checksums
and scope. This is an evaluation release, not a guarantee of identical retraining.

Public distribution locations and paper citation details will be added once finalized.
No public release or paper DOI is implied by the prepared local archives.

Last updated: **2026-12-01**.
