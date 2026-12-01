# HiEAF Quickstart

This guide covers the **Windows execution workflows used in the current study**. See [README.md](README.md) for the architecture, dataset sizes, and results. Run the commands below in **PowerShell at the repository root**. Do not include terminal prompt text such as `PS C:\...>` when copying commands, and do not run these PowerShell examples in CMD.

**Choose a workflow before starting.**

| Goal | Prerequisites | Start here |
| --- | --- | --- |
| Re-evaluate reported manuscript results | Matching weights, BN state, fusion coefficients, fixed sample lists, and producer records | Source-specific evaluation workflows in Section 3 |
| Retrain FAV emotion heads and final fusion | Completed FAV sequence caches and artifact-run records | Section 3.1 |
| Train on PGF and evaluate all three test sets | Fixed metadata, media, and pretrained assets | Section 3.3 |
| Retrain the external MSOC baseline | Separate environment, fixed-metadata bundle, and media | Section 4 |
| Run statistical and temporal aggregation analyses | Completed source-specific results, predictions, and feature caches | Section 5 |

Cloning the repository alone is not sufficient to reproduce the full manuscript. Restore missing inputs from the original experiment artifacts. Substituting newly generated splits or different weights produces a different experiment.

## 1. Environment

### 1.1 HiEAF environment

The reference setup uses Windows, Python 3.10, this checkout's `.venv`, and an NVIDIA GPU with CUDA support. On an existing HiEAF machine, keep the validated environment.

| Item | HiEAF Windows environment | MSOC Blackwell environment |
| --- | --- | --- |
| Python | 3.10 | 3.10 |
| PyTorch | 2.5.1 + CUDA 12.1 | 2.7.1 + CUDA 12.8 |
| Installation | Instructions below | Section 4, in a separate checkout |
| Purpose | HiEAF training, evaluation, and analysis | MSOC ResNet comparison |

**Do not copy the HiEAF CUDA 12.1 environment directly to Blackwell.** The validated Blackwell workflow described here is for MSOC. Historical Linux four-GPU training environments are documented in the archived workstation records.

Use the following setup only in a new HiEAF checkout. Python 3.10 must already be installed. Activating the virtual environment is optional because the commands invoke its Python executable directly.

~~~powershell
$ErrorActionPreference = 'Stop'
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned

if (-not (Test-Path './.venv/Scripts/python.exe')) {
    py -3.10 -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw 'Failed to create the Python 3.10 virtual environment' }
}
$python = './.venv/Scripts/python.exe'
& $python --version
~~~

Install all packages through `$python`. Do not rerun the installation commands below in an environment already used for experiments.

~~~powershell
& $python -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { throw 'Failed to prepare pip' }

& $python -m pip install torch==2.5.1+cu121 torchvision==0.20.1+cu121 torchaudio==2.5.1+cu121 --index-url https://download.pytorch.org/whl/cu121 --extra-index-url https://pypi.org/simple
if ($LASTEXITCODE -ne 0) { throw 'PyTorch installation failed' }

& $python -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) { throw 'Core dependency installation failed' }

& $python -m pip install funasr==1.2.6 transformers==4.49.0 peft==0.14.0 huggingface-hub==0.28.1 hsemotion==0.3.0 timm==0.9.16 imageio-ffmpeg==0.6.0 matplotlib==3.10.9
if ($LASTEXITCODE -ne 0) { throw 'Emotion encoder and analysis dependency installation failed' }

& $python -m pip check
if ($LASTEXITCODE -ne 0) { throw 'Resolve the reported dependency conflicts' }
~~~

[requirements.txt](requirements.txt) covers the core model and media dependencies. Emotion encoder and analysis packages are listed separately above. These are the main package versions used in the current Windows environment, not a complete environment lock for every historical run.

Prepare FFmpeg inside the virtual environment and check the GPU. Python source is passed through standard input to avoid quoting issues in PowerShell 5.1.

~~~powershell
@'
from pathlib import Path
import shutil
import sys
import imageio_ffmpeg
import torch

target = Path(sys.executable).parent / "ffmpeg.exe"
if not target.exists():
    shutil.copy2(imageio_ffmpeg.get_ffmpeg_exe(), target)
print("Python:", sys.version)
print("Torch:", torch.__version__, "CUDA:", torch.version.cuda)
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "unavailable")
print("FFmpeg:", target)
'@ | & $python -
if ($LASTEXITCODE -ne 0) { throw 'Environment check failed' }
~~~

The convenience launcher [scripts/run.ps1](scripts/run.ps1) uses the repository's virtual environment, UTF-8 output, and FFmpeg path.

~~~powershell
./scripts/run.ps1 scripts/trainable_or/experiment.py --help
~~~

### 1.2 Official model code and pretrained assets

Download the official AASIST code only if it is absent from the new checkout. If the directory already exists, check its revision before making changes; do not overwrite a different version.

~~~powershell
if (-not (Test-Path './third_party/aasist')) {
    git -c core.autocrlf=false clone https://github.com/clovaai/aasist third_party/aasist
    if ($LASTEXITCODE -ne 0) { throw 'AASIST download failed' }
    git -C third_party/aasist checkout a04c9863f63d44471dde8a6abcb3b082b07cd1d1
    if ($LASTEXITCODE -ne 0) { throw 'Failed to check out the pinned AASIST revision' }
}
git -C third_party/aasist rev-parse HEAD
~~~

Do not reinstall the AASIST repository's entire historical requirements list into the current environment. Prepare the following assets separately before HiEAF feature extraction.

| Asset | Default path / version |
| --- | --- |
| Initial X3D-M Kinetics weights | `checkpoints/pretrained/X3D_M.pyth`; distinct from a best checkpoint trained on a source dataset |
| HSEmotion | `checkpoints/pretrained/hsemotion/enet_b0_8_best_afew.pt` |
| emotion2vec+ seed | Complete snapshot at `checkpoints/pretrained/emotion2vec_plus_seed/7be9a30d52bdc793cc24e6f7d25358d6648927c1/` |
| Source-specific trained weights | Each run's best X3D/AASIST weights, emotion heads, fusion coefficients, and producer records |

The expected pretrained assets for new training are also recorded in `PINNED_ASSETS` in [pgf_source/inputs.py](scripts/trainable_or_3way/pgf_source/inputs.py). Emotion encoders use local snapshots; installing their Python packages does not prepare the model files.

## 2. Data and fixed metadata

Obtain original media from the respective dataset providers. **Restore the exact study lists instead of randomly repartitioning FAV, AVDF1M, or PGF.**

| Required external artifact | Default location |
| --- | --- |
| Fixed manifests and summaries for all three datasets | `reports/fixed_splits_v1_release/{FAV,AVDF1M,PGF}/split_manifest.jsonl` and `split_summary.json` |
| Shared sample-eligibility records | `reports/phase0_v1/eligibility_v4.jsonl` |
| AVDF1M train/dev selection lists and records | `scripts/trainable_or_3way/subsets/AVDF1M_fav_size_seed42/` |
| Original evidence for PGF modality labels | PGF metadata and the label-verification records referenced by the run |
| Additional artifacts for historical re-evaluation | `RUN.json`, completion records, checkpoints, caches, predictions, and parent-run records |

[configs/fixed_manifests.json](configs/fixed_manifests.json) registers metadata paths and checksums; it **does not contain the sample lists themselves**. Retrieve missing metadata from the original experiment artifacts.

Configure current machine paths in a separate local file.

~~~powershell
if (-not (Test-Path './configs/local_paths.yaml')) {
    Copy-Item -LiteralPath './configs/local_paths.example.yaml' -Destination './configs/local_paths.yaml'
}
notepad ./configs/local_paths.yaml
~~~

Set `fav_root`, `avdf1m_root`, `pgf_root`, the `target` entries under `media_roots`, and the emotion encoder paths to their actual locations. Do not modify the fixed manifests' IDs, splits, labels, or checksums.

New `trainable_or_3way` Windows experiments validate current file availability and size, IDs, labels, splits, and decoding. Restoring historical workstation results or caches also requires the relevant provenance and cache-consistency checks. Some caches are bound to file sizes and modification times, so copying media to a new PC does not automatically make an existing cache valid.

## 3. HiEAF workflows

The `replay_...` outputs below are examples of new directories that preserve existing results. **When resuming, keep the output path and settings used for the initial run.** A successful `preflight` indicates readiness, not completed training or evaluation.

### 3.1 FAV: emotion heads and final fusion

This workflow trains emotion heads and final fusion using completed FAV sequence caches. It does not train X3D or AASIST from scratch. The source directory must contain the caches, their producer `RUN.json`, completion records, and related inputs.

~~~powershell
$exp = './scripts/trainable_or/experiment.py'
$source = './reports/hierarchical_score_fusion_gru_temporal_attention_fav_v1/seed_42'
$out = './reports/replay_trainable_or_fav_v1/seed_42'

./scripts/run.ps1 $exp preflight --source $source --output $out --device cuda:0
if ($LASTEXITCODE -ne 0) { throw 'FAV preflight failed: check for missing inputs' }
./scripts/run.ps1 $exp run --source $source --output $out --device cuda:0
~~~

After an interruption, add `--resume`:

~~~powershell
./scripts/run.ps1 $exp run --source $source --output $out --device cuda:0 --resume
~~~

The manuscript's A/B evaluations require the following downstream workflows.

| Step | Command entry point | Prerequisites and scope |
| --- | --- | --- |
| 1 | `p0`, `p1` in `scripts/trainable_or_3way/reinforcement/experiment.py` | Audit and saved-score analysis of existing completed source-specific runs |
| 2 | `preflight`, `run` in `scripts/trainable_or_3way/reinforcement_p2/experiment.py` | P0/P1 results and FAV weights; evaluates FAV and AVDF1M |
| 3 | `preflight`, `run` in `scripts/trainable_or_3way/fav_pgf_bc/experiment.py` | P2 results and existing PGF inputs; evaluates FAV → PGF |

For example, after restoring the existing P0/P1 artifacts:

~~~powershell
$p2 = './scripts/trainable_or_3way/reinforcement_p2/experiment.py'
$p1out = './reports/fav_avdf1m_reinforcement_v1'
$p2out = './reports/replay_fav_p2_v1'
./scripts/run.ps1 $p2 preflight --parent $p1out --output $p2out --device cuda:0
if ($LASTEXITCODE -ne 0) { throw 'Restore the required P2 inputs' }
./scripts/run.ps1 $p2 run --parent $p1out --output $p2out --device cuda:0
~~~

Changing `--parent` does not automatically relocate every upstream input. Check all weights, caches, and parent records referenced by the run.

### 3.2 AVDF1M: final evaluation of workstation weights

The manuscript's final AVDF1M results combine evaluation of workstation-trained artifact weights with existing emotion heads.

1. `workstation_evaluation/experiment.py`: verifies the exported weights/settings bundle and evaluates artifact models.
2. `workstation_audio_extension/experiment.py`: processes the complete AVDF1M test set, including long audio.
3. `workstation_fusion/experiment.py`: refits fusion on source dev using the resulting artifact scores and existing emotion scores, then evaluates all three test sets.

All three files are under `scripts/trainable_or_3way/`. The following example reruns only Step 3 after restoring Steps 1–2 and the emotion inputs.

~~~powershell
$exp = './scripts/trainable_or_3way/workstation_fusion/experiment.py'
$artifact = './reports/workstation_baseline_full_audio_v2'
$emotion = './reports/trainable_or_3way_fav_size_matched_v1/source_AVDF1M/seed_42'
$out = './reports/replay_workstation_fusion_v1/source_AVDF1M/seed_42'
./scripts/run.ps1 $exp run --artifact-root $artifact --emotion-root $emotion --targets AVDF1M FAV PGF --output $out
~~~

This stage processes saved scores and has no GPU option. Retraining the artifact weights requires the [archived workstation sources](reproduction/workstation_sources/SOURCE_MANIFEST.json) and their original settings. Running the earlier `trainable_or_3way/experiment.py` alone does not reproduce the final workstation weights.

### 3.3 PGF: new training and evaluation on PGF, FAV, and AVDF1M

With fixed metadata, official assets, and original media in place, this workflow performs artifact training, emotion feature extraction, temporal-head training, source-dev fusion fitting, and A/B evaluation. Compatible existing test feature caches are reused after validation.

The current implementation restricts feature caches to `D:/datasets/experiment_cache/pgf_source_v1` and its subdirectories. On a machine without this drive layout, the path policy must be ported and validated in code; `--cache-root` alone cannot select an arbitrary drive.

~~~powershell
$exp = './scripts/trainable_or_3way/pgf_source/experiment.py'
$out = './reports/replay_pgf_v1/source_PGF/seed_42'
$cache = 'D:/datasets/experiment_cache/pgf_source_v1/replay_01'

./scripts/run.ps1 $exp preflight --output $out --cache-root $cache --device cuda:0
if ($LASTEXITCODE -ne 0) { throw 'PGF preflight failed' }
./scripts/run.ps1 $exp run --output $out --cache-root $cache --device cuda:0
~~~

Defaults are 20 artifact epochs, 20 emotion-head epochs, head batch size 8, and seed 42. Repeat the same `run` command to resume after interruption. The completed manuscript run continued from this parent workflow through `pgf_source_optimized`. **Its `migrate` command transfers existing checkpoint, optimizer, random-number-generator, and BN states; it is not an entry point for starting fresh training.**

## 4. MSOC: nine-pair comparison in a separate Blackwell environment

Use a **separate checkout** to preserve the HiEAF virtual environment. With Python 3.10 and Git installed, run the following at that checkout's root:

~~~powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
./scripts/msoc_baseline/setup_blackwell.ps1
if ($LASTEXITCODE -ne 0) { throw 'MSOC environment setup failed' }
~~~

The installer prepares PyTorch 2.7.1/CUDA 12.8, MSOC dependencies, and pinned official sources, then checks GPU operation. It does not start training. See [BLACKWELL.md](scripts/msoc_baseline/BLACKWELL.md) for details.

Place the three datasets' media and the separately supplied `MSOC_metadata_20261126.zip` and `.zip.sha256` files under the dataset parent directory. The bundle contains fixed splits, AVDF1M selection lists, PGF label evidence, and the preserved HiEAF comparison reference. Running MSOC alone does not require copying the large HiEAF feature caches.

~~~powershell
$python = './.venv/Scripts/python.exe'
& $python -m scripts.msoc_baseline.configure_data --datasets-dir 'D:/datasets'
if ($LASTEXITCODE -ne 0) { throw 'MSOC data-path configuration failed' }
~~~

Change `--datasets-dir` if the data are stored elsewhere. Use the generated `scripts/msoc_baseline/data.local.json`.

~~~powershell
$exp = './scripts/msoc_baseline/experiment.py'
$data = './scripts/msoc_baseline/data.local.json'
$out = './reports/msoc_blackwell_resnet_seed42_replay_v1'

& $python $exp preflight --data-config $data --output $out --device cuda:0
if ($LASTEXITCODE -ne 0) { throw 'MSOC preflight failed' }
& $python $exp run --sources FAV AVDF1M PGF --targets FAV AVDF1M PGF --data-config $data --output $out --device cuda:0
~~~

Defaults are **ResNet, 30 epochs, batch size 64, seed 42, BF16 training, and FP32 evaluation**. Models are selected by source-dev AUC. Media caches are created during the first run. Changes to the model or observation window should be managed as a separate comparison experiment.

~~~powershell
& $python $exp status --output $out
& $python $exp compare --data-config $data --output $out
~~~

`SUMMARY.csv` contains MSOC evaluations. `COMPARISON_WITH_HIEAF.csv` compares them with existing HiEAF/X3A results after checking identical test IDs and clip labels. Once all evaluations are complete, it combines nine MSOC rows with 54 preserved reference rows. Repeat the same `run` command to resume.

## 5. Statistical and temporal analyses

The [six-direction analysis entry point](scripts/trainable_or_3way/six_way_figures/experiment.py) supports `preflight`, `all`, `fig2`, `fig3a`, `fig3b`, `export`, `status`, and `verify`.

It depends on the existing FAV P2, FAV → PGF A/B, AVDF1M workstation fusion, optimized PGF, and temporal-analysis runs. Restore those artifacts before use. Changing `--output` does not automatically change input paths.

~~~powershell
$exp = './scripts/trainable_or_3way/six_way_figures/experiment.py'
$out = './reports/replay_six_way_figures_v1'
./scripts/run.ps1 $exp preflight --output $out --device cuda:0
if ($LASTEXITCODE -ne 0) { throw 'Check the prerequisite analysis results' }
./scripts/run.ps1 $exp all --output $out --device cuda:0
~~~

`all` includes temporal-head training/inference where needed, as well as bootstrap analysis. It is not entirely CPU-only score aggregation. Historical `fig2/fig3` code names may differ from the latest manuscript's figure numbers.

## 6. Interruption, resumption, and completion checks

| Workflow | Resume | Verify completion |
| --- | --- | --- |
| `trainable_or` | Repeat `run` with `--resume` | `verify --output ...` |
| `pgf_source`, `reinforcement_p2`, `fav_pgf_bc`, `six_way_figures` | Repeat the command with identical output, inputs, and settings | `verify --output ...` |
| `workstation_fusion` | Repeat the same `run` command | `verify --output ...` |
| MSOC | Repeat the same `run` command | Check `status` and pipeline completion records; use `compare` to validate results and test lists |

- Request interruption with Ctrl+C as instructed by the workflow, then wait for saving to finish. After a forced termination, execution resumes from the last committed save boundary. Save granularity differs by workflow.
- Progress, elapsed time, and ETA usually refer to the **current stage or epoch**. They do not necessarily include subsequent feature extraction, dev evaluation, or test evaluation.
- `STATUS.json` is the last saved status, not proof that the process is currently alive. Some workflows use `STOP_REQUESTED` as an explicit stop-request file; check the workflow's instructions before resuming.
- Keeping only the `best` checkpoint is insufficient to resume training in the same state. Preserve the recovery checkpoint, optimizer, random-number-generator and BN states, progress position, and cache completion records.
- Do not let different processes write to the same output directory. Use a new directory when changing settings, splits, or code for a new experiment.
- `BLOCKED`, a traceback, `[FAILED]`, or a nonzero exit code does not indicate successful completion. Existing partial artifacts must pass completion verification before being used as final results.
- If hashes or parent records do not match, first check the actual inputs and code version. Do not overwrite original records or remove verification to force resumption.

## 7. Minimum transfer bundle for another PC

**Common inputs:** Code revision, execution command and environment information, fixed metadata, machine-local path settings, and media for the selected sample IDs.

**HiEAF re-evaluation:** Also include source-specific artifact/emotion-head weights, BN state, fusion coefficients, caches, and parent/completion records. For workstation results, include the verification material from the original export bundle.

**MSOC retraining:** Fixed-metadata ZIP and checksum, media, official source lock, and a separate MSOC environment. The metadata bundle includes the existing comparison reference, so comparison tables can be generated without all HiEAF weights.

Keep re-evaluation of exact historical results distinct from retraining in a new environment, and store new results separately from the original manuscript results.

## 8. Recompute manuscript tables without model inference

Use the [separate reproduction package](reproduction/paper/README.md). Extract its
three archives together, then use `reproduction/paper/reproduce.py verify` to check
hashes and cohort membership. The `evaluate` command recomputes main point metrics
from saved predictions into a new output directory; it does not run the models.
Current MSOC predictions are missing locally, so the 54 available HiEAF/X3A-family
rows require explicit `--available-only` and are reported as partial coverage of
the full 63-row comparison. See the package README for exact commands and scope.

Last updated: **2026-12-01**.
