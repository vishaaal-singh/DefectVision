# DefectVision

Industrial visual anomaly detection and defect localization with normal-only model fitting. The first planned baseline is PatchCore on MVTec AD Bottle, followed by PaDiM.

**Status** — All six full Bottle, Metal Nut and Screw PatchCore/PaDiM baselines passed fitting, CPU portability, validation and repeated CPU benchmarks. Calibration candidates and comparison reports are saved. Final selection, ablations and held-out evaluation are pending.

See the [handoff](PROJECT_LOG.md) for environment and acquisition details, the [plan](PROJECT_PLAN.md) for evaluation design and the [registry](EXPERIMENTS.md) for runs.

## Six-model validation comparison

Full Metal Nut and Screw PaDiM models from PBS jobs 1201830 and 1201831 are in artifacts/phase11b-retrieved/{category}/full/. After checking SHA256SUMS, reproduce their validation and latency using the multi-category commands below with this model directory and `--algorithm padim`. Experiment IDs are MNT-PD-BASE-001 and SCR-PD-BASE-001. Generate the six-model report from saved verified outputs with a fresh output folder.

```powershell
.\.venv\Scripts\python.exe -m scripts.compare_six --output artifacts/evaluation/six-model-comparison
```

The comparison reports identical frozen category inventories for each algorithm pair, separate validation thresholds, ranking and threshold-dependent metrics, fitting resources and repeated CPU latency. PatchCore has higher validation pixel AP/F1 in each category, while PaDiM has lower CPU latency. Both configurations remain candidates pending reviewed final selection.

## Multi-category PatchCore validation

Metal Nut PBS 1201783 and Screw PBS 1201791 completed with exit 0. Identical PatchCore configuration, separate frozen category manifests, artifacts and thresholds. The verified full model folders are artifacts/phase11a-retrieved/metal_nut/full/ and artifacts/phase11a-retrieved/screw/full/. Verify SHA256SUMS against the source before loading and use new output directories when repeating.

```powershell
$env:HF_HUB_OFFLINE = '1'
foreach ($category in 'metal_nut','screw') {
    $folder = "artifacts/phase11a-retrieved/$category/full"
    $meta = Get-Content "$folder/metadata.json" -Raw | ConvertFrom-Json
    .\.venv\Scripts\python.exe -m scripts.evaluate "$folder/model.pt" --category $category --model-sha256 $meta.model_sha256 --experiment-id $meta.experiment_id --output "artifacts/evaluation/$($meta.experiment_id)"
    .\.venv\Scripts\python.exe -m scripts.benchmark_inference "$folder/model.pt" --category $category --model-sha256 $meta.model_sha256 --experiment-id $meta.experiment_id --output "artifacts/evaluation/$($meta.experiment_id)-latency"
}
```

The reusable comparison reads verified saved outputs without inference. Use a fresh output directory on repeats.

```powershell
.\.venv\Scripts\python.exe -m scripts.compare_categories --bottle-model artifacts/phase7h-retrieved/full/model.pt --bottle-eval artifacts/evaluation/BTL-PC-BASE-001 --bottle-latency artifacts/evaluation/BTL-PC-BASE-001-latency-repeat/latency.json --metal_nut-model artifacts/phase11a-retrieved/metal_nut/full/model.pt --metal_nut-eval artifacts/evaluation/MNT-PC-BASE-001 --metal_nut-latency artifacts/evaluation/MNT-PC-BASE-001-latency/latency.json --screw-model artifacts/phase11a-retrieved/screw/full/model.pt --screw-eval artifacts/evaluation/SCR-PC-BASE-001 --screw-latency artifacts/evaluation/SCR-PC-BASE-001-latency/latency.json --output artifacts/evaluation/patchcore-category-comparison
```

| Validation | Bottle | Metal Nut | Screw |
|---|---:|---:|---:|
| Image AUROC | 1.0000 | 0.9722 | 0.9767 |
| Pixel AUROC | 0.9839 | 0.9874 | 0.9887 |
| Pixel AP | 0.6672 | 0.8960 | 0.2960 |
| Pixel F1 | 0.6779 | 0.8399 | 0.3522 |

Screw has much smaller defects after resize and lower pixel AP/F1 even with high pixel AUROC. This is a validation observation; defect size, class balance and category properties differ. See the full comparison in artifacts/evaluation/patchcore-category-comparison/.

## PaDiM comparison

PaDiM uses the same manifest and input preprocessing as PatchCore with ResNet-18, layers 1–3, 100 selected channels and position-specific Gaussian statistics. The verified ImageNet weight source is timm/resnet18.a1_in1k, with revision, digest and size pinned in configs/padim.json. The local eight-image diagnostic passed with a finite Gaussian fit, strict reload and five validation predictions.

With the verified weight cache and a fresh output directory, run the eight-image local diagnostic. The recorded default artifact already exists; for a repeat use a fresh --output path and adjust prediction accordingly.

```powershell
$env:HF_HUB_OFFLINE = '1'
.\.venv\Scripts\python.exe -m scripts.train --algorithm padim --smoke
.\.venv\Scripts\python.exe -m scripts.predict --algorithm padim artifacts/padim/bottle/smoke/model.pt --validation --plot
```

The full PaDiM artifact from PBS job 1201170 is at artifacts/phase10b-retrieved/full/model.pt. GPU fitting took 15.751 s on V100. Use the verified model digest below and fresh output directories on repeats. Smoke artifacts are rejected by full validation. PaDiM's raw image score is the maximum of its smoothed Mahalanobis map.

```powershell
$env:HF_HUB_OFFLINE = '1'
$pd = 'artifacts/phase10b-retrieved/full/model.pt'
$digest = '0b71c589f852018a993cf6177a3892aaed3dbf20820cd33e2adab66c4cd3808f'
.\.venv\Scripts\python.exe -m scripts.evaluate $pd --algorithm padim --model-sha256 $digest --experiment-id BTL-PD-BASE-001 --output artifacts/evaluation/BTL-PD-BASE-001
.\.venv\Scripts\python.exe -m scripts.benchmark_inference $pd --algorithm padim --model-sha256 $digest --experiment-id BTL-PD-BASE-001 --output artifacts/evaluation/BTL-PD-BASE-001-latency
```

Compare the two verified runs without performing inference.

```powershell
.\.venv\Scripts\python.exe -m scripts.compare_bottle --patchcore-model artifacts/phase7h-retrieved/full/model.pt --patchcore-eval artifacts/evaluation/BTL-PC-BASE-001 --patchcore-latency artifacts/evaluation/BTL-PC-BASE-001-latency-repeat/latency.json --padim-model artifacts/phase10b-retrieved/full/model.pt --padim-eval artifacts/evaluation/BTL-PD-BASE-001 --padim-latency artifacts/evaluation/BTL-PD-BASE-001-latency/latency.json --output artifacts/evaluation/bottle-comparison
```

The comparison verifies fingerprints, validation IDs, truth masks and saved calibration decisions. PatchCore has higher validation pixel AP and F1; PaDiM has higher pixel recall and lower mean CPU forward latency (58.94 ms versus 346.53 ms). The full configurations differ in backbone and feature grid, so these results compare complete detectors. See artifacts/evaluation/bottle-comparison/ for tables and matching qualitative plots.

## Validation evaluation

Run the synthetic checks without fitting or loading any weights from the repository root.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_evaluation.py -v
```

The following command reproduces validation for the verified full Bottle run, PBS job 1200061. Set $model to the trusted model.pt path with metadata.json alongside it and $digest to the lowercase model SHA-256 recorded at the source. Verify PADUM transfer and CPU portability first. Use a new output directory on repeat runs. The retrieved artifact is at artifacts/phase7h-retrieved/full/model.pt with digest 63fe2ece4f482973f99f48fe1caf274d02ec48b645f2f78fc2531191652e8371.

```powershell
$env:HF_HUB_OFFLINE = '1'
$model = 'artifacts/phase7h-retrieved/full/model.pt'
$digest = '63fe2ece4f482973f99f48fe1caf274d02ec48b645f2f78fc2531191652e8371'
.\.venv\Scripts\python.exe -m scripts.evaluate $model --model-sha256 $digest --experiment-id BTL-PC-BASE-001 --split validation --output artifacts/evaluation/BTL-PC-BASE-001
```

The evaluator rejects smoke metadata, incompatible fingerprints, incomplete fitting coverage and test requests. Bottle validation requires all 21 frozen rows. raw.npz contains ordered sample_ids, scores, labels, maps and masks. metrics.json includes threshold selection diagnostics. decisions.npz contains the image decisions and pixel masks reproduced from the reloaded calibration. curves.png, images.png and examples.png show ranking curves, threshold sweeps, scores, confusion, heatmaps, overlays and localization. Heatmap colors are scaled for display only.

Image and pooled-pixel AUROC and average precision use raw values. Pixel metrics pool every 224 × 224 mask, including normal backgrounds. Each independent validation cutoff maximizes F1 using score >= cutoff and the smallest cutoff on ties. Missing classes make ranking metrics undefined by protocol and prevent threshold selection. Undefined ratios serialize as null. The [calibration contract](configs/calibration.schema.json) records thresholds, validation metrics and provenance. Use Calibration.load with independently computed model_sha256 and manifest_sha256, then apply(scores, maps) without refitting.

For repeated batch-1 CPU latency on the verified full artifact, use the same model digest and a fresh output directory.

```powershell
.\.venv\Scripts\python.exe -m scripts.benchmark_inference $model --model-sha256 $digest --experiment-id BTL-PC-BASE-001 --output artifacts/evaluation/BTL-PC-BASE-001-latency
```

The latency benchmark uses five warmup passes and two passes over the 21 validation images with four CPU threads. It records preprocessing, synchronized forward and end-to-end timings, including mean, median, population standard deviation and P95.

The recorded run used all 209 normal fitting images with batch 8 and the verified v100env runtime. Full fitting took 38.971 s and the PBS job took 162 s. The calibration candidate uses image threshold 43.88007736206055 and pixel threshold 36.457489013671875, yielding validation image F1 1.0000 and pixel F1 0.6779. These thresholds are derived from validation; final selection awaits the planned comparisons. Use a separate output directory for any future experiment.

## Reproduce the PatchCore smoke run

Complete the environment, dataset and weight-cache steps below first. Run these commands from the repository root. Training refuses to overwrite a model. On repeat runs choose a fresh directory with `--output` and adjust the artifact path.

```powershell
$env:HF_HUB_OFFLINE = '1'
$python = '.\.venv\Scripts\python.exe'
& $python -m scripts.train --smoke
$model = 'artifacts/patchcore/bottle/smoke/model.pt'
& $python -m scripts.predict $model --validation --plot
& $python -m scripts.predict $model --image data/mvtec_ad/bottle/test/good/000.png
& $python -m unittest discover -s tests -v
```

The example path belongs to **validation** in the frozen manifest. The original directory name is retained. Prediction accepts a validation file or an external image. Use only trusted checkpoints and keep the corresponding metadata.json. The validation and single subdirectories contain predictions.json and raw float32 .npy maps. The optional overview.png scales colors separately for each image. Raw scores are uncalibrated. No threshold or pass/fail decision has been selected.

[Configuration](configs/patchcore.json) separates the CPU smoke overrides from the full CUDA baseline. Without --smoke, training selects every normal fitting row and requires CUDA. Reserve that mode for verified PADUM resources. Use --config, --category, --root, --manifests, --device and --output as needed. Paths resolve from the working directory. The reload test uses the default smoke directory and skips if its artifact is absent.

## Windows CPU setup

Use Python 3.11.9 and select .venv in VS Code. From PowerShell at the repository root, run the following commands for a fresh checkout.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -r requirements-windows-cpu.lock
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe scripts/verify_environment.py
```

The lock records the local resolution. Anomalib's startup imports require TensorBoard, python-dotenv and OpenCLIP even for the selected models. A timm import deprecation warning is expected. Create a separate Linux GPU environment after verifying PADUM drivers and modules.

## Reproduce the partitions and EDA

After dataset verification, run from the repository root.

```powershell
.\.venv\Scripts\python.exe -m scripts.splits
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m scripts.eda
Get-FileHash manifests/SHA256SUMS
```

Each category CSV in manifests/ uses paths relative to data/mvtec_ad/. Labels are 0 for good and 1 for defective. An empty mask_path means generate an all-zero mask. Only train/good enters fit. Each category starts a Python 3.11 RNG at seed 42. In sorted test type order, shuffle sorted paths within each type including good. Allocate the nearest quarter to validation (ties up, at least one per side for groups of two or more, singleton to test). The rest form the held-out test.

Generation rejects changed files and cross-partition SHA-256 duplicates. Investigate differences before any replacement. See [counts](manifests/summary.csv) and [fingerprints](manifests/SHA256SUMS). The local artifacts/eda/ directory contains summary.json, composition.png and examples.png. Area statistics use defective validation images only. Held-out scores will cover a subset of the official benchmark.

## Reproduce the CPU feature diagnostic

After setup and data verification, cache the [timm ImageNet weights](https://huggingface.co/timm/wide_resnet50_2.racm_in1k) once (276 MB). Use a fresh PowerShell session in the repository root.

```powershell
.\.venv\Scripts\python.exe -c "from huggingface_hub import hf_hub_download; hf_hub_download('timm/wide_resnet50_2.racm_in1k','model.safetensors',token=False)"
$env:HF_HUB_OFFLINE = '1'
.\.venv\Scripts\python.exe -m scripts.features
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The offline flag enables the cached feature test. Check the weight revision against the Phase 4 log if reproducing later. The diagnostic reads two normal Bottle fitting images one at a time. See artifacts/features/diagnostic.json and activations.png. Each channel is independently scaled. Bright regions indicate stronger intermediate CNN responses and carry no defect classification.

Use src.dataset.preprocess for both dataset and future single-image inputs. Keep Anomalib pre_processor=False for these normalized tensors. ManifestDataset accepts category, split and optional dataset root and manifests directory. Test access is disabled by default.

## Local data

Download bottle.tar.xz, metal_nut.tar.xz and screw.tar.xz from [MVTec's official downloads](https://www.mvtec.com/research-teaching/datasets/mvtec-ad/downloads) into data/raw/. After environment setup, run `.venv\Scripts\python.exe scripts/verify_dataset.py` from the project root. It checks XZ integrity, prints local SHA-256 fingerprints, extracts missing categories under data/mvtec_ad/ and audits counts, PNG decoding, sizes and mask pairing. Existing category directories are checked in place. Keep data/ out of Git.

[MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) uses [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Credit Bergmann et al., MVTec AD, CVPR 2019. Commercial use is excluded. Retain attribution, link the license, identify changes and share adaptations under the same terms when distributing them.

## PADUM preparation

These are preparation steps. See PROJECT_LOG.md for what has actually run. Use a clean source commit and the verified Phase 4 cache. On Windows, run the following from the repository root.

```powershell
.\.venv\Scripts\python.exe -m hpc.verify_inputs
.\.venv\Scripts\python.exe -m hpc.stage
```

The printed artifacts/transfer directory contains bottle.tar and SHA256SUMS. After staging authorization, copy just those files with scp to a fresh private scratch directory. In that directory on Linux run the following.

```bash
sha256sum -c SHA256SUMS && tar -xf bottle.tar
export HF_HOME="$PWD/hf" HF_HUB_OFFLINE=1
sha256sum data/raw/bottle.tar.xz manifests/bottle.csv
```

Use a shared, self-contained Python runtime. The original login-node venv pointed to a system interpreter that was unavailable by name in PBS. Create the runtime in the staged directory using cached conda-forge packages where available.

```bash
conda create --offline --override-channels -c conda-forge -y -p "$PWD/runtime311" python=3.11.18 pip
py="$PWD/runtime311/bin/python"
"$py" -V
```

For the probed A100 driver, use [official CUDA 11.8 wheels](https://pytorch.org/get-started/previous-versions/) for torch 2.6.0 and torchvision 0.21.0, with Linux CPython 3.11 dependencies. Keep the same Anomalib 2.1.0 and timm 1.0.32 pins as the local runtime. Never install the Windows CPU lock on PADUM. For an offline installation verify transfer hashes, then point pip at the Linux wheelhouse. When reusing locally installed matching NVIDIA distributions, `"$py" -I hpc/copy_cuda.py "$SOURCE_SITE_PACKAGES"` verifies version pins and RECORD hashes and copies into runtime311 only. Supply NCCL 2.21.5 and Triton 3.2.0 separately in the wheelhouse.

```bash
"$py" -m pip install --no-index --find-links "$WHEELHOUSE" -r requirements-linux-cu118.lock
"$py" -m pip check
"$py" -m hpc.verify_inputs
"$py" -m pip freeze > linux.lock
```

For V100 nodes with glibc 2.17, use the separate Python 3.11 environment `v100env` and `requirements-linux-v100.lock`. Select manylinux2014 or older compatible wheels for native dependencies. Keep the original runtime available because the staged V100 environment links its NVIDIA packages. Check dependencies with `v100env/bin/python -m pip check`. For an authorized verification job use `-v STAGE=verify,DV_RUNTIME=v100env` in the template below. Omitting DV_RUNTIME selects runtime311.

Verification needs no extracted images. For fitting and portability checks extract only train/good and the fixed validation input bottle/test/broken_large/004.png under data/mvtec_ad/.

Load the PBS environment with source /etc/profile. Use qstat -Q and qstat -Qf to confirm the approved queue. Supply project, queue, node constraints and walltime privately. Submit each authorized stage separately from the project directory. The following template requires site-approved values and an explicit stage.

```bash
qsub -P "$PROJECT" -q "$QUEUE" -l "select=$CHUNK" -l "walltime=$WALLTIME" -l software=PYTHON -v "STAGE=$STAGE" -j oe hpc/job.sh
qstat -f "$JOB_ID"
qstat -xf "$JOB_ID"
```

Use probe for driver discovery and verify for package and CUDA execution checks. Both exit before fitting. Use smoke only after approval and environment setup. Require a successful smoke job and separate approval before baseline. Check Exit_status, timestamps and resources_used. Preserve the PBS output log alongside artifacts/<job-id>/bottle/<mode> and hash it before retrieval. Transfer the run directory and logs with scp. Check SHA256SUMS and log hashes locally before loading the trusted artifact.

For the portability check run scripts.predict with the retrieved model.pt, --image data/mvtec_ad/bottle/test/broken_large/004.png and --output pointing to a new CPU result directory. Run python -m hpc.compare with the GPU and CPU result directories in that order. Compare the same artifact only. The check uses an absolute tolerance of 0.001 near zero plus a relative allowance of 0.0001 for float32 backend variation. Investigate failures before changing tolerances.

## Bottle coreset ablation

Phase 12 completed three additional ratios. Report and metrics/latency/memory/examples plots in artifacts/evaluation/bottle-coreset-comparison/.

Validation recommendation: review 1% as the Bottle efficiency candidate. All ratios have image AUROC/AP/F1 1.0. Pixel F1 differs by less than .0045 between 1% and 10%, while 1% uses ~10x less bank storage and 2.46x faster measured CPU forward. 5% provides a middle point. 20% marginally increases AP but does not consistently improve F1 versus 10%, with substantially greater latency/storage. Single seeded fits and 21 validation images limit conclusions. Final selection and final protocol remain open.

Reproduce report with python -m scripts.compare_coresets --output followed by a fresh output folder. Fit uses --experiment-id BTL-PC-ABL-001, BTL-PC-ABL-005 or BTL-PC-ABL-020; evaluation and benchmarks require matching IDs and verified model SHA. GPU submissions require authorization.
