# DefectVision

Industrial visual anomaly detection and defect localization with normal-only model fitting. The first planned baseline is PatchCore on MVTec AD Bottle, followed by PaDiM.

**Status** — An eight-image Bottle PatchCore CPU smoke run passed. Full fitting, calibration and held-out evaluation are pending.

See the [handoff](PROJECT_LOG.md) for environment and acquisition details, the [plan](PROJECT_PLAN.md) for evaluation design and the [registry](EXPERIMENTS.md) for runs.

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
