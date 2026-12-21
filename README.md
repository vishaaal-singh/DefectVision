# DefectVision

Industrial visual anomaly detection and defect localization with normal-only model fitting. The first planned baseline is PatchCore on MVTec AD Bottle, followed by PaDiM.

**Status** — Verified Bottle, Metal Nut and Screw manifests. No fitted models or performance results yet.

See the [handoff](PROJECT_LOG.md) for environment and acquisition details, the [plan](PROJECT_PLAN.md) for evaluation design and the [registry](EXPERIMENTS.md) for runs.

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

## Local data

Download bottle.tar.xz, metal_nut.tar.xz and screw.tar.xz from [MVTec's official downloads](https://www.mvtec.com/research-teaching/datasets/mvtec-ad/downloads) into data/raw/. After environment setup, run `.venv\Scripts\python.exe scripts/verify_dataset.py` from the project root. It checks XZ integrity, prints local SHA-256 fingerprints, extracts missing categories under data/mvtec_ad/ and audits counts, PNG decoding, sizes and mask pairing. Existing category directories are checked in place. Keep data/ out of Git.

[MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) uses [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Credit Bergmann et al., MVTec AD, CVPR 2019. Commercial use is excluded. Retain attribution, link the license, identify changes and share adaptations under the same terms when distributing them.
