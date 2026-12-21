# DefectVision

Industrial visual anomaly detection and defect localization with normal-only model fitting. The first planned baseline is PatchCore on MVTec AD Bottle, followed by PaDiM.

**Status** — Local data verified for Bottle, Metal Nut and Screw. No experimental splits, fitted models or results yet.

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

## Local data

Download bottle.tar.xz, metal_nut.tar.xz and screw.tar.xz from [MVTec's official downloads](https://www.mvtec.com/research-teaching/datasets/mvtec-ad/downloads) into data/raw/. After environment setup, run `.venv\Scripts\python.exe scripts/verify_dataset.py` from the project root. It checks XZ integrity, prints local SHA-256 fingerprints, extracts missing categories under data/mvtec_ad/ and audits counts, PNG decoding, sizes and mask pairing. Existing category directories are checked in place. Keep data/ out of Git.

[MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) uses [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Credit Bergmann et al., MVTec AD, CVPR 2019. Commercial use is excluded. Retain attribution, link the license, identify changes and share adaptations under the same terms when distributing them.
