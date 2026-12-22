# DefectVision

Industrial visual anomaly detection and defect localization using normal-only fitting on MVTec AD Bottle, Metal Nut and Screw.

## Architecture

RGB conversion (including grayscale replication), resize to 224 square and one ImageNet normalization feed a frozen pretrained CNN. PatchCore uses WideResNet-50-2 layer2/3 embeddings, greedy coreset sampling and nearest-neighbour anomaly scoring. PaDiM uses ResNet-18 layers 1?3, 100 seeded feature channels and regularized position-specific Gaussian statistics. Anomalib 2.1.0 implements both detectors. Raw maps yield separate image and pixel thresholds selected on validation by maximum F1, equality positive and lowest threshold on ties.

## Frozen selection

Validation-only selection was committed in 4bebc6e before held-out inference. Bottle uses 1% PatchCore as an efficiency trade-off (140.7 ms CPU mean forward, 9.6 MiB bank; validation pixel F1 0.6735 versus 0.6779 at 10%). Metal Nut and Screw use 10% PatchCore for higher validation localization AP/F1 than PaDiM. Exact model/configuration/manifest/calibration fingerprints, thresholds and rationale are in [frozen_selection.json](summaries/frozen_selection.json).

## Final held-out results

| Model | Test n | Image AUROC | Image AP | Image F1 | Pixel AUROC | Pixel AP | Pixel F1 | Pixel IoU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BTL-PC-BASE-001 | 62 | 1.0000 | 1.0000 | 0.9556 | 0.9838 | 0.7686 | 0.7194 | 0.5618 |
| BTL-PD-BASE-001 | 62 | 1.0000 | 1.0000 | 0.9783 | 0.9782 | 0.6656 | 0.6807 | 0.5160 |
| MNT-PC-BASE-001 | 85 | 0.9991 | 0.9998 | 0.9778 | 0.9867 | 0.8779 | 0.8272 | 0.7054 |
| SCR-PC-BASE-001 | 120 | 0.9616 | 0.9832 | 0.9545 | 0.9860 | 0.2595 | 0.2958 | 0.1736 |
| MNT-PD-BASE-001 | 85 | 0.9547 | 0.9897 | 0.9371 | 0.9503 | 0.5999 | 0.6776 | 0.5124 |
| SCR-PD-BASE-001 | 120 | 0.8177 | 0.9305 | 0.8744 | 0.9756 | 0.1183 | 0.2111 | 0.1180 |
| BTL-PC-ABL-001 | 62 | 1.0000 | 1.0000 | 0.9670 | 0.9835 | 0.7628 | 0.7165 | 0.5582 |

These are frozen held-out subsets (62 Bottle, 85 Metal Nut, 120 Screw), not the official complete MVTec test benchmark. Six baselines plus the selected Bottle candidate were evaluated on CPU with fixed validation thresholds. See [complete metrics](summaries/final_metrics.json) for confusion counts, FPR/FNR and thresholds.

## Setup

Windows reference environment uses Python 3.11.9, PyTorch 2.6.0+cpu, torchvision 0.21.0+cpu and Anomalib 2.1.0. Linux GPU fitting used Python 3.11.18, torch 2.6.0+cu118 and a V100 32 GB. Dependency locks are included.

    py -3.11 -m venv .venv
    .venv/Scripts/python.exe -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
    .venv/Scripts/python.exe -m pip install -r requirements.txt -r requirements-windows-cpu.lock

Obtain the official MVTec AD archives subject to their research/non-commercial licensing terms, store them in data/raw and extract to data/mvtec_ad. Follow the dataset license before redistribution. Data, fitted models and pretrained weights are excluded. Frozen manifests and their fingerprints are included. Cache the exact pretrained revisions recorded in the frozen selection; PaDiM's ResNet-18 fingerprint is in configs/padim.json, and PatchCore's WideResNet-50-2 identity is in hpc/verify_inputs.py.

## Reproduction

Run from the repository root with the verified offline weight cache and trusted fitted artifacts available locally. Choose fresh output directories for repeated runs.

    $env:HF_HUB_OFFLINE = '1'
    .venv/Scripts/python.exe -m unittest discover -s tests
    .venv/Scripts/python.exe -m pip check
    .venv/Scripts/python.exe -m scripts.train --smoke
    .venv/Scripts/python.exe -m scripts.train --algorithm padim --smoke
    .venv/Scripts/python.exe -m scripts.final_evaluate

The final evaluator requires the committed freeze, verifies all model and calibration hashes, and uses the saved thresholds. The seven expected local artifact paths are defined in scripts/final_evaluate.py. It retains raw predictions, masks, metrics and examples in artifacts/final-test. Existing completed outputs are reused only when the freeze hash matches. Creating a new selection with --freeze requires a new destination; the committed final selection is immutable for this evaluation.

For a fresh, approved GPU fit, scripts.train supports explicit --category, --algorithm and --output. Bottle coreset experiments use --experiment-id BTL-PC-ABL-001, BTL-PC-ABL-005 or BTL-PC-ABL-020. The shared PBS launcher takes resource and project settings externally. Local evaluation and latency commands are available via scripts.evaluate --help and scripts.benchmark_inference --help.

## Findings and limitations

PatchCore achieved stronger held-out localization AP/F1 than PaDiM across these configurations. The selected Bottle 1% candidate retains similar localization with substantially smaller storage and faster CPU inference than the 10% reference. Screw small-defect localization is weak despite high pixel AUROC; pixel AP and recall expose missed regions. Category properties, backbone and feature grids differ, and small validation sets limit threshold robustness.

Full raw arrays, checkpoints and diagnostic plots remain local. Representative held-out examples are saved per model under artifacts/final-test. Lightweight metrics, frozen identities, code, configs, manifests and tests are publishable repository contents. Gradio and the formal report are deferred.
