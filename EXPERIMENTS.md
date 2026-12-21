# Experiment registry

One local diagnostic completed. No full baseline or held-out evaluation.

## BTL-PC-SMOKE-001 · 2026-12-21 · Passed

- Diagnostic only. Bottle PatchCore, pretrained wide_resnet50_2, layer2/3, 224 square, seed 42, batch 1, ratio 0.10, nine support neighbours. Frozen Bottle CSV SHA-256 0deb0fdd2c889701f70b9be12c8dcdf8914c6fdab8dc81869eec2143af538deb.
- Windows 11, i5-1135G7, four torch threads. Python 3.11.9, torch 2.6.0+cpu, torchvision 0.21.0+cpu, Anomalib 2.1.0, timm 1.0.32.
- Eight normal images produced 6,272 patches and a finite 627 × 1,536 bank. Fit including setup 3.789 s. CPU reload reproduced the checked score and map exactly. Five validation forwards took 119.99–143.59 ms each. Details in PROJECT_LOG.md.
- No threshold, normalization of scores, performance metrics or model selection. Small subset and unverified GPU portability limit interpretation.
- Local outputs under artifacts/patchcore/bottle/smoke/ include model.pt, metadata.json, validation/ and single/.

## BTL-PC-001 (reserved December 21, 2026)

- Status and execution date — Pending
- Algorithm and category — Anomalib PatchCore on Bottle
- Proposed configuration — frozen ImageNet WideResNet-50-2, layer2/3, 224 × 224, batch 8, 9 neighbours, coreset 0.10
- Seed — 42
- Split ID, software environment and hardware — Pending
- Thresholds — separate validation precision-recall analysis planned, selection rule pending
- Detection, localization and computational metrics — Not measured
- Artifacts — None
- Limitations — PADUM runtime unverified. Held-out subset will differ from official benchmark.
