# Experiment registry

Local CPU diagnostics completed. No full baseline or held-out evaluation.

## BTL-PC-CPU-FEAS-001 · 2026-12-21 · Completed

Computational diagnostic only. Anomalib 2.1.0 PatchCore on nested normal Bottle samples, same frozen manifest as BTL-PC-SMOKE-001, seed 42. Pretrained WideResNet-50-2 layer2/3, 224 square, float32, ratio 0.10, nine support neighbours. Windows 11, i5-1135G7, four threads, batch 1, Python 3.11.9 and torch 2.6.0+cpu.

| Images | Fit seconds | Peak worker MiB | Bank bytes |
|---:|---:|---:|---:|
|16|8.368|1026.44|7704576|
|32|24.796|1025.15|15409152|
|64|89.076|1093.78|30824448|

Corrected measurements in artifacts/benchmark_fit/worker/. Discard initial launcher memory readings. See Phase 7E log for both passes. No thresholds, evaluation, saved model or full run. Projected full runtime is an estimate only.

## BTL-PC-GPU-SMOKE-001 · 2026-12-21 · Pending

Reproduce BTL-PC-SMOKE-001 on one allocated GPU with the same eight normal IDs, seed 42, batch 1 and Bottle manifest. Require CUDA execution, finite 627 × 1536 bank, raw validation prediction and clean PBS exit. Job ID, GPU, software, timing, memory and artifacts pending. No threshold selection.

## BTL-PC-SMOKE-001 · 2026-12-21 · Passed

- Diagnostic only. Bottle PatchCore, pretrained wide_resnet50_2, layer2/3, 224 square, seed 42, batch 1, ratio 0.10, nine support neighbours. Frozen Bottle CSV SHA-256 0deb0fdd2c889701f70b9be12c8dcdf8914c6fdab8dc81869eec2143af538deb.
- Windows 11, i5-1135G7, four torch threads. Python 3.11.9, torch 2.6.0+cpu, torchvision 0.21.0+cpu, Anomalib 2.1.0, timm 1.0.32.
- Eight normal images produced 6,272 patches and a finite 627 × 1,536 bank. Fit including setup 3.789 s. CPU reload reproduced the checked score and map exactly. Five validation forwards took 119.99–143.59 ms each. Details in PROJECT_LOG.md.
- No threshold, normalization of scores, performance metrics or model selection. Small subset and unverified GPU portability limit interpretation.
- Local outputs under artifacts/patchcore/bottle/smoke/ include model.pt, metadata.json, validation/ and single/.

## BTL-PC-BASE-001 (formerly reserved as BTL-PC-001, December 21, 2026)

- Status and execution date — Pending
- Algorithm and category — Anomalib PatchCore on Bottle
- Proposed configuration — frozen ImageNet WideResNet-50-2, layer2/3, 224 × 224, batch 8, 9 neighbours, coreset 0.10
- Seed — 42
- Split — frozen Bottle manifest 0deb0fdd2c889701f70b9be12c8dcdf8914c6fdab8dc81869eec2143af538deb. All 209 train/good samples planned. Software environment, hardware, PBS resources and job ID pending.
- Thresholds — separate validation precision-recall analysis planned, selection rule pending
- Detection, localization and computational metrics — Not measured
- Artifacts — None
- Limitations — PADUM runtime unverified. Held-out subset will differ from official benchmark.
