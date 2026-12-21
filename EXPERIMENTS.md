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

## BTL-PC-GPU-SMOKE-001 · 2026-12-22 · Passed

Reproduced BTL-PC-SMOKE-001 with the same eight normal IDs (163, 028, 006, 189, 070, 062, 057, 035), seed 42, float32, batch 1 and the frozen Bottle manifest. PBS job 1200048 started immediately at 00:32:35 IST on V100 32 GB, driver 550.90.07, glibc 2.17, Python 3.11.18, torch 2.6.0+cu118, torchvision 0.21.0+cu118, CUDA 11.8, Anomalib 2.1.0 and timm 1.0.32, using v100env and source b6841ced433349d800f25e7e98de68059df106a6. Requested one GPU, two CPUs, 8 GB RAM and 15 minutes in debug. Actual walltime 92 s, exit 0.

Feature shapes [1,512,28,28] and [1,1024,14,14], embedding [6272,1536], projection [6272,215], finite CUDA bank [627,1536] (3,852,288 bytes). Setup 4.809 s, collection 15.608 s, projection 0.316 s, selection 1.042 s, total fit 21.775 s. Peak fitting CUDA allocated 171,344,896 bytes and reserved 205,520,896 bytes. PBS host memory 1,596,648 KB. Artifact 103,554,266 bytes.

Strict GPU reload had zero score and map differences. For validation image bottle/test/broken_large/004, GPU score 71.70474243164062 (8.560 ms forward), CPU score 71.70475769042969 (180.876 ms forward). Same GPU-fitted artifact passed SHA-256 and CPU strict reload. Absolute score delta 0.0000152587890625, maximum map delta 0.0002689361572265625, mean map delta 0.000034717533708317205. Both score and map pass atol 0.001, rtol 0.0001. Diagnostic only. No thresholds or held-out metrics. Outputs under artifacts/phase7g-retrieved/.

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
- Split — frozen Bottle manifest 0deb0fdd2c889701f70b9be12c8dcdf8914c6fdab8dc81869eec2143af538deb. All 209 train/good samples planned. Proposed verified V100 runtime, one V100 32 GB, two CPUs, 12 GB host RAM and 30 minutes in debug. Authorization and actual job ID pending.
- Thresholds — separate image and pixel maximum validation F1 across unique raw scores, including equality and choosing the lowest tied threshold.
- Detection, localization and computational metrics — Not measured
- Artifacts — None
- Limitations — V100 runtime verified by PBS job 1200035 (CUDA matrix product and imports). Full model fitting remains pending. Held-out subset will differ from official benchmark.
