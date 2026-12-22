# Experiment registry

All six full Bottle, Metal Nut and Screw PatchCore/PaDiM fits, portability, validation and CPU benchmarks completed. Held-out evaluation pending.

## BTL-PD-SMOKE-001 · 2026-12-22 · Passed

PaDiM direct Anomalib 2.1.0 implementation using ResNet-18, ImageNet timm/resnet18.a1_in1k revision 491b427b45c94c7fb0e78b5474cc919aff584bbf, SHA-256 80c49dee3da4822c009c5a7fe591e9223c5a2cfcf95a4067ca4dfb5a7b89c612 (46,807,446 bytes). Layers 1–3, 224 square, 100 deterministic channels, seed 42, batch 1, four CPU threads. Exact eight fitting IDs match PatchCore smoke (163, 028, 006, 189, 070, 062, 057, 035). Actual feature shapes [1,64,56,56], [1,128,28,28], [1,256,14,14], embedding [8,100,56,56], mean [100,3136], covariance and inverse [3136,100,100], finite float32. Covariance regularization 0.01 plus 0.00001 diagonal. Selected indices in metadata.json.

Setup 0.294 s, embedding collection 0.371 s, Gaussian fit 0.930 s, total 1.595 s. Peak process working set including reload 1145.05 MiB. Windows Python 3.11.9, torch 2.6.0+cpu, torchvision 0.21.0+cpu, timm 1.0.32, Anomalib 2.1.0, NumPy 2.4.6, Pillow 13.0.0. Artifact 137,880,568 bytes, SHA-256 ceeb218ec381b649c360c2216011da90c74e5c56087ea986dec1c9ba7197c385.

Strict reload verified every state tensor exactly. Five matching validation raw maps and scores reproduced within atol 1e-5 and rtol 1e-6 (largest score delta 0.000015259, largest map delta 0.000030518). Raw scores for broken_large/004, broken_small/003, contamination/002, good/000 and good/001 were 240.092331, 197.577194, 163.180511, 80.896584, 82.232628 respectively. Maps and visualizations under artifacts/padim/bottle/smoke/validation/. Computational diagnostic only; no performance metrics or calibration. All 23 offline regression tests passed.

## BTL-PD-GPU-SMOKE-001 · 2026-12-22 · Passed

PBS job 1201146, V100 32 GB, driver 550.90.07, v100env (Python 3.11.18, torch 2.6.0+cu118, Anomalib 2.1.0, timm 1.0.32), source 8bf8afce227241684b98cdf51b3e5eaae56348ee. One GPU, two CPUs, 8 GB host RAM, 15-minute walltime. Queue wait 1 s, walltime 100 s, exit 0. Exact eight normal IDs and selected indices matched CPU smoke. Finite [8,100,56,56] embedding, mean [100,3136], inverse covariance [3136,100,100]. Setup 4.099 s, collection 15.486 s, Gaussian fit 4.388 s, total 23.973 s. Peak allocated CUDA 666,669,056 bytes and reserved 681,574,400 bytes; PBS host RAM 1,061,300 KB. Artifact 137,881,912 bytes, SHA-256 5d79283cdcf3f7f0d88e9f0e3262626b146717f04a297be2d64d54d7d57264b0.

Strict GPU reload passed. CPU comparison of the same hash-verified GPU artifact on frozen broken_large/004: GPU score 240.0922088623047, CPU 240.0921630859375, absolute delta 0.0000457764; max map delta 0.0001678467, mean 0.0000276903. Existing atol 0.001, rtol 0.0001 passed. Diagnostic only. Artifacts under artifacts/phase10b-retrieved/.

## BTL-PD-BASE-001 · 2026-12-22 · Passed

PaDiM on all 209 normal Bottle fitting images in frozen manifest order, identical preprocessing, ResNet-18 layers 1–3, 100 channels, seed 42, float32, batch 8, workers 0, two threads, CUDA with v100env. PBS job 1201170 requested one V100 32 GB, two CPUs, 12 GB host memory, 30-minute debug walltime. Queue wait 0 s, actual walltime 76 s, exit 0. Actual V100-PCIE-32GB, driver 550.90.07, glibc 2.17, Python 3.11.18, torch 2.6.0+cu118, torchvision 0.21.0+cu118, Anomalib 2.1.0, timm 1.0.32, CUDA 11.8. Source 8bf8afce227241684b98cdf51b3e5eaae56348ee, config SHA-256 5ac6450a5b1a0a3807f06a6c534339f45ee898b7193301c36fbec670cb082b82.

Actual embedding [209,100,56,56], mean [100,3136], inverse covariance [3136,100,100], finite float32 and exact local smoke selected indices. Setup 0.721 s, collection 14.333 s, Gaussian fit 0.697 s, total 15.751 s. Peak allocated CUDA 919,881,728 bytes (877.268 MiB), reserved 1,096,810,496 bytes (1046 MiB); PBS host memory 1,044,264 KB. Artifact 137,881,912 bytes, SHA-256 0b71c589f852018a993cf6177a3892aaed3dbf20820cd33e2adab66c4cd3808f. Strict reload passed; CPU portability on fixed broken_large/004 passed unchanged atol 0.001, rtol 0.0001, score delta 0.000015259, map max delta 0.000120878, mean 0.000013225.

Validation (5 normal, 5 broken_large, 6 broken_small, 5 contamination; 1,053,696 pixels, 47,574 positive). Separate maximum-F1 thresholds with equality positive and lowest tied cutoff, image 42.55886459350586 and pixel 29.431642532348633. Calibration candidate reload reproduced all decisions and masks.

| Validation metric | Image | Pixel |
|---|---:|---:|
| AUROC | 1.0000 | 0.980042 |
| AP | 1.0000 | 0.583682 |
| Precision | 1.0000 | 0.503249 |
| Recall | 1.0000 | 0.879199 |
| F1 | 1.0000 | 0.640105 |
| Accuracy | 1.0000 | 0.955363 |
| FPR | 0.0000 | 0.041036 |
| FNR | 0.0000 | 0.120801 |
| IoU | 1.0000 | 0.470701 |
| TP / TN / FP / FN | 16 / 5 / 0 / 0 | 41827 / 964835 / 41287 / 5747 |

Windows CPU, four threads, batch 1, five warmup passes, 42 measured predictions (two validation cycles), no concurrent independent evaluation.

| Latency (ms) | Mean | Median | Population SD | P95 |
|---|---:|---:|---:|---:|
| Preprocess | 22.342 | 22.447 | 1.413 | 24.205 |
| Forward | 58.937 | 60.012 | 5.651 | 65.399 |
| End-to-end | 81.305 | 83.498 | 6.492 | 88.951 |

Full model and logs under artifacts/phase10b-retrieved/full/ and parent. Evaluation outputs under artifacts/evaluation/BTL-PD-BASE-001/ and latency in artifacts/evaluation/BTL-PD-BASE-001-latency/.

## Bottle validation comparison · 2026-12-22

| Measurement | PatchCore | PaDiM |
|---|---:|---:|
| Image AUROC / AP / F1 | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 |
| Pixel AUROC | 0.983893 | 0.980042 |
| Pixel AP | 0.667232 | 0.583682 |
| Pixel F1 | 0.677941 | 0.640105 |
| Pixel recall | 0.822424 | 0.879199 |
| Pixel IoU | 0.512792 | 0.470701 |
| Fitting (s) | 38.971 | 15.751 |
| CPU mean forward (ms) | 346.526 | 58.937 |
| CPU mean end-to-end (ms) | 369.661 | 81.305 |
| Artifact (MiB) | 191.089 | 131.494 |
| Peak GPU allocated (MiB) | 1626.4 | 877.268 |
| Peak GPU reserved (MiB) | 1786 | 1046 |

Complete configurations differ: PatchCore uses WideResNet-50-2 and 28 × 28 grid; PaDiM uses ResNet-18 and 56 × 56 grid. Both used the identical 209/21 fit/validation inventory and independently selected raw validation thresholds. PaDiM had more false-positive pixels (41,287 vs 28,726), fewer missed pixels (5,747 vs 8,448) and lower CPU latency. All five normal masks empty for both. Qualitative examples show PaDiM broader predicted masks and stray region response on contamination, with better coverage of some contamination defects. PatchCore had more precise masks overall. Comparison plots and full metric table under artifacts/evaluation/bottle-comparison/. Validation only; no comparison of absolute raw scores across models, repeated GPU latency, held-out metrics or final selection.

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
- No threshold, normalization of scores, performance metrics or model selection. Small subset limits interpretation; the later GPU smoke artifact passed CPU portability.
- Local outputs under artifacts/patchcore/bottle/smoke/ include model.pt, metadata.json, validation/ and single/.

## BTL-PC-BASE-001 (formerly reserved as BTL-PC-001, December 21, 2026)

- Status and execution date — Fitting, portability and validation passed on Dec 22. First submission 1200056 exited before fitting (Bash empty-array expansion under nounset). Repaired and explicitly authorized replacement 1200061 started on V100 at 00:45:18 IST, completed in 162 s with exit 0.
- Algorithm and category — Anomalib PatchCore on Bottle
- Configuration — frozen ImageNet WideResNet-50-2, layer2/3, 224 × 224, float32, batch 8, 9 neighbours, coreset 0.10, two fitting threads. Model source b6841ced433349d800f25e7e98de68059df106a6 and corrected launcher 88dfaa7.
- Seed — 42
- Split — frozen Bottle manifest 0deb0fdd2c889701f70b9be12c8dcdf8914c6fdab8dc81869eec2143af538deb. All 209 train/good samples matched manifest order. Validation only: 5 good, 5 broken_large, 6 broken_small and 5 contamination.
- Compute — v100env, Tesla V100 32 GB, driver 550.90.07, Python 3.11.18, torch 2.6.0+cu118, torchvision 0.21.0+cu118, CUDA 11.8, Anomalib 2.1.0, timm 1.0.32. Requested one GPU, two CPUs, 12 GB host RAM and 30 minutes in debug. Queue wait 1 s, actual walltime 162 s.
- Fit — [163856,1536] embeddings, [163856,296] projected, finite [16385,1536] CUDA bank (100,669,440 bytes). Setup 2.503 s, collection 14.130 s, projection 0.147 s, selection 22.190 s, total 38.971 s. CUDA peak allocated 1,705,401,856 bytes and reserved 1,872,756,736 bytes; PBS host memory 1,116,932 KB.
- Portability — same full artifact SHA-256 63fe2ece4f482973f99f48fe1caf274d02ec48b645f2f78fc2531191652e8371 (200,371,418 bytes). GPU score 66.50045776367188, CPU 66.5005874633789. Absolute score delta 0.00012969970703125, maximum map delta 0.0012590885162353516, mean 0.00013938658230472356. Both passed atol 0.001 plus rtol 0.0001.
- Validation thresholds — image 43.88007736206055 and pixel 36.457489013671875, maximum validation F1 across unique raw values, equality positive and lowest threshold on ties. Reloaded calibration reproduced every decision and mask.

| Validation metric | Image | Pixel |
|---|---:|---:|
| AUROC | 1.0000 | 0.983893 |
| Average precision | 1.0000 | 0.667232 |
| Precision | 1.0000 | 0.576637 |
| Recall | 1.0000 | 0.822424 |
| F1 | 1.0000 | 0.677941 |
| Accuracy | 1.0000 | 0.964720 |
| FPR | 0.0000 | 0.028551 |
| FNR | 0.0000 | 0.177576 |
| IoU | 1.0000 | 0.512792 |
| TP / TN / FP / FN | 16 / 5 / 0 / 0 | 39126 / 977396 / 28726 / 8448 |

CPU inference (Windows, i5-1135G7, Python 3.11.9, torch 2.6.0+cpu, four threads, batch 1; five warmups, 42 measured passes, two cycles over validation). Second run without concurrent validation checks is the reported benchmark.

| Latency (ms) | Mean | Median | Population SD | P95 |
|---|---:|---:|---:|---:|
| Preprocessing | 23.108 | 22.960 | 2.144 | 27.595 |
| Forward | 346.526 | 345.693 | 20.699 | 375.668 |
| End-to-end | 369.661 | 368.088 | 21.927 | 403.573 |

- Artifacts — artifacts/phase7h-retrieved/full/ (model, metadata, lock, fingerprints and GPU prediction), artifacts/evaluation/BTL-PC-BASE-001/ (raw arrays, decisions, metrics, calibration, plots), and artifacts/evaluation/BTL-PC-BASE-001-latency-repeat/ (latency samples). All ignored by Git.
- Limitations — validation-derived calibration candidate based on only 21 images. Image detection separated the validation classes; pixel masks still show over- and under-localization. Held-out metrics have not been measured. The held-out subset differs from the published full-test benchmark. Repeated GPU latency was not measured. Final model selection awaits planned comparisons.

## MNT-PC-BASE-001 ? 2026-12-22 ? Passed

Metal Nut, all 220 normal images, frozen manifest 396b561585c2645f5880a2491d2835032142c05afb50e410607ccb775ce6e2b6, 30 validation images. WideResNet-50-2 revision 30f73aceaaa1911830a9795b83ab1908dba18719 SHA-256 03b71d65fb2c73bb0de079a1781009f27a782ec481d2f64ab3bde9b1cdec3000, layer2/3, 224 square, ratio 0.10, nine neighbours, seed 42, batch 8, float32, two fitting threads, workers 0. Source 0b1c0ec24f4b55f220e0c1867aa09785a33d2e4c; configuration SHA-256 38b54fb3e7ed0ce617cb6f2d22daf434ccd8b0b9162fafa0635798f613c7aecc.
PBS job 1201783, V100 32 GB driver 550.90.07, glibc 2.17, Python 3.11.18, versions {'torch': '2.6.0+cu118', 'torchvision': '0.21.0+cu118', 'timm': '1.0.32', 'anomalib': '2.1.0', 'numpy': '2.2.6', 'pillow': '11.3.0'}, CUDA 11.8. One GPU, two CPUs, 12 GB host, 30-minute debug request. Queue wait 1 s, walltime 321 s, CPU time 89 s, host RAM 1305596 KB, exit 0.
First features {'layer2': [8, 512, 28, 28], 'layer3': [8, 1024, 14, 14]}; embedding [172480, 1536], projection [172480, 297], bank [17248, 1536], finite float32 cuda:0. Setup 4.608934 s, collection 23.856180 s, projection 0.744586 s, sampling 26.859106 s, total 56.068805 s. CUDA peak allocated 1789739520 bytes, reserved 1956642816 bytes, bank 105971712 bytes, artifact 205673690 bytes, model SHA-256 5ba61693f9c00a0f29e45ef7009e2b156b2f08f3ce1cd15391db0b850fa202fa.
All five source and local hashes passed, all fitting IDs exact in metadata.json. Strict reload checked every state tensor, GPU score/map deltas zero. CPU portability fixed probe metal_nut/test/bent/006: GPU raw score 47.51458740234375, CPU 47.514625549316406; score delta 3.814697266e-05, max map delta 0.0004272460938, mean 7.170476601e-05, existing atol 0.001 and rtol 0.0001 passed.
Image threshold 40.955326080322266, pixel threshold 36.7021369934082, separate maximum validation F1, equality positive, lowest tied cutoff. Calibration reload reproduced decisions and maps. Validation only.

| Metric | Image | Pixel |
|---|---:|---:|
| auroc | 0.972222 | 0.987433 |
| average_precision | 0.994048 | 0.895966 |
| precision | 1 | 0.792604 |
| recall | 0.958333 | 0.89315 |
| f1 | 0.978723 | 0.839878 |
| accuracy | 0.966667 | 0.9598 |
| fpr | 0 | 0.03128 |
| fnr | 0.0416667 | 0.10685 |
| iou | 0.958333 | 0.723957 |
| tp | 23 | 158703 |
| tn | 6 | 1.28606e+06 |
| fp | 0 | 41527 |
| fn | 1 | 18986 |

CPU benchmark Windows, four threads, batch 1, five warmups and 60 measured predictions, two validation cycles, no concurrent independent evaluation.

| Latency ms | Mean | Median | Population SD | P95 |
|---|---:|---:|---:|---:|
| preprocess_ms | 19.261 | 18.943 | 1.908 | 22.132 |
| forward_ms | 367.810 | 367.857 | 26.664 | 402.635 |
| end_to_end_ms | 387.098 | 388.304 | 27.686 | 424.090 |

Artifacts artifacts/phase11a-retrieved/metal_nut/full/; raw predictions, calibration and plots artifacts/evaluation/MNT-PC-BASE-001/; latency artifacts/evaluation/MNT-PC-BASE-001-latency/.

## SCR-PC-BASE-001 ? 2026-12-22 ? Passed

Screw, all 320 normal images, frozen manifest 7f3d48496b9c7882e7eb8472b16e80846821d84d716ac2f8ad6d1a6890776e83, 40 validation images. WideResNet-50-2 revision 30f73aceaaa1911830a9795b83ab1908dba18719 SHA-256 03b71d65fb2c73bb0de079a1781009f27a782ec481d2f64ab3bde9b1cdec3000, layer2/3, 224 square, ratio 0.10, nine neighbours, seed 42, batch 8, float32, two fitting threads, workers 0. Source 0b1c0ec24f4b55f220e0c1867aa09785a33d2e4c; configuration SHA-256 da0f1037912b16571494017c15e0e4c5bca5ff7bbbc6e5fe1c64ca401c554a19.
PBS job 1201791, V100 32 GB driver 550.90.07, glibc 2.17, Python 3.11.18, versions {'torch': '2.6.0+cu118', 'torchvision': '0.21.0+cu118', 'timm': '1.0.32', 'anomalib': '2.1.0', 'numpy': '2.2.6', 'pillow': '11.3.0'}, CUDA 11.8. One GPU, two CPUs, 12 GB host, 30-minute debug request. Queue wait 1 s, walltime 128 s, CPU time 115 s, host RAM 1078072 KB, exit 0.
First features {'layer2': [8, 512, 28, 28], 'layer3': [8, 1024, 14, 14]}; embedding [250880, 1536], projection [250880, 306], bank [25088, 1536], finite float32 cuda:0. Setup 2.506457 s, collection 9.815637 s, projection 0.159109 s, sampling 53.269271 s, total 65.750475 s. CUDA peak allocated 2576779776 bytes, reserved 2745171968 bytes, bank 154140672 bytes, artifact 253842650 bytes, model SHA-256 8e500a15283cbe8e1bcc749fa16261c24bc5eb774abbe630d9e194a0b35e41a1.
All five source and local hashes passed, all fitting IDs exact in metadata.json. Strict reload checked every state tensor, GPU score/map deltas zero. CPU portability fixed probe screw/test/manipulated_front/002: GPU raw score 30.543811798095703, CPU 30.543983459472656; score delta 0.000171661377, max map delta 0.0004482269287, mean 7.621786062e-05, existing atol 0.001 and rtol 0.0001 passed.
Image threshold 29.55677032470703, pixel threshold 34.2605094909668, separate maximum validation F1, equality positive, lowest tied cutoff. Calibration reload reproduced decisions and maps. Validation only.

| Metric | Image | Pixel |
|---|---:|---:|
| auroc | 0.976667 | 0.988693 |
| average_precision | 0.992192 | 0.295955 |
| precision | 0.9375 | 0.357157 |
| recall | 1 | 0.347451 |
| f1 | 0.967742 | 0.352237 |
| accuracy | 0.95 | 0.996602 |
| fpr | 0.2 | 0.00166708 |
| fnr | 0 | 0.652549 |
| iou | 0.9375 | 0.213767 |
| tp | 30 | 1854 |
| tn | 8 | 1.99837e+06 |
| fp | 2 | 3337 |
| fn | 0 | 3482 |

CPU benchmark Windows, four threads, batch 1, five warmups and 80 measured predictions, two validation cycles, no concurrent independent evaluation.

| Latency ms | Mean | Median | Population SD | P95 |
|---|---:|---:|---:|---:|
| preprocess_ms | 21.869 | 20.782 | 9.384 | 23.764 |
| forward_ms | 478.456 | 482.240 | 24.413 | 514.146 |
| end_to_end_ms | 500.352 | 503.995 | 28.806 | 535.769 |

Artifacts artifacts/phase11a-retrieved/screw/full/; raw predictions, calibration and plots artifacts/evaluation/SCR-PC-BASE-001/; latency artifacts/evaluation/SCR-PC-BASE-001-latency/.

## PatchCore category comparison ? 2026-12-22

| Metric | Bottle | Metal Nut | Screw |
|---|---:|---:|---:|
| Image AUROC | 1.0000 | 0.9722 | 0.9767 |
| Image AP | 1.0000 | 0.9940 | 0.9922 |
| Image F1 | 1.0000 | 0.9787 | 0.9677 |
| Pixel AUROC | 0.9839 | 0.9874 | 0.9887 |
| Pixel AP | 0.6672 | 0.8960 | 0.2960 |
| Pixel F1 | 0.6779 | 0.8399 | 0.3522 |
| Pixel IoU | 0.5128 | 0.7240 | 0.2138 |
| Fit seconds | 38.9707 | 56.0688 | 65.7505 |
| CPU mean forward ms | 346.5261 | 367.8097 | 478.4558 |
| Artifact MiB | 191.0891 | 196.1457 | 242.0832 |
| Bank MiB | 96.0059 | 101.0625 | 147.0000 |
| Peak allocated GPU MiB | 1626.3979 | 1706.8286 | 2457.4087 |
| Median defective mask area px | 2329.5000 | 2072.5000 | 164.5000 |
| Median defective IoU | 0.5446 | 0.5037 | 0.0000 |

Screw median mask area 164.5 pixels versus Bottle 2329.5 and Metal Nut 2072.5, with much lower pooled pixel AP/F1 and median defective IoU zero. This supports the small-defect localization hypothesis on validation; category texture, defect diversity, and imbalance also differ, so causation is unestablished. Screw pixel AUROC remains high despite low AP and recall; its positive pixels are sparse. Metal Nut flip/020 localized strongly, color/004 missed all 227 defective pixels. Screw thread_top/019 had TP 274, FP 108, FN 100; manipulated_front/002 missed all 119 defective pixels. Bottle contamination/010 was a strong example while contamination/007 over-localized (6666 FP). All normal validation masks were empty across categories. Independent thresholds have category-specific raw units. Results remain validation-only.
Comparison tables, plots and selected examples in artifacts/evaluation/patchcore-category-comparison/. No held-out, ablation, new algorithm or final selection.

## MNT-PD-BASE-001 ? 2026-12-22 ? Passed

metal_nut, all 220 normal fit images and 30 frozen validation images. ResNet-18 layers 1?3, 100 selected channels, 224 square, float32, seed 42, batch 8, two fitting threads, workers 0, covariance diagonal regularization 0.01 plus 1e-5. Source 76696fcb0776d7d0a7253d586bb171c33ed50110, config SHA-256 f6dc2f7c5644e85d3cfabe7ddd3aca81d0fbbf5772e4d21cc74cdd66c8746739, manifest 396b561585c2645f5880a2491d2835032142c05afb50e410607ccb775ce6e2b6, weights 491b427b45c94c7fb0e78b5474cc919aff584bbf / 80c49dee3da4822c009c5a7fe591e9223c5a2cfcf95a4067ca4dfb5a7b89c612.
PBS 1201830, one V100 32 GB, two CPUs, 12 GB host RAM, debug 30 minutes. Queue wait 1 s, walltime 72 s, CPU 52 s, PBS memory 1199744 KB, exit 0. Verified runtime Python 3.11.18, versions {'torch': '2.6.0+cu118', 'torchvision': '0.21.0+cu118', 'timm': '1.0.32', 'anomalib': '2.1.0', 'numpy': '2.2.6', 'pillow': '11.3.0'}, driver 550.90.07, CUDA 11.8, glibc 2.17.
First features {'layer1': [8, 64, 56, 56], 'layer2': [8, 128, 28, 28], 'layer3': [8, 256, 14, 14]}; embeddings [220, 100, 56, 56], mean [100, 3136], inverse covariance [3136, 100, 100], finite float32 CUDA, selected indices and complete ordered fitting IDs in metadata. Synchronized setup 0.926754 s, collection 8.339641 s, Gaussian 4.157736 s, total 13.424131 s. Peak allocated 933287936 bytes, reserved 1107296256 bytes. Artifact 137881912 bytes, SHA-256 d5b933a4bb2dee99cff3020b2a089d45fc8da9971506835adbf2a262b7d5f944. Strict reload [{'sample': 'metal_nut/test/bent/006', 'score_delta': 1.9073486328125e-06, 'max_map_delta': 4.76837158203125e-06, 'max_tolerance_fraction': 0.2327864021062851, 'atol': 1e-05, 'rtol': 1e-06}].
All five source/local hashes verified before load, CPU portability on metal_nut/test/bent/006 passed unchanged atol 0.001, rtol 0.0001. GPU 25.904579162597656, CPU 25.90458106994629, score delta 1.9073486328125e-06, max map delta 0.00011157989501953125, mean 1.1153538252983708e-05.
Independent raw F1-max thresholds, image 23.379392623901367, pixel 17.894336700439453, equality positive, lowest tied threshold. Calibration reload reproduced all decisions/masks. Validation only.

| Metric | Image | Pixel |
|---|---:|---:|
| auroc | 0.972222 | 0.954682 |
| average_precision | 0.993247 | 0.624025 |
| precision | 0.923077 | 0.589447 |
| recall | 1 | 0.879863 |
| f1 | 0.96 | 0.705954 |
| accuracy | 0.933333 | 0.913478 |
| fpr | 0.333333 | 0.082023 |
| fnr | 0 | 0.120137 |
| iou | 0.923077 | 0.54554 |
| tp | 24 | 156342 |
| tn | 4 | 1.2187e+06 |
| fp | 2 | 108893 |
| fn | 0 | 21347 |

CPU batch 1, four threads, 5 warmups, 60 measurements, same two-cycle protocol.

| Latency ms | Mean | Median | Population SD | P95 |
|---|---:|---:|---:|---:|
| preprocess_ms | 17.770 | 17.713 | 0.940 | 19.001 |
| forward_ms | 60.917 | 61.605 | 5.724 | 65.168 |
| end_to_end_ms | 78.713 | 79.911 | 6.030 | 83.857 |

Model and scheduler log under artifacts/phase11b-retrieved/metal_nut/, validation artifacts artifacts/evaluation/MNT-PD-BASE-001/, latency artifacts/evaluation/MNT-PD-BASE-001-latency/.

## SCR-PD-BASE-001 ? 2026-12-22 ? Passed

screw, all 320 normal fit images and 40 frozen validation images. ResNet-18 layers 1?3, 100 selected channels, 224 square, float32, seed 42, batch 8, two fitting threads, workers 0, covariance diagonal regularization 0.01 plus 1e-5. Source 76696fcb0776d7d0a7253d586bb171c33ed50110, config SHA-256 4913e78f866aeebc7f626ded5026c7477f6394576f95d9175b9696243278023a, manifest 7f3d48496b9c7882e7eb8472b16e80846821d84d716ac2f8ad6d1a6890776e83, weights 491b427b45c94c7fb0e78b5474cc919aff584bbf / 80c49dee3da4822c009c5a7fe591e9223c5a2cfcf95a4067ca4dfb5a7b89c612.
PBS 1201831, one V100 32 GB, two CPUs, 12 GB host RAM, debug 30 minutes. Queue wait 1 s, walltime 69 s, CPU 58 s, PBS memory 1207328 KB, exit 0. Verified runtime Python 3.11.18, versions {'torch': '2.6.0+cu118', 'torchvision': '0.21.0+cu118', 'timm': '1.0.32', 'anomalib': '2.1.0', 'numpy': '2.2.6', 'pillow': '11.3.0'}, driver 550.90.07, CUDA 11.8, glibc 2.17.
First features {'layer1': [8, 64, 56, 56], 'layer2': [8, 128, 28, 28], 'layer3': [8, 256, 14, 14]}; embeddings [320, 100, 56, 56], mean [100, 3136], inverse covariance [3136, 100, 100], finite float32 CUDA, selected indices and complete ordered fitting IDs in metadata. Synchronized setup 0.790587 s, collection 9.783087 s, Gaussian 0.736342 s, total 11.310016 s. Peak allocated 1057871872 bytes, reserved 1231028224 bytes. Artifact 137881912 bytes, SHA-256 3e268f58a2770a2c37df918ee9fd82cce9750ff4325aa00552276f3c3e6af1aa. Strict reload [{'sample': 'screw/test/manipulated_front/002', 'score_delta': 0.0, 'max_map_delta': 7.62939453125e-06, 'max_tolerance_fraction': 0.2517010569572449, 'atol': 1e-05, 'rtol': 1e-06}].
All five source/local hashes verified before load, CPU portability on screw/test/manipulated_front/002 passed unchanged atol 0.001, rtol 0.0001. GPU 39.936866760253906, CPU 39.93684005737305, score delta 2.6702880859375e-05, max map delta 0.0001392364501953125, mean 1.1594196621445008e-05.
Independent raw F1-max thresholds, image 25.41365623474121, pixel 32.90570068359375, equality positive, lowest tied threshold. Calibration reload reproduced all decisions/masks. Validation only.

| Metric | Image | Pixel |
|---|---:|---:|
| auroc | 0.766667 | 0.974004 |
| average_precision | 0.863902 | 0.107202 |
| precision | 0.852941 | 0.18271 |
| recall | 0.966667 | 0.247939 |
| f1 | 0.90625 | 0.210384 |
| accuracy | 0.85 | 0.995052 |
| fpr | 0.5 | 0.00295648 |
| fnr | 0.0333333 | 0.752061 |
| iou | 0.828571 | 0.117558 |
| tp | 29 | 1323 |
| tn | 5 | 1.99579e+06 |
| fp | 5 | 5918 |
| fn | 1 | 4013 |

CPU batch 1, four threads, 5 warmups, 80 measurements, same two-cycle protocol.

| Latency ms | Mean | Median | Population SD | P95 |
|---|---:|---:|---:|---:|
| preprocess_ms | 18.437 | 18.478 | 1.205 | 20.198 |
| forward_ms | 60.593 | 60.725 | 6.479 | 65.407 |
| end_to_end_ms | 79.055 | 79.752 | 6.754 | 84.495 |

Model and scheduler log under artifacts/phase11b-retrieved/screw/, validation artifacts artifacts/evaluation/SCR-PD-BASE-001/, latency artifacts/evaluation/SCR-PD-BASE-001-latency/.

## Six-model comparison ? 2026-12-22

Independent category/model thresholds. PatchCore uses WideResNet-50-2 and PaDiM uses ResNet-18. All pairs share the frozen category fitting and validation inventories.

| Category | Model | Image AUROC | Image F1 | Pixel AUROC | Pixel AP | Pixel F1 | Pixel IoU | Fit s | CPU forward ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| bottle | PatchCore | 1 | 1 | 0.9839 | 0.6672 | 0.6779 | 0.5128 | 38.97 | 346.5 |
| bottle | PaDiM | 1 | 1 | 0.98 | 0.5837 | 0.6401 | 0.4707 | 15.75 | 58.94 |
| metal_nut | PatchCore | 0.9722 | 0.9787 | 0.9874 | 0.896 | 0.8399 | 0.724 | 56.07 | 367.8 |
| metal_nut | PaDiM | 0.9722 | 0.96 | 0.9547 | 0.624 | 0.706 | 0.5455 | 13.42 | 60.92 |
| screw | PatchCore | 0.9767 | 0.9677 | 0.9887 | 0.296 | 0.3522 | 0.2138 | 65.75 | 478.5 |
| screw | PaDiM | 0.7667 | 0.9062 | 0.974 | 0.1072 | 0.2104 | 0.1176 | 11.31 | 60.59 |

PatchCore has higher pooled pixel AP/F1 across all three validation categories; PaDiM has much lower repeated CPU latency and fitting time. PaDiM Screw image AUROC and pixel AP/F1 are weaker on this validation set. Complete detector configurations differ in backbone and feature grid. No final selection, tuning, held-out generalization claim or ablation. Full CSV/JSON and grouped plot in artifacts/evaluation/six-model-comparison/.
