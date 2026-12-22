# DefectVision plan

## Confirmed scope

Local development uses Windows Python 3.11.9, torch 2.6.0+cpu, torchvision 0.21.0+cpu and Anomalib 2.1.0. All three categories are verified under data/mvtec_ad/. Use explicit manifest loaders to avoid MVTecAD's shared test and validation default. Reserve full fits for PADUM after resource verification.

P0 follows MVTec AD Bottle through manifest-based loading, frozen pretrained CNN features, Anomalib PatchCore normal memory bank, raw scores and spatial maps, validation thresholds and held-out evaluation. A local Gradio app will load fitted artifacts and show an uploaded image's decision, score, heatmap, overlay, mask and latency. Scores are uncalibrated. Include error analysis and reproducible documentation.

P1 compares PaDiM on identical splits (A), extends to Metal Nut then Screw (B), and varies Bottle coreset fraction across 0.01, 0.05, 0.10 and 0.20 (C). Defer other backbones, resolutions and deployment until P0 is complete.

## Confirmed partition protocol

Use manifests/*.csv (seed 42, quarter per original test type rounded half up). Use explicit manifest loaders with the direct PatchcoreModel interface. Never use Engine.train during development. Reserve testing for frozen configurations.

## Confirmed validation protocol

Rank raw scores and maps by AUROC and average precision. Pool all pixels across all validation images, including normal backgrounds, at 224 × 224 with nearest-neighbour binary masks. Compare only matching resolutions. Choose image and pixel cutoffs separately by maximum validation F1 across unique raw values, including equality and preferring the lowest tied cutoff. Freeze both against the model and manifest SHA-256 values. No display scaling enters evaluation. Any later normalization must use validation statistics only. Report undefined metrics as null. Keep held-out evaluation disabled until separately authorized.

## Provisional baseline and protocol

ImageNet WideResNet-50-2, layer2 and layer3, 224 × 224, batch 8, 9 neighbours, 0.10 coreset, seed 42. Verify APIs and resource use before adoption. No silent ResNet-18 fallback.

Fit train/good only. Persist relative paths, labels and masks. Check disjointness and class coverage. Target a seeded 25/75 validation/held-out split within each official test type including good. Audit library defaults against manifests. Select configurations and separate thresholds via validation precision-recall curves (D). Freeze preprocessing, normalization, settings and thresholds before final evaluation. This subset differs from the published full-test benchmark.

Report image and pixel AUROC, precision, recall and F1, plus image confusion matrix, FPR and FNR and pixel average precision. Inspect examples from each observed confusion cell and strong and weak localization (E). Record fitting duration, latency with warmup and synchronization method, bank and artifact sizes and reliable peak memory alongside device, versions, batch and resolution.

## December 2026 targets (4–5 hours daily)

Progress on December 22: all six Bottle, Metal Nut and Screw PatchCore/PaDiM baselines, validation calibrations, CPU latency and cross-category comparison completed through Phase 11B. The planned ablations, reviewed model selection, held-out evaluation and application remain pending.

- 21 — Initialize, verify environment and data, split, smoke-test features and Bottle baseline, seek validation heatmaps on verified compute.
- 22 — Compare PaDiM and extend categories as time allows.
- 23 — Evaluate validation ablations, freeze choices, test once, benchmark and analyze errors.
- 24 — Integrate app, test, finalize plots, report and README, prepare release privately.
- 25 — Use verified results for resume.

Phase 12 completed Bottle 1%, 5%, 10% (reused reference), 20% coreset comparison. Review 1% as efficiency candidate. Final selection and test protocol remain open.

Final status: selection frozen from validation, seven held-out runs completed without tuning; repository ready for publication review. Gradio and formal report deferred.
