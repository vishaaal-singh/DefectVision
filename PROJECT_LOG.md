# Project log

## Current Project State

Final held-out evaluation complete for all seven frozen models. Selection committed before test access. GitHub preparation in progress; Gradio and formal report deferred.

## Phase 1 · 2026-12-21 · Initialization and feasibility

**Status** — Assessment complete with acquisition and cluster dependencies open. Empty defectvision workspace had no Git repository. Created AGENTS.md, PROJECT_PLAN.md, PROJECT_LOG.md, EXPERIMENTS.md, README.md and .gitignore. Initialized main without a remote or commit. No changes to model configuration.

### Machine and execution

Windows 11 Home Single Language 10.0.26300, i5-1135G7 at 2.40 GHz (4 cores, 8 threads), 15.73 GiB visible RAM with 4.51 GiB free at inspection, 165.42 GiB free on C. Intel Iris Xe reports about 2 GiB adapter memory. Dedicated VRAM unverified. No nvidia-smi. CPU suitable for data checks and small smoke tests. Limited free RAM and no CUDA favor PADUM for full fitting and benchmarking. Throughput unmeasured.

Git 2.55.0.windows.3. Launcher lists 3.14 default and 3.11. Plain python runs 3.11.9 x64. No workspace venv or active venv/Conda indicator. Other environments elsewhere unknown. Python 3.11 imported torch 2.14.1+cpu and torchvision 0.29.2+cpu from different installation roots. CUDA availability False, build CUDA None. Anomalib absent from this interpreter.

### Proposed runtime

Use py -3.11 -m venv .venv locally and select its interpreter in VS Code to isolate mixed user packages. Candidate torch 2.6.0 and torchvision 0.21.0 have [matched CPU and GPU wheels](https://pytorch.org/get-started/previous-versions/). [Anomalib 2.1.0](https://pypi.org/project/anomalib/2.1.0/) requires Python >=3.10 and its [CPU extra](https://pypi.org/pypi/anomalib/2.1.0/json) declares torch >=2.4 and torchvision >=0.19. This is a metadata-compatible candidate only. Check resolution, pip check, imports, installed model signatures and split/postprocessing behavior before implementation. Capture exact versions and wheel sources separately for Windows CPU and PADUM Linux if confirmed. Recreate a separate 3.11 environment there with matching versions and driver-compatible wheels. Test portable artifacts against the same input locally.

### Acquisition

[MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad) provides pixel annotations and a download form. CC BY-NC-SA 4.0, noncommercial only, see README. No form submitted. [Published counts](https://www.mvtec.com/fileadmin/Redaktion/mvtec.com/company/research/datasets/mvtec_ad.pdf#page=4) are reference values pending local audit.

| Category | Train good | Test good | Test defective |
|---|---:|---:|---:|
| Bottle |209|20|63|
| Metal Nut |220|22|93|
| Screw |320|41|119|

Check category/train/good, test/good, test/<type> and ground_truth/<type>/<stem>_mask.png for counts, unique associations and dimensions after extraction. Prefer Bottle alone if offered. Historical MyDrive Bottle URL returned 404. Candidate mvtec-datasets.com paths under /mvtec_anomaly_detection/ for bottle.tar.xz and mvtec_anomaly_detection.tar.xz returned 404, www host failed DNS. Current category availability and exact archive sizes unverified. [Full archive estimate](https://github.com/edwardyapp/vq-vae-2-pytorch-ad) about 4.9 GB. Budget 15 GB for archive and extraction as a planning allowance. Confirm actual size and obtain approval before transfer.

### Audit and next decisions

Ran Get-Location, Get-ChildItem -Force, git --version, git status --short --branch, git init -b main, git remote -v, Get-CimInstance (OS, processor, video), Get-PSDrive C, nvidia-smi, py -0p, where.exe python, Get-Command python -All, environment checks and python -c probes for sys, importlib, torch and torchvision. Sandbox denied CIM and obscured launcher and disk information. Read-only host checks resolved these. Used Invoke-RestMethod for PyPI metadata and curl.exe -I for archive headers. Git sandbox ownership warning addressed with command-scoped safe.directory for status, remote and check-ignore checks.

Approve isolated environment setup? Provide the official form download options or an existing archive path and approve the selected size separately. Supply the PreferenceRank scripts location for read-only review. Verify scheduler, account, partition, resource limits, GPU and driver, modules, Python, storage quotas, network and transfer workflow before any submission. Keep private details outside Git. No HPC job or commit ID.

## Phase 2 · 2026-12-21 · Environment, acquisition and infrastructure

**Complete locally** — Created .venv, requirements.txt, requirements-windows-cpu.lock, scripts/verify_environment.py and scripts/verify_dataset.py. Updated README, plan and log. Data and virtual environment ignored. No global package changes. Initial commit is the root of main (git rev-list --max-parents=0 HEAD).

### Runtime evidence

Ran python -m venv .venv with 3.11.9. Used .venv/Scripts/python.exe -m pip for all package operations. Installed torch 2.6.0+cpu and torchvision 0.21.0+cpu from the official CPU index then anomalib 2.1.0. NumPy 2.4.6 and Pillow 13.0.0 resolved. pip check alone missed eager imports. Engine required tensorboard 2.22.0, VLM imports required python-dotenv 1.2.4 and WinClip required open-clip-torch. Replaced unconstrained 4.3.0 via anomalib[clip]==2.1.0 to respect >=2.23,<2.26.1, resolving 2.24.0. Removed transient tiktoken. Ran pip freeze, pip check (clean) and scripts/verify_environment.py (correct venv, CUDA false, matrix product and NumPy conversion passed, all four imports and signatures passed). Nonfatal timm.models.layers deprecation remains. No weights loaded.

### Installed API review

Inspected signatures and source under anomalib using Select-String. Both one-class constructors accept pre_processor, post_processor, evaluator and visualizer (enabled by default). Patchcore defaults to wide_resnet50_2, layer2/3, pre_trained=True, coreset_sampling_ratio=0.1 and num_neighbors=9. Padim defaults to resnet18, layer1/2/3, pre_trained=True and n_features=None. PaDiM backbone choice remains open. TimmFeatureExtractor defaults to eval and no_grad. Default antialiased resize is 256 square with ImageNet mean/std. Set the preprocessor explicitly for 224 square.

MVTecAD uses FROM_DIR test and SAME_AS_TEST validation by default. Ratios 0.2 and 0.5 do not enforce the proposed partition. Use explicit disjoint loaders with batch 8. PostProcessor collects separate validation image and pixel min/max and adaptive F1 thresholds, centers normalized scores at 0.5 at the threshold and clamps to [0,1]. Retain raw outputs for ranking and freeze validation-only transforms and cutoffs.

Engine installs a Lightning checkpoint callback under weights/lightning/model.ckpt in the run directory. Engine.predict accepts ckpt_path and delegates to Trainer.predict. Automatic pre-prediction validation applies to zero/few-shot models without checkpoints. Avoid Engine.train during development because it also tests. Verify reload later.

### Official data audit

Used Invoke-WebRequest on the [official directory](https://www.mvtec.com/research-teaching/datasets/mvtec-ad/downloads), curl.exe -fsSL for each authorized archive (HTTP 200), then invoked scripts.verify_dataset.verify per category. Original layout under data/mvtec_ad/ retained. All three license.txt files had identical Get-FileHash results and state CC BY-NC-SA 4.0. No full archive needed.

| data/raw archive | Bytes | Train good | Test good | Defective / masks | Types | Dimensions |
|---|---:|---:|---:|---:|---:|---|
| bottle.tar.xz |155880244|209|20|63 / 63|3|900 × 900|
| metal_nut.tar.xz |165414484|220|22|93 / 93|4|700 × 700|
| screw.tar.xz |195344332|320|41|119 / 119|5|1024 × 1024|

XZ streams read to EOF and tar extraction passed. Counts match Phase 1 references. Every PNG decoded at expected dimensions, every test defect type had matching ground_truth filenames, zero unmatched masks. Local SHA-256 fingerprints below are for repeat checks, without independent publisher digest comparison.

- Bottle 726512129cb3b1f47d4f6cd7c7fc9170db7fc209132249c788fec06029cb5dc3
- Metal Nut 86e3c8e163ceb19146ad3ddc408e85cc34ae02e0da430e07a73bac6bbb48532a
- Screw 0a27a365a21e472d19b9fb48cb8e4002b49fabe083bff7f4c16fa57d78154f10

### Infrastructure and handoff

Sandbox denied SSH config access. A read-only host Select-String existence check confirmed the padum alias. No connection or job. PreferenceRank path missing, no scripts inspected. SSH alias can be reused subject to connectivity. Scheduler, GPU requests, modules/CUDA, environment creation, submission, monitoring, transfers and retrieval remain unverified. What is the read-only PreferenceRank path? Next proposed task is manifest generation and leakage tests after phase approval. Ran Git staging, diff review, ignore checks and local commit only.

## Phase 3 · 2026-12-21 · EDA, split generation and isolation

**Complete** — Added scripts/splits.py, scripts/eda.py, tests/test_splits.py, tests/test_batches.py, manifests/ and .gitattributes (LF for portable hashes). Refactored scripts/verify_dataset.py to share decoded-file audits. Updated README, plan and log. Local commit identified by subject "Freeze verified MVTec partitions and add leakage and batch checks".

Ran .venv/Scripts/python.exe with -m scripts.splits twice, -m scripts.eda and -m unittest discover -s tests -v. Inspected installed dataset, validator, preprocessor and Engine source with Select-String. Used Get-FileHash manifests/SHA256SUMS. Reproduction commands in README.

### Partition evidence

All train/good reserved for fitting. Seed 42 per category, sorted paths, nearest quarter per test stratum rounded half up for validation. The following is manifests/summary.csv, with counts ordered fit, validation, held-out test.

```csv
category,defect_type,seed,fit,validation,test
bottle,ALL,42,209,21,62
bottle,broken_large,42,0,5,15
bottle,broken_small,42,0,6,16
bottle,contamination,42,0,5,16
bottle,good,42,209,5,15
metal_nut,ALL,42,220,30,85
metal_nut,bent,42,0,6,19
metal_nut,color,42,0,6,16
metal_nut,flip,42,0,6,17
metal_nut,good,42,220,6,16
metal_nut,scratch,42,0,6,17
screw,ALL,42,320,40,120
screw,good,42,320,10,31
screw,manipulated_front,42,0,6,18
screw,scratch_head,42,0,6,18
screw,scratch_neck,42,0,6,19
screw,thread_side,42,0,6,17
screw,thread_top,42,0,6,17
```

SHA-256 values for manifests/ files from SHA256SUMS (itself fed0600fe62aaa1330438438087f2300091f8d7fb9bfbfb946300b90742c778f).

```text
0deb0fdd2c889701f70b9be12c8dcdf8914c6fdab8dc81869eec2143af538deb  bottle.csv
396b561585c2645f5880a2491d2835032142c05afb50e410607ccb775ce6e2b6  metal_nut.csv
7f3d48496b9c7882e7eb8472b16e80846821d84d716ac2f8ad6d1a6890776e83  screw.csv
2241d73363333ff0bf25c893ad1f3046de6abd8839ea865ca4a5025b99b3b9aa  summary.csv
```

Four tests passed. Exact inventory coverage, disjoint paths, correct sources, labels and masks, class and type coverage and byte reproducibility even from reversed input passed. No cross-partition file SHA-256 duplicates across all categories. Negative controls rejected corrupt assignments, missing rows, duplicate paths, wrong masks, absent strata, identical content and overwrite attempts. Hash checks cover exact bytes only.

### Findings

Original test defective shares and validation foreground percentages below. Pixel summaries are per defective validation image at native resolution. Masks are single-channel L, with validation background 0 and foreground 255.

| Category | Image and mask dimensions | Image mode | Original good / defective | Defective share | Median area | Mean area |
|---|---|---|---|---:|---:|---:|
| Bottle |900 × 900|RGB|20 / 63|75.90%|4.65%|5.93%|
| Metal Nut |700 × 700|RGB|22 / 93|80.87%|4.11%|14.75%|
| Screw |1024 × 1024|L|41 / 119|74.38%|0.33%|0.35%|

Local artifacts/eda/ contains summary.json, composition.png and examples.png. Screw required grayscale expansion for color overlays. Only fitting and validation examples visualized. No held-out model evaluation or qualitative inspection.

### Anomalib 2.1.0 integration

Use separate per-category manifest datasets filtered to fit and validation and pass DataLoaders directly to Engine.fit via train_dataloaders and val_dataloaders. Avoid MVTecAD SAME_AS_TEST and Engine.train. Keep final test rows out of development loaders. Sample ImageItem carries image, gt_label, gt_mask, image_path and mask_path. Convert RGB (replicate grayscale), resize bilinearly once to 224 square, scale to float [0,1]. Resize masks with nearest neighbour to identical geometry and binarize. Synthesize zero masks for empty paths. ImageBatch.collate yields B×3×224×224 images, B boolean labels from 0/1 and B×224×224 boolean masks. Smoke tested two fit samples per category and all 91 validation rows. All 70 defective validation masks retained foreground, all normal masks stayed empty.

Proposed loader owns geometry and ImageNet normalization once (mean 0.485/0.456/0.406, std 0.229/0.224/0.225), with pre_processor=False. Smoke check ends before normalization. Disable built-in postprocessing with post_processor=False and capture raw pred_score and anomaly_map before validation-only normalization or thresholds. Keep ranking metrics on raw outputs. No model instantiated.

No unresolved data errors or baseline changes. No PreferenceRank path supplied, infrastructure review pending and no jobs submitted. Next decision is approval for Bottle feature checks and access to the prior scripts.

## Phase 4 · 2026-12-21 · Pretrained CNN diagnostic

**Complete** — Added src/dataset.py, scripts/features.py and tests/test_features.py. Consolidated tests/test_batches.py around the reusable loader. Updated README and this log. Local commit subject "Verify frozen Bottle CNN activations and PatchCore embedding shapes". No anomaly experiment or registry entry.

Reviewed installed Anomalib 2.1.0 PatchcoreModel, TimmFeatureExtractor, KCenterGreedy and timm 1.0.32 resnet config using Select-String and timm.get_pretrained_cfg. Ran .venv/Scripts/python.exe -c with hf_hub_download as in README. Official timm/wide_resnet50_2.racm_in1k model.safetensors revision 30f73aceaaa1911830a9795b83ab1908dba18719, 275835296 bytes cached outside Git. Anonymous access and Windows symlink warnings did not block caching. With HF_HUB_OFFLINE=1 ran python -m scripts.features and python -m unittest discover -s tests -v via the venv interpreter. No random fallback. Existing timm deprecation warning remains.

Shared loader uses RGB conversion, bilinear 224 square resize, float32 scaling and one ImageNet normalization. Masks use nearest neighbour and boolean conversion. Disable future model preprocessing. Only normal Bottle train/good/000.png and 001.png entered the extractor. The regression suite checks validation collation separately. No test inference. Get-FileHash manifests/SHA256SUMS matched Phase 3.

### Measurements

Local i5-1135G7 CPU, four torch threads, one image per pass. Cached PatchcoreModel setup including eval and freezing took 2.196 s. The timm features-only extractor through layer3 has 24,862,528 parameters, zero trainable. Used torch.inference_mode without optimization. perf_counter around feature_extractor only excluded preprocessing, pooling, alignment and plotting. First call 317.319 ms, second warmed call 190.884 ms. Single observations on different inputs provide a smoke check only.

All tensors CPU float32. Input [1,3,224,224], layer2 [1,512,28,28], layer3 [1,1024,14,14]. Raw pre-pooling statistics with population standard deviation, no NaN or infinity.

| Image | Layer | Min | Max | Mean | Std |
|---|---|---:|---:|---:|---:|
|000|2|0|34.68559|1.64195|2.71571|
|000|3|0|40.99158|0.87149|1.90778|
|001|2|0|32.21786|1.63940|2.70882|
|001|3|0|46.78194|0.86895|1.91082|

Called installed feature_pooler (3×3 average, stride 1, padding 1), generate_embedding (bilinear layer3 alignment to layer2 grid, default align_corners=False, concatenate channels in layer order) and reshape_embedding (NCHW to NHWC then flatten batch and spatial axes). Both measured grids [1,1536,28,28] and matrices [784,1536] matched expectations. Skipped detector forward entirely. Local artifacts/features/diagnostic.json records precise values. activations.png shows sample 000 and the top three channels per layer by spatial mean, stable ties and independent scaling. These are intermediate responses without anomaly scores.

### Theoretical storage

209 × 784 = 163856 rows. Floor the ratio times this count as in KCenterGreedy, then multiply by 1536 × 4 bytes. Embedding payload only, excluding workspace and model. No peak RAM or VRAM measurement.

| Fraction | Rows | Bytes |
|---|---:|---:|
|1|163856|1006731264|
|0.01|1638|10063872|
|0.05|8192|50331648|
|0.10|16385|100669440|
|0.20|32771|201345024|

Seven tests passed covering normalization, dtype, split filtering, collation, frozen eval mode, finite features, embedding shapes, empty memory bank and prior leakage checks. No full bank, sampling, scoring or jobs. Next decision is whether to authorize a small fitting smoke test. Obtain PreferenceRank location before reviewing infrastructure and verify PADUM before full fitting.

## Phase 5 · 2026-12-21 · Reusable PatchCore implementation complete

Created configs/patchcore.json, src/patchcore.py, scripts/train.py and scripts/predict.py. Reviewed Anomalib 2.1.0 torch_model.py, lightning_model.py, anomaly_map.py and GaussianBlur2d via Get-Content and Select-String. The Lightning wrapper calls self.model(batch.image) and self.model.subsample_embedding. Used those same PatchcoreModel operations directly for clear stage timings and raw outputs without automatic loaders, evaluator, visualizer, preprocessing or postprocessing. No optimizer, gradient updates or test loader. src.dataset owns ImageNet normalization once.

Configuration retains WideResNet-50-2, timm/wide_resnet50_2.racm_in1k (Phase 4 cache), layers 2/3, 224 square, ratio 0.1, nine neighbours, seed 42 and zero workers. Full mode defaults to all fit rows, CUDA and batch 8. Explicit smoke mode sets CPU, four torch threads, batch 1 and eight rows. Verified CSV against manifests/SHA256SUMS. Used a seeded sample without replacement and enforced train/good plus label zero before collection. Backbone frozen in eval while the outer training branch returns patches. Drained each batch buffer into preallocated storage to avoid repeated concatenation. Anomalib performs greedy coreset sampling on that bank.

During inference each patch receives its nearest bank vector's Euclidean distance (k=1). The highest distance selects the image's critical patch. The nearest bank vector's nine nearest bank neighbours form the support set. Multiply the maximum distance by one minus the first softmax component over distances from the critical patch to those support vectors. The spatial branch reshapes unweighted patch distances to 28 × 28, upsamples by nearest neighbour (F.interpolate default) to 224 square and applies Gaussian smoothing (sigma 4, 33 square kernel, reflect padding). Preserved raw outputs before per-image display scaling. No score normalization, tuning, threshold or predicted masks.

## Phase 6 · 2026-12-21 · BTL-PC-SMOKE-001 passed

Added tests/test_patchcore.py and updated README.md, EXPERIMENTS.md and this log. Both phases share local commit subject "Fit and reload a diagnostic PatchCore bank with raw validation inference". From project root with HF_HUB_OFFLINE=1 and .venv/Scripts/python.exe ran the following.

- -m scripts.train --smoke
- -m scripts.predict artifacts/patchcore/bottle/smoke/model.pt --validation --plot
- -m unittest discover -s tests -v
- -m scripts.predict artifacts/patchcore/bottle/smoke/model.pt --image data/mvtec_ad/bottle/test/good/000.png

Windows CPU i5-1135G7. Bottle fit IDs in order under bottle/train/good/ were 163, 028, 006, 189, 070, 062, 057, 035. Full subset [6272,1536], sampled bank [627,1536] CPU float32, finite and nonempty, 3,852,288 tensor bytes. perf_counter setup 1.4629 s, loading batches and collecting features 1.2341 s, coreset 1.0918 s, total 3.7887 s. Total includes model initialization and excludes manifest preparation, serialization and validation.

Local artifacts/patchcore/bottle/smoke/model.pt is 103,550,682 bytes. Saved state_dict including backbone and bank, config and bank shape. metadata.json includes versions, manifest digest, IDs and timings. Fresh CPU instance constructed without downloading weights, sized the bank from saved state then loaded strictly with weights_only=True. On bottle/test/broken_large/004 the absolute score delta and maximum absolute pixel delta were both 0 (atol 1e-6, rtol 0). GPU-to-CPU transfer remains unverified.

### Raw validation diagnostics

First validation row per defect type and first two good rows, in sorted type order. IDs below retain the original bottle/test/ prefix. Each map [1,1,224,224] and all scores and pixels finite. CPU forward milliseconds exclude file loading, preprocessing, artifact loading, rendering and writing. No warmup before the first prediction in the validation process.

| Sample ID | Label | Raw score | Map min | Map max | ms |
|---|---:|---:|---:|---:|---:|
| bottle/test/broken_large/004 |1|71.704735|2.522731|70.056557|132.676|
| bottle/test/broken_small/003 |1|63.387318|2.194767|61.447136|119.993|
| bottle/test/contamination/002 |1|60.516861|2.315395|57.641319|143.588|
| bottle/test/good/000 |0|27.870173|2.128301|25.226208|127.647|
| bottle/test/good/001 |0|31.149179|2.119110|28.948647|142.077|

Under the run directory, validation/predictions.json and map_0.npy through map_4.npy preserve outputs. validation/overview.png shows inputs, display-scaled maps, overlays and ground truth. Normal masks are synthetic zeros. Verified PNG integrity with Pillow (1400 × 1680). Single-image mode reproduced good/000 score and NumPy array_equal confirmed the same map (138.579 ms).

All 11 tests passed, including invalid configs and banks, fitting isolation, subset determinism, blocked test access, cached reload and prior regressions. Only the existing timm import deprecation warning appeared during runtime. No fitting failures. Git staging uses a repository-scoped safe.directory exception. No push.

Next proposed step is obtaining the read-only PreferenceRank checkout location and checking PADUM connectivity, scheduler, GPU limits, driver, modules, Linux wheels, transfers and output paths. Local SSH alias previously confirmed. No job submitted. Request authorization before GPU smoke work and full fitting.

## Phase 7A · 2026-12-21 · Infrastructure discovery and staging

**Local preparation complete, GPU execution pending.** Added hpc/stage.py, hpc/verify_inputs.py, hpc/verify_gpu.py, hpc/job.sh and hpc/compare.py. Updated .gitattributes, src/patchcore.py and scripts/train.py in commit 8f754c1. Documentation changes in README.md, EXPERIMENTS.md and PROJECT_LOG.md. No hyperparameter changes. Instrumented first-batch CNN shapes and device, effective configuration SHA-256, commit, CUDA model/runtime and peak allocated/reserved bytes during fitting. Smoke reload now uses the same device to separate serialization checks from cross-device comparisons.

Local commands included Get-FileHash, python -m hpc.verify_inputs, python -m compileall -q hpc scripts/train.py, python -m scripts.train --smoke --output artifacts/phase7-local and python -m unittest discover -s tests -v using the project interpreter and offline cache. All 11 tests passed. CPU instrumentation check reproduced the eight IDs, layer2 [1,512,28,28], layer3 [1,1024,14,14], [6272,1536] embeddings and [627,1536] bank. Reload deltas zero. Existing timm deprecation warning persisted. No new performance claims.

### Verified environment and previous workflow

Used authorized ssh padum in batch mode with strict host checks. Linux x86_64, glibc 2.34, default Python 3.14.7, python3.11 3.11.11 with ensurepip 22.3.1 but no global pip for that interpreter. Non-interactive shells require source /etc/profile for PBS and modules. Used qstat -Bf, qstat -Q, qstat -Qf, pbsnodes, module avail, df, lfs quota, command -v and curl HEAD. Initial shell quoting broke an awk filter, resolved using cut. PBS 2024.1.5, standard default with seven-day maximum, debug up to 30 minutes and a specialized enabled GPU queue with 1–8 GPUs and 24-hour ceiling. Eligibility is separate. Node inventory includes 1, 2, 4 and 8 GPU configurations. CUDA toolkit modules through 12.3 visible. This does not establish the NVIDIA driver or GPU compatibility. Login-node HTTPS probes to PyPI and PyTorch timed out. Plan an offline Linux wheelhouse if authenticated proxy access is unavailable. Scratch writable with about 15.7 GiB below soft quota at discovery. Local scp/sftp and remote rsync, tar and sha256sum available.

User-authorized read-only inspection of previous remote PreferenceRank scripts confirmed PBS select chunks, software=PYTHON, joined logs, environment-supplied interpreter and working directory, HF offline cache, thread controls and separate CPU architecture constraints for previous accelerator targets. No project or queue in the scripts, no current eligibility inferred from historical directives. No prior files modified. qselect returned no recent user jobs and amgr ls project reported an expired allocation-manager token despite successful SSH.

### Transfer preparation

Ran python -m hpc.stage and tar -tf. Local ignored bundle artifacts/transfer/8f754c1de9d81def94b4d0eed39246d5d0f75572/bottle.tar has 431800320 bytes and SHA-256 d7f62da0df05f0420723f10ae71a2538907ac9c6e8d1d02203dfb59944867a93. Verified Bottle archive and CSV against recorded hashes. Cached timm revision 30f73aceaaa1911830a9795b83ab1908dba18719 model.safetensors SHA-256 03b71d65fb2c73bb0de079a1781009f27a782ec481d2f64ab3bde9b1cdec3000. Included only selected source, PBS helpers, config, Bottle inputs and cache. No Windows venv. Created a new private scratch directory and initiated scp of bottle.tar and SHA256SUMS.

### Phase 7B · 2026-12-21 · Remote staging verified, driver probe queued

User refreshed the allocation manager login. Confirmed project membership and balance query, enabled queue and PBS acceptance. Private project and queue selections remain outside Git. Source revision 8f754c1de9d81def94b4d0eed39246d5d0f75572. Used scp with strict host checks to the isolated phase7-8f754c1 scratch directory. Remote sha256sum -c SHA256SUMS passed, tar -xf extracted the project and separate SHA-256 comparisons matched the Bottle archive, manifest and pretrained weights. bash -n hpc/job.sh passed. Selective tar -xJf extracted bottle/train/good and bottle/test/broken_large/004.png (frozen validation ID). Confirmed 209 fit PNGs and one validation PNG. No held-out images extracted or used for inference.

Created isolated Linux environment with python3.11 -m venv .venv. Python 3.11.11, pip 22.3.1, empty-environment pip check clean. No CUDA wheel selected yet. Login node package hosts timed out. About 14.8 GiB below scratch soft limit after staging. Next verify the driver before choosing official wheels and transferring any offline wheelhouse.

Authorized driver-only probe 1198897 submitted with qsub, STAGE=probe, joined output, software=PYTHON, one chunk, two CPUs, one GPU, 4 GB host RAM and five minutes walltime. PBS qtime 2026-12-21 14:09:29 cluster clock. qstat -xf reported Q, insufficient free nodes. No start, exit status, elapsed time, actual GPU or driver observed yet. Expected log dvprobe.o1198897 in the remote working directory. This is separate from the diagnostic and full baseline. No GPU fitting jobs submitted. Next check qstat -xf 1198897 and its log before any resubmission. No user decision on fitting required until environment and probe verification. Request separate approval for the eight-image GPU smoke job, then report full resource proposal and obtain approval only after smoke success. No threshold, final inference or portability claims.

### Phase 7C · 2026-12-21 · Alternative GPU request blocked

User authorized the prior Skylake GPU target as an alternative. Checked qstat and pbsnodes. qalter accepted the node change for probe 1198897, but qmove to the standard queue repeatedly failed at the project job cap. Restored the original node selection with qalter and confirmed Q via qstat -xf. Intermittent SSH timeouts resolved on retry. No duplicate submission or account change. Retry the alternative when the project has a free standard queue slot, after checking the existing job.

## Phase 8A · 2026-12-21 · Local validation infrastructure complete

Checked existing PBS driver probe twice via ssh padum and qstat -xf 1198897, qstat -T and qstat -Q. At 14:40 IST it remained Q for lack of free nodes, estimated start 22:06 IST. No GPU or exit information yet. No job submitted in this phase.

Added src/evaluation.py, src/calibration.py, configs/calibration.schema.json, src/evaluation_plots.py, scripts/evaluate.py and tests/test_evaluation.py. Updated requirements.txt to declare installed scikit-learn 1.9.1 and matplotlib 3.11.2 directly, plus README.md, PROJECT_PLAN.md and this log. EXPERIMENTS.md retains pending BTL-PC-BASE-001. Local commit subject "Add validation-only metrics, calibration and synthetic evaluation checks".

Raw AUROC and average precision use scikit-learn. Metrics pool all 224 × 224 pixels across images including normal backgrounds. Nearest-neighbour masks follow the shared loader. TP, TN, FP, FN use positive >= cutoff. Precision = TP / predicted positives, recall = TP / actual positives, F1 = 2TP / (2TP + FP + FN), IoU = TP / (TP + FP + FN), accuracy = correct / total. FPR and FNR divide false positives and negatives by actual negatives and positives respectively. Zero denominators and single-class ranking return null. Reject empty arrays, nonfinite inputs, nonbinary truth and mismatched geometry.

Separate validation-only image and pixel selectors drop the thresholdless PR endpoint and calculate F1 from counts. First maximum in ascending raw thresholds favors recall on ties. Versioned JSON binds both cutoffs to model and manifest SHA-256. Frozen application requires compatible geometry. Test requests and smoke models rejected. Full evaluation checks training config hash, expected configuration, bank size, fitting IDs, validation count, unique sample IDs and model digest. Shared evaluation consumes a prediction callable. Save ordered raw arrays, metrics and plots before calibration. No metric uses per-image display scaling.

Ran .venv/Scripts/python.exe -m unittest discover -s tests -v with HF_HUB_OFFLINE=1 twice, including after schema and geometry checks. All 18 passed (seven new). python -m pip check clean. Existing timm warning only. Synthetic integration processed two fixtures once each, generated three temporary figures and verified JSON round-trip, fingerprint rejection and identical masks after threshold application. Known tie selected -1 over 3 at F1 2/3. Known confusion TP 2, TN 4, FP 1, FN 1 produced IoU 0.5. No operational thresholds, smoke calibration, baseline scores or held-out predictions. Full artifact integration still pending.

Next check the existing driver probe, resolve Linux GPU dependencies and seek separate GPU smoke authorization. Run actual validation only after full fitting and artifact verification.

## Phase 7E · 2026-12-21 · CPU feasibility diagnostic

Existing probe 1198897 checked with ssh padum, qstat -xf and qstat -T at 14:44 IST. Still Q, insufficient free nodes, estimated 22:06 IST. No submissions. Read project records and inspected src/patchcore.py and installed Anomalib 2.1.0 k_center_greedy.py, random_projection.py and PatchcoreModel via Get-Content and Select-String.

### Resource snapshot and method

Get-CimInstance Win32_OperatingSystem and Win32_Processor, Get-PSDrive C and Get-Process showed an i5-1135G7 (4 cores, 8 logical, 5% load), 15.73 GiB visible RAM, 4.38 GiB available and 160.13 GiB free disk. Largest working sets included Memory Compression 1,248 MiB, ServiceShell 993 MiB, ChatGPT 641 MiB and Code 390 MiB. No unrelated processes stopped.

Created scripts/benchmark_fit.py. Used the existing fit function and frozen Bottle fitting inventory. One Random(42).sample of 64 indices supplies nested prefixes. No validation or test images loaded. Batch 1, four torch threads, workers 0, float32, seed 42, 224 square, WideResNet-50-2 revision 30f73aceaaa1911830a9795b83ab1908dba18719, layers 2/3, ratio 0.10 and nine support neighbours. Timed the original projection fit and transform methods without retaining additional tensors. Outputs are diagnostics only. No model saved. Min available RAM sampled every 250 ms with an 1800 MiB stop threshold. Per-worker wall limits 100/150/300 s. Require measured headroom and projected runtime before 64.

### Source findings and memory assessment

The pipeline allocates one [N,1536] float32 buffer, copies each batch once, then empties the model buffer to avoid repeated concatenation. For N = 784 × images Anomalib uses SparseRandomProjection(eps=0.9) with D = floor(4 ln N / 0.162). Despite sparse entries, the projection matrix is dense float32 storage [D,1536]. The transform multiplies by its transpose. The float conversion on an already float32 matrix need not copy. KCenterGreedy picks an initial random index then scans N projected vectors against a single center with F.pairwise_distance(p=2) at each iteration. It updates an N-element minimum vector, takes argmax and finally gathers selected rows from the original embeddings. There is no N × N allocation. Broadcast arithmetic may create transient N × D buffers. Distances and minimum updates allocate vectors. Indexed gathering materializes the sampled bank. The final .to with matching dtype/device need not copy. Finiteness checks also allocate temporary masks.

For 209 images only, theoretical N=163856, D=296 and K=16385. Raw embeddings 960.09 MiB, projected rows 185.02 MiB, projection matrix 1.73 MiB, each dense projected-size temporary 185.02 MiB, sampled bank 96.01 MiB. These sizes exclude runtime, model, activations and allocator overhead. Simultaneous lifetimes vary. They are not a measured full-fit peak.

### Measurements and limits

Ran .venv/Scripts/python.exe -m scripts.benchmark_fit, then repeated with --seconds 360 after correcting peak tracking. psutil absent. Used Windows GlobalMemoryStatusEx and GetProcessMemoryInfo instead. First attempt monitored the tiny Windows venv launcher, invalidating its peak column and weakening the process timeout safeguard. System RAM monitoring was valid. Get-Process confirmed the actual worker PID and adequate RAM before the 64-image step. No timeout or memory kill occurred. Verified sys._base_executable with __PYVENV_LAUNCHER__ preserves the venv prefix and direct worker PID. Repeated all sizes. Combined worker wall time across both passes was 313.5 seconds including imports. No other applications terminated.

Each row completed at batch 1, four threads. Shapes use N × 1536 raw, N × D projected and K × 1536 sampled. Collection includes image I/O and CNN work. Projection includes matrix fitting and transform. Sampling column excludes projection and includes selection, gathering and timer overhead. Fit total includes model setup but excludes interpreter launch, imports and preflight. Peak is Windows worker peak working set, not system-wide or private allocation. RAM floor is sampled system availability.

| Pass | Images | N | D | K | Collection s | Projection s | Sampling s | Total s | Peak MiB | RAM floor MiB | Bank bytes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Initial|16|12544|233|1254|2.277|0.117|4.610|8.492|invalid|3558|7704576|
|Initial|32|25088|250|2508|4.836|0.161|19.324|25.771|invalid|3481|15409152|
|Initial|64|50176|267|5017|9.494|0.269|82.658|93.884|invalid|3230|30824448|
|Corrected|16|12544|233|1254|2.366|0.099|4.486|8.368|1026.44|3730|7704576|
|Corrected|32|25088|250|2508|4.766|0.153|18.456|24.796|1025.15|3672|15409152|
|Corrected|64|50176|267|5017|9.541|0.283|77.816|89.076|1093.78|3323|30824448|

All banks passed the shared shape and finiteness checks. Verified ID prefixes by reading artifacts/benchmark_fit/worker/{16,32,64}.json with Python. The initial logs are one directory above. A PowerShell log-tail substring failed on short lines, resolved by bounding the start index. Existing timm warning only during fits.

Regression command with HF_HUB_OFFLINE=1 and the venv interpreter:
python -m unittest discover -s tests -v -k test_normalization -k test_filter -k test_evaluation -k test_frozen_features -k test_configuration -k test_normal_only -k test_bad_banks -k test_duplicate_and_write_guard -k test_reject_corruption

15 passed. Excluded test_collate, test_reload and test_frozen_manifests because they read real validation or held-out image bytes. No edits to baseline fitting code or manifests. Files changed are scripts/benchmark_fit.py, PROJECT_LOG.md and EXPERIMENTS.md. Local commit subject "Measure nested CPU PatchCore costs under time and RAM limits".

### Recommendation 2 — possible but inefficient

Estimate only. Scaling corrected sampling durations by (N × D × K) gives 920–973 seconds for full selection, plus about 31 seconds for linear collection and a few seconds for setup and projection. Allow roughly 15–25 minutes overall at batch 1 for thermal throttling, bandwidth and larger working sets. This planning range is not a confidence interval. The measured 64-image peak plus expected growth of the raw and projected buffers and extra temporary space suggests roughly 2–2.5 GiB working set could suffice, with uncertainty from paging and allocation lifetimes. No 209-image measurement or batch-8 safety guarantee. Prefer PADUM for repeated experiments. If the queue remains long, discuss a separately authorized CPU fallback with fresh RAM preflight, the same scientific settings and a live watchdog. Do not bypass the current full-CPU guard without approval.

## Phase 7F preflight · 2026-12-21 · Blocked before launch

Four ssh padum qstat checks timed out during SSH connection. Last confirmed PBS state Q from Phase 7E, current status unknown. V100 alternative retry schedule observed paused. No submission, cancellation or queue change.

Prepared scripts/cpu_baseline.py, scripts/benchmark_fit.py, scripts/train.py, src/patchcore.py, scripts/evaluate.py and tests/test_patchcore.py. Explicit guarded CPU entry point is python -m scripts.cpu_baseline --allow-full-cpu. Default full training stays CUDA. Added direct worker watchdog, 1800 MiB stop floor, 2100 second limit, projection timing, metadata and CPU identity checks. Worker and full evaluation remain unverified.

Get-CimInstance, Get-PSDrive and Get-Process confirmed initial available RAM around 3.48 GiB and 160 GiB disk free. Python preflight() reported 4083 then 3783 MiB, below 4096 MiB. Stopped before launching. No application terminated. Ran .venv/Scripts/python.exe -m unittest discover -s tests -k test_configuration -k test_isolation -v (2 passed). No full fit attempted. BTL-PC-BASE-001 and validation pending. Next verify fresh memory headroom and PADUM status. Full regression and validation work remain.

### PADUM probe follow-up · 2026-12-21

Read-only ssh padum, qstat -xf 1198897 and cat dvprobe.o1198897 confirmed F, exit 127. PBS queued 14:09:29, started 16:05:20 IST (1:55:51 wait), reported walltime 1 s. NVIDIA A100 80GB PCIe, 81920 MiB, driver 595.71.05. GPU query passed before python3.11 was missing from the batch PATH. Login-node readlink -f .venv/bin/python resolves to /usr/bin/python3.11 and reports 3.11.11. Compute-node availability of this absolute path remains unknown. Check interpreter availability under allocation before fitting. CUDA tensor execution unverified. No further submissions.

### Phase 7 · GPU runtime recovery · 2026-12-21

Read the user-provided local PreferenceRank PROJECT_LOG.md and scripts read-only. Its successful A100 workflow used shared Python 3.11 and CUDA 11.8 with an older torch. Its V100 debug workaround needed Python 3.10 due to older glibc. PBS qstat -Qf confirmed the departmental project has a zero standard-queue limit. The earlier suggestion that waiting for a standard slot would resolve that limit was incorrect. Do not infer equivalent environments across node types.

The prior login host venv used an absolute system Python path. Replaced the PBS script's PATH lookup and .venv reference with the scratch runtime311/bin/python interpreter. Added an explicit verify stage that exits before any fitting. No changes to PreferenceRank or other environments. Refreshed README.md, hpc/job.sh, hpc/stage.py and hpc/copy_cuda.py.

Direct package-host probes on the login node timed out. The default Conda channels requested terms acceptance, which was not granted or attempted. Used the cached conda-forge packages with conda create --offline --override-channels -c conda-forge -p "$PWD/runtime311" python=3.11.18 pip. Verified Python 3.11.18 and pip 26.3 in the isolated scratch environment. Selected official torch 2.6.0+cu118 and torchvision 0.21.0+cu118 based on the observed A100 and driver 595.71.05, PyTorch's previous versions index and NVIDIA CUDA backward compatibility. No version changes in the Windows venv.

Used pip download --no-deps with CPython 3.11 Linux wheel tags and the official PyTorch cu118 index. Compared Linux distribution metadata. Copied only ten matching NVIDIA CUDA 11 dependency distributions from an existing shared installation with RECORD hash verification in the new runtime. NCCL required 2.21.5 instead of the cached 2.20.5. Obtained that wheel and Triton 3.2.0 from the official PyTorch index after PyPI timeouts. Packed 88 smaller wheels for offline transfer. Used scp then sftp reput to resume interrupted PyTorch transfer and put for new files. Verified torch SHA-256 and job.sh hash bd17ed9d13074c4371d4e67afbfc5b2e121793f756931fa9f1076ef22662d792, checked bash -n and compiled local HPC Python scripts. No training authorization implied by the environment-only verification request.

All five transferred package files passed sha256sum -c (torch, torchvision, Triton, NCCL and packages.tar). Installed via runtime311/bin/python -m pip install --no-index --find-links . --find-links wheels with torch 2.6.0+cu118, torchvision 0.21.0+cu118, anomalib[clip] 2.1.0, timm 1.0.32, TensorBoard and python-dotenv. Initial pip check clean but eager Anomalib video imports needed requests. Added requests 2.34.2 from the wheelhouse and reran pip check, hpc.verify_inputs and imports. Verified torch, torchvision, CUDA build 11.8, Patchcore, Padim and Engine on login host. No GPU compute on login node. Saved remote linux.lock, retrieved via scp and replaced the packaging local build path with verified version 26.4 in requirements-linux-cu118.lock. The staged model code remains at the original Phase 7 revision with updated environment scripts.

One authorized verification-only PBS job 1199582, submitted 19:31:49 IST with STAGE=verify, same A100 node class, 1 GPU, 2 CPUs, 4 GB host memory, 5-minute limit, joined log dvverify.o1199582. At 19:32:43 qstat -xf and qstat -T showed Q (insufficient free nodes), no start estimate. This checks imports and CUDA matrix multiplication only. GPU smoke and full fit remain pending, separately gated. Do not resubmit while queued.

### V100 compatibility check · 2026-12-21

After authorization, checked qstat -xf and pbsnodes, changed queued job 1199582 with qalter to Skylake and qmove to debug. No new submission. Two CPUs, one GPU, 4 GB RAM and five minutes requested. PBS recorded debug entry 19:36:58 IST, start 19:36:59, walltime 13 seconds, exit 1. Remote dvverify.o1199582 confirms Tesla V100-PCIE-32GB, 32768 MiB, driver 550.90.07 and Python 3.11.18. pip check rejected scikit-learn, OpenCV, Triton, NumPy, pandas, SciPy, contourpy, scikit-image, Pillow and sentencepiece. Installed wheel tags require glibc 2.24 to 2.28 minimum, consistent with the older V100 platform. Actual node glibc version was not measured. No CUDA matrix check or fitting ran. Preserve runtime311. A separate V100-compatible dependency set or an A100 verification would require a fresh job.

### V100 runtime preparation and verification · 2026-12-21 to 2026-12-22

Created v100env with runtime311/bin/python -m venv --without-pip and bootstrapped pip offline. Linked the verified NVIDIA distributions from runtime311 to conserve quota. Keep that environment intact. Used pip download with CPython 3.11 manylinux2014-compatible tags, scp, sha256sum -c and pip install --no-index --find-links wheels --find-links v100-wheels -r requirements-linux-v100.lock after installing torch, torchvision and compatible Triton. Replaced the ten incompatible wheel builds and added pytz. Recovered from pandas transfer timeouts. Both runtimes retain the same torch, torchvision, Anomalib and timm versions. No model configuration changes.

Transfer hashes passed for three archives, the lock, Triton and hpc/job.sh. bash -n, pip check, python -m hpc.verify_inputs and offline imports of Patchcore, Engine and the verification module passed. Saved v100.lock remotely. hpc/stage.py includes both locks. Local python -m compileall -q hpc and python -m unittest discover -s tests completed with 17 passes and one skip.

PBS showed free Skylake GPUs and no GPU free on the previously probed A100 host. Used the available V100 class because an unrestricted GPU request could select other hardware. amgr ls project reported an expired token but qsub accepted the single authorized debug verification. Job 1200035 started 00:11:49 IST on Dec 22, one CPU, one GPU, 4 GB memory, five-minute limit, STAGE=verify and DV_RUNTIME=v100env. qstat -xf 1200035 and dvverify.o1200035 confirmed Tesla V100-PCIE-32GB, driver 550.90.07, glibc 2.17, Python 3.11.18 and clean pip check. PBS finished with exit 0 after 00:04:31, 42 CPU seconds and 619472 KB reported memory. Verified ImageBatch and PatchcoreModel imports, torch 2.6.0+cu118, torchvision 0.21.0+cu118, Anomalib 2.1.0, timm 1.0.32 and CUDA 11.8 matrix multiplication against the expected result. Only a timm import deprecation warning. Allow extra startup time for future jobs. No fitting or inference performed. Next step is a separately authorized GPU smoke test.

### Phase 7G · 2026-12-22 · V100 GPU smoke and portability

Status passed. SSH BatchMode and strict host checking succeeded. amgr ls project returned token expiry (15006); previous debug acceptance and current qsub confirmed eligibility despite this. Standard queue departmental limit remains zero. qstat -u showed no existing job, qstat -xf 1200035 confirmed exit 0, qstat -Qf debug showed enabled/started and 30-minute maximum. pbsnodes -aSj showed multiple free Skylake GPUs with at least two free CPUs. lfs quota -u showed 101009568 KiB used against 104857600 KiB soft and 115343360 KiB hard (3.67 GiB soft headroom). Existing interpreter v100env/bin/python resolves through runtime311 and reports Python 3.11.18. 209 fit files and the fixed validation image present. pip check clean, python -m hpc.verify_inputs reproduced Bottle archive 726512129cb3b1f47d4f6cd7c7fc9170db7fc209132249c788fec06029cb5dc3, manifest 0deb0fdd2c889701f70b9be12c8dcdf8914c6fdab8dc81869eec2143af538deb and weight 03b71d65fb2c73bb0de079a1781009f27a782ec481d2f64ab3bde9b1cdec3000 at revision 30f73aceaaa1911830a9795b83ab1908dba18719. No package upgrades or runtime deletion.

Reviewed git diff 8f754c1 HEAD. Evaluation/calibration changes are independent of fitting; synchronized the current training and inference entry points, manifest loader, split helpers, config, verification and HPC scripts, locks and frozen manifests using git archive at b6841ced433349d800f25e7e98de68059df106a6. No uncommitted source changes. Updated scripts/train.py to measure the original projection with CUDA synchronization and save GPU raw prediction using the strict-reloaded smoke model. hpc/job.sh caps threads at two, uses unbuffered Python and avoids separate GPU verification/prediction imports for smoke. CUDA feature device checks and the actual fit enforce CUDA use. scp, sha256sum -c, tar -xf and per-file SHA-256 comparison of archive entries against extracted files all passed. tar -d initially reported ownership/mode differences due to private extraction; individual file contents matched. Updated remote COMMIT only after successful content verification. bash -n and remote input verification passed. Preserved data and environments. HF_HUB_OFFLINE=1 .venv/Scripts/python.exe -m unittest discover -s tests -v passed all 18 tests with no skips. The previous regression run skipped test_frozen_features because HF_HUB_OFFLINE was not set; this run enabled the cached-backbone check.

After explicit authorization, submitted one qsub -P (approved project) -q debug -N dvsmoke -l select=1:ncpus=2:ngpus=1:mem=8gb:centos=skylake -l walltime=00:15:00 -l software=PYTHON -v STAGE=smoke,DV_RUNTIME=v100env -j oe hpc/job.sh. Job 1200048 queued and started 00:32:35 IST, zero seconds at scheduler timestamp resolution. Finished after 92 s, exit 0, PBS host memory 1596648 KB and CPU time 48 s. Actual Tesla V100-PCIE-32GB, driver 550.90.07, glibc 2.17, Python 3.11.18, torch 2.6.0+cu118, torchvision 0.21.0+cu118, CUDA 11.8, Anomalib 2.1.0, timm 1.0.32, NumPy 2.2.6 and Pillow 11.3.0. GPU released.

Eight fit IDs exactly match CPU smoke metadata: bottle/train/good/163, 028, 006, 189, 070, 062, 057, 035 (same prefix). Batch 1, seed 42, workers 0, threads 2, float32, 224 square, layers 2/3, WideResNet-50-2, ratio 0.10, nine neighbors. First features [1,512,28,28] and [1,1024,14,14]. Embedding [6272,1536], projection [6272,215], finite bank [627,1536] on cuda:0 with 3852288 bytes. Setup 4.809 s, collection (including I/O) 15.608 s, projection 0.316 s, selection/gather 1.042 s, coreset total 1.358 s, total fit 21.775 s. CUDA synchronization brackets operations. Peak allocated and reserved during fitting 171344896 and 205520896 bytes (163.41 and 196 MiB). Artifact 103554266 bytes, SHA-256 6f5dd600e15ccdce064722d642a5caefcf106bde5395d1200e020e23272171e2. GPU strict reload reproduced raw score and all map values with zero difference. Raw map finite, [1,1,224,224].

Remote sha256sum -c SHA256SUMS passed for model, metadata, lock, map and predictions. Retrieved with scp to artifacts/phase7g-retrieved/smoke and PBS log to its parent. Get-FileHash SHA256 validated all five files before load. Local HF_HUB_OFFLINE=1 python -m scripts.predict artifacts/phase7g-retrieved/smoke/model.pt --device cpu --image data/mvtec_ad/bottle/test/broken_large/004.png --output artifacts/phase7g-retrieved/cpu followed by python -m hpc.compare artifacts/phase7g-retrieved/smoke/gpu artifacts/phase7g-retrieved/cpu both passed. GPU score 71.70474243164062, CPU score 71.70475769042969, delta 1.52587890625e-05. Map max delta 0.0002689361572265625, mean 3.4717533708317205e-05. Existing atol 0.001 covers near-zero float32 backend variation and rtol 0.0001 scales with raw magnitude. Observed differences within both tolerances, consistent with backend numerical differences on the same strictly loaded, hash-verified artifact. Independent CPU and GPU fits were not compared for numerical identity. GPU and CPU single forward times 8.560 and 180.876 ms respectively; no repeated latency benchmark. No held-out image access.

Full baseline proposal (pending authorization): BTL-PC-BASE-001 with verified V100 runtime and source b6841ce, all 209 normal images, manifest and weights above, unchanged model and seed, batch 8, one V100 32 GB, two CPUs, 12 GB host memory, 30-minute debug walltime (queue maximum) and STAGE=baseline,DV_RUNTIME=v100env. Expected [163856,1536] full, [163856,296] projected and [16385,1536] bank. Full raw allocation ~960 MiB, projected ~185 MiB, bank ~96 MiB and temporary projected-size tensors; model and batch-8 activations add overhead. V100 capacity is ample relative to these estimates, and 12 GB host RAM allows headroom over observed 1.52 GiB PBS smoke usage and CPU diagnostic peaks (up to 1093.78 MiB for 64 images); these are not full GPU peak measurements. CPU diagnostic establishes approximately N × D × K selection work, not GPU time. For planning only, scaling 1.042 s GPU smoke selection by the work ratio (~941) gives ~981 s, with major uncertainty from kernel overhead, cache and bandwidth. Linear batch-1 collection would be ~408 s; batch 8 changes throughput and actual runtime is unknown. Smoke PBS overhead outside fitting ~70 s, earlier environment check took 271 s, and baseline has another prediction import. A 30-minute request allows substantial overhead but may time out; if it does, inspect artifacts and actual timings before seeking a longer authorized queue. No automatic retry or baseline launch. Threshold protocol confirmed: independent image/pixel maximum validation F1 with lowest tied threshold and equality included. No operational thresholds selected.

### Phase 7H and 8B · 2026-12-22 · Full Bottle baseline

Preflight: strict SSH checks succeeded, qstat -u found no active jobs and qstat -xf 1200048 confirmed exit 0. qstat -Qf debug showed enabled/started, 30-minute maximum, and pbsnodes -aSj showed compatible free V100 resources. lfs quota -u reported 101111044 KiB used against 104857600 KiB soft (3.57 GiB remaining); expected full artifact ~200 MB plus small logs and predictions. Verified v100env Python 3.11.18, preserved runtime311, pip check clean. Remote COMMIT b6841ced433349d800f25e7e98de68059df106a6 and per-file archive SHA-256 matched. python -m hpc.verify_inputs verified Bottle archive 726512129cb3b1f47d4f6cd7c7fc9170db7fc209132249c788fec06029cb5dc3, manifest 0deb0fdd2c889701f70b9be12c8dcdf8914c6fdab8dc81869eec2143af538deb and pretrained weight 03b71d65fb2c73bb0de079a1781009f27a782ec481d2f64ab3bde9b1cdec3000 at revision 30f73aceaaa1911830a9795b83ab1908dba18719. Counted 209 fitting PNGs.

Explicit authorization for qsub -P (approved project) -q debug -N dvbase -l select=1:ncpus=2:ngpus=1:mem=12gb:centos=skylake -l walltime=00:30:00 -l software=PYTHON -v STAGE=baseline,DV_RUNTIME=v100env -j oe hpc/job.sh. First attempt 1200056 queued 00:42:58, started 00:42:59 IST, exit 1 after 6 s. V100 and pip check passed; compute Bash reported flags[@]: unbound variable under nounset for the empty baseline array. No fitting output directory created. Replaced array expansion with positional arguments (set -- for baseline, set -- --smoke for smoke). Committed launcher 88dfaa77e9fc1e5f128573e1bddcdd2216360519. Transferred only a launcher archive and verified transfer SHA-256, individual launcher hash c28e16414f6520414ab762c6a73f59f369bd123926cddcb311b25d94a22e106f, bash -n and empty-argument expansion on login Bash. Model source remained b6841ce; launcher-only recovery recorded separately. No model or runtime change.

After separate explicit authorization, submitted replacement 1200061 with identical resources and settings. Queue 00:45:17, start 00:45:18 IST, one-second queue wait, walltime 162 s, exit 0, CPU time 116 s, PBS host memory 1116932 KB. V100-PCIE-32GB, driver 550.90.07, glibc 2.17, Python 3.11.18, CUDA 11.8, torch 2.6.0+cu118, torchvision 0.21.0+cu118, Anomalib 2.1.0, timm 1.0.32, numpy 2.2.6, pillow 11.3.0. GPU released. All 209 normal Bottle IDs listed in metadata in manifest order, batch 8, seed 42, threads 2, workers 0, float32, WideResNet-50-2, layer2/3, 224 square, ratio 0.10, nine support neighbours. Actual embedding [163856,1536], projected [163856,296], finite sampled bank [16385,1536] on cuda:0, 100669440 bytes. Synchronized setup 2.503 s, collection 14.130 s, projection 0.147 s, selection 22.190 s, combined coreset 22.337 s, total fit 38.971 s. CUDA peak allocated 1705401856 bytes, reserved 1872756736 bytes. Fit much faster than smoke extrapolation. Actual timings supersede that estimate. Model artifact 200371418 bytes, SHA-256 63fe2ece4f482973f99f48fe1caf274d02ec48b645f2f78fc2531191652e8371. GPU strict reload and fixed validation probe generated finite [1,1,224,224] raw map and score 66.50045776367188. A single GPU forward took 1030.772 ms, including cold-start effects; no repeated GPU latency benchmark in the frozen source. Remote sha256sum -c passed all five payloads.

Portability and evaluation: scp retrieved full artifact, metadata, runtime lock, SHA256SUMS, GPU prediction and both PBS logs into artifacts/phase7h-retrieved/. Get-FileHash verified all five files before loading. Confirmed metadata smoke=false, device cuda:0, all 209 fit IDs exactly match manifest order, first features [8,512,28,28] and [8,1024,14,14], expected embedding/projected/bank geometry. Local CPU reload via HF_HUB_OFFLINE=1 python -m scripts.predict artifacts/phase7h-retrieved/full/model.pt --device cpu --image data/mvtec_ad/bottle/test/broken_large/004.png --output artifacts/phase7h-retrieved/cpu then python -m hpc.compare artifacts/phase7h-retrieved/full/gpu artifacts/phase7h-retrieved/cpu passed. CPU score 66.5005874633789, GPU 66.50045776367188, abs delta 0.00012969970703125. Maximum map difference 0.0012590885162353516 and mean 0.00013938658230472356 passed existing combined atol 0.001 and rtol 0.0001 (relative allowance matters for the maximum). SHA-256 matched before load and strict reload checks finite float32 bank, consistent with backend numerical variation. Local available RAM ~3378 MiB and disk ~157 GiB before inference.

Extended local evaluator to assert full Bottle identity, exact validation composition and bank geometry, use four CPU threads, retain calibration metrics, add overlay column and save decisions/masks on calibration round-trip. Backward-compatible optional validation_metrics field in v1 calibration schema and loader. Added scripts/benchmark_inference.py with five warmups, repeated batch-1 measurements and per-sample timings. Initial synthetic test failed because one-part fixture IDs were indexed as two-part paths; fixed via joining the last two path components. HF_HUB_OFFLINE=1 python -m unittest discover -s tests -v passed all 18 tests with no skips after repairs.

Ran HF_HUB_OFFLINE=1 python -m scripts.evaluate artifacts/phase7h-retrieved/full/model.pt --model-sha256 63fe2ece4f482973f99f48fe1caf274d02ec48b645f2f78fc2531191652e8371 --experiment-id BTL-PC-BASE-001 --split validation --output artifacts/evaluation/BTL-PC-BASE-001. Confirmed exactly 21 frozen validation IDs in manifest order (5 good, 5 broken_large, 6 broken_small, 5 contamination), finite scores/maps and binary masks matching [21,224,224]. Pooled 1053696 pixels, 47574 positive. Raw normal scores 22.097944259643555–27.523778915405273; defective 43.88007736206055–76.877197265625. Separate thresholds selected from all unique raw candidates by maximum F1 with lowest tied threshold and equality positive. Image threshold 43.88007736206055, 21 candidates, one maximum. Pixel threshold 36.457489013671875, 1018316 candidates, one maximum.

| Validation metric | Image | Pixel |
|---|---:|---:|
| AUROC | 1.0 | 0.9838932558011815 |
| AP | 1.0 | 0.6672319903307187 |
| Precision | 1.0 | 0.576637387254613 |
| Recall | 1.0 | 0.8224240131164081 |
| F1 | 1.0 | 0.6779408452168489 |
| Accuracy | 1.0 | 0.9647203747570456 |
| FPR | 0.0 | 0.02855120949546874 |
| FNR | 0.0 | 0.17757598688359189 |
| IoU | 1.0 | 0.5127916120576671 |
| TP | 16 | 39126 |
| TN | 5 | 977396 |
| FP | 0 | 28726 |
| FN | 0 | 8448 |

Saved raw.npz (sample IDs, labels, raw image scores, raw pixel maps and ground-truth masks), decisions.npz (thresholded image and pixel masks), metrics.json and calibration.json containing model/manifest fingerprints, protocol, image geometry, versions, thresholds and metrics. Reloaded Calibration.load with verified hashes and compared all decisions/masks and metrics to original arrays; additionally independently reopened both NPZ files and checked exact manifest membership, finiteness and round-trip equality. Plots curves.png (image/pixel ROC, PR, threshold sweeps), images.png (normal/defect distributions, image confusion matrix), examples.png (normal and all three defect types, raw heatmap, overlay, binary mask and truth). Visually inspected plots. Heatmap color scales are per-image display normalization only; all ranking and threshold metrics use raw scores. Representative broken defects show enlarged masks and contamination localization corresponds to the small affected region. Normal sample colors can appear bright due to per-image display scaling despite an empty thresholded mask.

CPU benchmark HF_HUB_OFFLINE=1 python -m scripts.benchmark_inference with the same model/digest/experiment ID, output artifacts/evaluation/BTL-PC-BASE-001-latency and a repeat in artifacts/evaluation/BTL-PC-BASE-001-latency-repeat. Windows i5-1135G7, Python 3.11.9, torch 2.6.0+cpu, four threads, batch 1, five warmup iterations followed by two full validation cycles (42 measurements). First run forward mean 354.395 ms, median 347.798, population SD 27.335, P95 393.064; end-to-end mean 377.618 ms. Repeated without concurrent independent validation checks (reported benchmark below). Timings include image open, decode, resize and normalization in preprocessing, model computation in forward and raw score/map materialization in end-to-end; plotting and output writes excluded.

| Latency ms | Mean | Median | Population SD | P95 |
|---|---:|---:|---:|---:|
| Preprocess | 23.108 | 22.960 | 2.144 | 27.595 |
| Model forward | 346.526 | 345.693 | 20.699 | 375.668 |
| End-to-end | 369.661 | 368.088 | 21.927 | 403.573 |

All 18 regressions passed with offline weight cache. Full baseline fitting and validation complete. Calibration candidate is validation-derived and final selection pending planned comparisons. No additional GPU benchmark in the fixed baseline source; the cold GPU forward is only a portability diagnostic. No held-out inference, PaDiM, other categories or ablations. Next recommended task is review and authorize the planned model comparison and ablation protocol.

### Phase 10A · 2026-12-22 · PaDiM preparation

Read installed Anomalib 2.1.0 Padim and PadimModel, TimmFeatureExtractor, MultiVariateGaussian, AnomalyMapGenerator and DynamicBufferMixin. Lightning Padim delegates to model.fit and has no optimizer; direct PadimModel avoids orchestration and post-processing. ResNet-18 layer1/2/3 feature shapes [B,64,56,56], [B,128,28,28], [B,256,14,14]. Nearest-neighbour alignment to 56 square, concat 448 channels, random.sample 100 persisted idx values. Existing ManifestDataset performs resize and ImageNet normalization once; direct model consumes already-preprocessed tensors. Timm default resnet18 configuration is timm/resnet18.a1_in1k (ImageNet, matching mean/std). Source https://huggingface.co/timm/resnet18.a1_in1k; installed timm also lists the upstream release URL resnet18_a1_0-d63eafa0.pth. HF and torch cache inspection found no ResNet-18 weights. Requested explicit approval before download. Revision, byte size and SHA-256 pending; verify_weights refuses fitting without all three, checks default offline HF resolution and file digest. No random initialization fallback in fit.

Gaussian fit operates per spatial location on all image observations with unbiased covariance divided by B-1. Adds 0.01 I during covariance formation and another 1e-5 I before batched torch.linalg.inv. Eight images have rank at most seven before regularization; synthetic rank-zero eight-by-100 fixture returned finite expected inverse I/0.01001. Inference uses sqrt of clamped quadratic Mahalanobis distance, bilinear upsampling align_corners=False, GaussianBlur2d sigma 4/kernel 33 and maximum smoothed map for image score. Gaussian mean and inv_covariance dynamic buffers and idx registered buffer persist with strict state_dict. Direct frozen extraction and preallocated embedding collection use installed generate_embedding and model.fit; no gradients. Implemented configs/padim.json, src/padim.py, src/model_io.py, algorithm-aware train/predict/evaluate/benchmark entry points and tests/test_padim.py. Existing PatchCore config and artifacts preserved; default CLI and legacy checkpoint layout remain supported. Full evaluation validates algorithm, fingerprints, inventory and geometry, rejects smoke/test. Verified existing full PatchCore artifact via load_model_inputs (21 validation rows, [16385,1536] bank) without running evaluation or refitting.

Memory estimates for float32: smoke embedding 10035200 bytes (~9.57 MiB), full 209-image embedding 262169600 bytes (~250 MiB); covariance, stabilized covariance and inverse each 125440000 bytes (~119.63 MiB), mean 1254400 bytes (~1.20 MiB). Inversion may allocate additional LU/workspace, plus model/features/runtime. Several hundred MiB of statistical tensors alone. Estimated full GPU tensor working set below a few GiB with batch 8, not measured. Windows available RAM initially 5519 MiB and later 5680 MiB via GlobalMemoryStatusEx. Smoke startup guard 3500 MiB available; actual peak working set planned via Windows GetProcessMemoryInfo. Expected artifact around 130–150 MB, weight ~47 MB, under 0.5 GiB scratch including source, hashes and outputs. Proposed future debug V100 32 GB, two CPUs, 12 GB host memory, 30-minute limit, batch 8, v100env. Full estimation requires actual smoke results. No GPU submission. Two authorized read-only SSH attempts failed hostname resolution (hpc hostname does not resolve); latest confirmed prior quota 3.57 GiB soft headroom before full PatchCore artifact, current quota and availability unknown. Transfer proposal: use git archive to transfer only configs/padim.json, src/padim.py, src/model_io.py, src/patchcore.py, scripts/train.py, scripts/predict.py and any required launcher update; include exact verified HF ResNet-18 snapshot and refs/main, checksums, retain existing Bottle data, both runtime directories and all artifacts. Future job selects --algorithm padim, verifies weights offline and preserves full manifest.

Offline regression command HF_HUB_OFFLINE=1 python -m unittest discover -s tests -v returned 23 tests, 22 passes and one expected skip (local PaDiM artifact not yet generated); deterministic dimensions, synthetic regularization, normal-only, split isolation and all 18 preceding tests passed. Full pretrained smoke and five validation raw predictions are gated on approved weight acquisition. No baseline fitting, calibration or held-out inference performed in Phase 10A yet.

Phase 10A infrastructure follow-up · 2026-12-22 12:50 IST. User connected VPN; strict SSH succeeded. qstat -u showed no jobs; prior 1200061 finished exit 0. Debug enabled and started, maximum walltime 30 minutes. pbsnodes -aSj showed free Skylake GPUs with at least two free CPUs. lfs quota reported 101307016 KiB used against 104857600 KiB soft and 115343360 KiB hard (3.39 GiB soft headroom). Both runtime directories present, v100env Python 3.11.18, remote model revision b6841ced433349d800f25e7e98de68059df106a6. Estimated PaDiM transfer and output under 0.5 GiB fits quota. No jobs submitted. Weight download approval still pending.

Phase 10A completion · 2026-12-22. User authorized ResNet-18 weight download. Hugging Face HfApi.model_info(files_metadata=True) verified timm/resnet18.a1_in1k revision 491b427b45c94c7fb0e78b5474cc919aff584bbf, upstream LFS size 46807446 and SHA-256 80c49dee3da4822c009c5a7fe591e9223c5a2cfcf95a4067ca4dfb5a7b89c612. Downloaded model.safetensors via hf_hub_download with exact revision, checked size and SHA-256, verified default HF lookup resolves same snapshot. Pinned all three in configs/padim.json. Windows HF cache emitted symlink warning (cache remains usable). Available RAM 6403 MiB before smoke. No other package or dataset download.

Ran HF_HUB_OFFLINE=1 python -m scripts.train --algorithm padim --smoke. Initial fit and serialization succeeded, but strict reload map comparison at absolute 1e-6, zero relative, failed with max 3.0517578e-05 and max relative 2.893903e-07 among violations (consistent with float32 rounding; exact kernel cause unverified). Preserved initial artifact in artifacts/padim/bottle/smoke-initial-reload-check. Strengthened restore to check exact value equality of every loaded state tensor, including selected indices and Gaussian buffers, and used atol 1e-5 + rtol 1e-6 for numerical inference reproducibility. Repeated the same eight-image smoke with unchanged algorithm and weights. Exact state equality passed; all maps and scores passed tolerance. Maximum fraction of allowed map error 0.290074. Actual score delta maximum 1.52587890625e-05, map maximum 3.0517578125e-05. No tolerance change to PatchCore.

Actual fit IDs 163, 028, 006, 189, 070, 062, 057, 035 (bottle/train/good/ prefix); exact match with CPU PatchCore smoke. Feature shapes [1,64,56,56], [1,128,28,28], [1,256,14,14]. Embeddings [8,100,56,56], mean [100,3136], covariance and inverse [3136,100,100], finite float32. Selected indices (all 100 saved in metadata.json): 327, 57, 12, 379, 140, 125, 114, 71, 377, 52, 346, 444, 279, 44, 302, 216, 16, 15, 47, 111, 119, 258, 308, 13, 287, 101, 366, 332, 359, 435, 214, 112, 229, 301, 142, 3, 388, 81, 357, 432, 174, 413, 79, 110, 390, 172, 438, 429, 194, 49, 183, 176, 309, 135, 22, 373, 235, 274, 63, 193, 40, 282, 150, 321, 316, 185, 295, 98, 360, 35, 23, 338, 116, 148, 387, 427, 51, 399, 406, 232, 325, 186, 83, 189, 181, 107, 343, 136, 419, 349, 331, 36, 311, 367, 87, 273, 442, 365, 236, 370. Covariance regularization 0.01 plus 0.00001 during inversion. Setup 0.293695 s, feature collection 0.371367 s, Gaussian fit 0.930203 s, total 1.595265 s. Peak Windows process working set including strict reload 1145.05 MiB. Model artifact 137880568 bytes, SHA-256 ceeb218ec381b649c360c2216011da90c74e5c56087ea986dec1c9ba7197c385. Python 3.11.9, torch 2.6.0+cpu, torchvision 0.21.0+cpu, timm 1.0.32, Anomalib 2.1.0, NumPy 2.4.6, Pillow 13.0.0. Config digest e622f3408da409b84843d96574d854064342c03eada311c119d1b29a164776a2.

Ran HF_HUB_OFFLINE=1 python -m scripts.predict --algorithm padim artifacts/padim/bottle/smoke/model.pt --validation --plot. Verified same ordered five validation IDs as PatchCore smoke. Finite [1,1,224,224] raw maps and raw scores: broken_large/004 240.0923309326172, broken_small/003 197.5771942138672, contamination/002 163.18051147460938, good/000 80.8965835571289, good/001 82.23262786865234. Saved map_0.npy–map_4.npy, predictions.json and overview.png under artifacts/padim/bottle/smoke/validation. Visually checked all three defect heatmaps/overlays and two normal examples; colors scale per image for display only. Raw values are diagnostic only; no calibration, ranking or threshold metrics. SHA-256 of PaDiM smoke verified against metadata; original full PatchCore model SHA remained 63fe2ece4f482973f99f48fe1caf274d02ec48b645f2f78fc2531191652e8371. Full offline regression command python -m unittest discover -s tests -v with HF_HUB_OFFLINE=1 passed all 23 tests with no skips.

Full PaDiM proposal for subsequent phase: BTL-PD-BASE-001, 209 normal images, same frozen split, backbone, layers, feature count, precision, seed and weight fingerprint. CUDA batch 8, v100env, one Skylake V100 32 GB, two CPUs, 12 GB host RAM, 30-minute debug walltime. Expected 250 MiB embedding and ~120 MiB each covariance/stabilized/inverse plus LU workspaces, features and runtime. Actual local smoke peak 1.12 GiB including reload and actual Gaussian fit 0.93 s. Full GPU timing unknown; the upper queue limit provides conservative startup and Gaussian fit allowance, without implying CPU-to-GPU scaling. A full model has the same Gaussian geometry, so estimated ~138 MB artifact, 47 MB weight transfer, under 0.5 GiB including source and outputs. Last confirmed 3.39 GiB scratch headroom after VPN restored. Minimal transfer of committed configs/padim.json, src/padim.py, src/model_io.py, src/patchcore.py, scripts/train.py, scripts/predict.py, and a separately verified launcher change selecting --algorithm padim (keep default PatchCore behavior), plus HF snapshot model.safetensors and main revision reference. Verify per-file hashes and remote cached weights with HF_HOME set to existing scratch hf, HF_HUB_OFFLINE=1, python -c 'from src.padim import config, verify_weights; verify_weights(config())'; reuse manifests and data, both runtimes and prior artifacts. Check current quota/queue again prior to authorized submission. No transfer or GPU submission in Phase 10A. Next step review and authorize full PaDiM GPU execution.

### Phase 10B · 2026-12-22 · PaDiM GPU verification and full comparison

First PADUM SSH read-only attempt aborted; retry succeeded. qstat -u showed no active jobs, debug enabled/started with 30-minute limit; free compatible Skylake resources and current quota 101307016 KiB against 104857600 KiB soft (~3.39 GiB headroom). runtime311/v100env preserved, Python 3.11.18, pip check passed. Existing remote COMMIT b6841ce, 209 train/good PNGs. Offline hpc.verify_inputs verified original pretrained PatchCore fingerprint, Bottle archive and frozen CSV. Local HEAD 40c29e8 at entry. Updated PaDiM config to two fitting threads for CUDA and GPU smoke, retain four for local CPU smoke. hpc/job.sh selects DV_ALGORITHM with default patchcore, uses positional arguments and existing strict Bash settings. PaDiM GPU smoke/full run reloaded fixed validation probe inside training process (only fixed validation image staged), writes raw GPU output; avoids repeated import. Local CPU smoke still tests all five images. Tests added GPU smoke config and full thread check, all 23 offline regressions passed and pip check clean. Source commit 8bf8afce227241684b98cdf51b3e5eaae56348ee.

Created git archive of only configs/padim.json, src/padim.py, src/model_io.py, src/patchcore.py, scripts/train.py, scripts/predict.py and hpc/job.sh; appended exact HF ResNet-18 snapshot model.safetensors and main reference plus separate source revision file. Archive 46858240 bytes, SHA-256 22eac860247e25557172177b03d7fe2ff4dbad999836acd64baf4df3376e28e1. scp transferred to existing scratch. sha256sum -c and individual member digests confirmed, then updated COMMIT to 8bf8afc. bash -n and mock actual launcher with dummy Python CLI tested four smoke/baseline × PatchCore/PaDiM combinations and no model execution, including empty baseline positional arguments. First offline import command failed due to Windows SSH removing nested double quotes; retried with quote-neutral Python command, verified Padim/Patchcore imports, train/reload imports, pinned offline weight resolution, exact CUDA smoke config and pip check. Login imports took several minutes of shared filesystem wait. No data/weight/environment deletion or reinstall.

Authorized one smoke qsub -P (approved project) -q debug -N dvpdsmoke -l select=1:ncpus=2:ngpus=1:mem=8gb:centos=skylake -l walltime=00:15:00 -l software=PYTHON -v STAGE=smoke,DV_RUNTIME=v100env,DV_ALGORITHM=padim -j oe hpc/job.sh. Job 1201146 queued 13:16:14, started 13:16:15 IST, exit 0, 100 s walltime, 42 s CPU time, PBS host RAM 1061300 KB. Tesla V100-PCIE-32GB, driver 550.90.07, glibc 2.17, Python 3.11.18, torch 2.6.0+cu118, torchvision 0.21.0+cu118, CUDA 11.8, Anomalib 2.1.0, timm 1.0.32, NumPy 2.2.6, Pillow 11.3.0. Eight IDs and 100 selected indices match local smoke. Feature shapes [1,64,56,56], [1,128,28,28], [1,256,14,14]; embeddings [8,100,56,56], mean [100,3136], inverse covariance [3136,100,100] finite float32 on cuda:0. Setup 4.099 s, collection 15.486 s, Gaussian fitting 4.388 s, total 23.973 s synchronized. Peak allocated 666669056 bytes, reserved 681574400 bytes. Exact reload state checks passed. Fixed GPU reload score delta 1.52587890625e-05, map delta 4.57763671875e-05, max tolerance fraction 0.235625 at atol 1e-5, rtol 1e-6. Artifact 137881912 bytes, SHA-256 5d79283cdcf3f7f0d88e9f0e3262626b146717f04a297be2d64d54d7d57264b0; config SHA-256 8296d97d9a3aecf1b11531f5d0fcfc71a4299ef21fd3bd84fed9d51c36bfd3c4. Remote all five SHA256SUMS passed. Fixed GPU score 240.0922088623047, finite map and single reload forward 4.269 ms (diagnostic only).

Smoke retrieval: scp returned timeout after payload transfer, but all five files matched remote SHA256SUMS locally. PBS log retrieval timed out on follow-up; source scheduler status and job output already captured through SSH. Verified all eight IDs and selected indices against local smoke, strict reload and finite Gaussian tensors on CPU. HF_HUB_OFFLINE=1 python -m scripts.predict --algorithm padim artifacts/phase10b-retrieved/smoke/model.pt --device cpu --image data/mvtec_ad/bottle/test/broken_large/004.png --output artifacts/phase10b-retrieved/smoke-cpu; python -m hpc.compare artifacts/phase10b-retrieved/smoke/gpu artifacts/phase10b-retrieved/smoke-cpu passed. CPU score 240.0921630859375 vs GPU 240.0922088623047; absolute difference 4.57763671875e-05, max map delta 0.0001678466796875, mean 2.7690328352036886e-05, unchanged atol 0.001 and rtol 0.0001. User separately authorized full baseline with 209 images, two CPUs, 12 GB RAM, 30-minute debug walltime and same source, but three read-only SSH checks timed out during preflight. No full job submitted. Requested VPN reconnection. Prepared comparison script, successfully checked existing verified PatchCore validation payload and benchmark without running inference.

Connectivity recovery: user confirmed VPN connected; ssh -vv showed TCP established, remote SSH protocol and KEXINIT exchanged, then timeout waiting for SSH2_MSG_KEX_ECDH_REPLY. Explicit modern secure curve25519-sha256 key exchange restored SSH without changing host keys, credentials or VPN settings. Rechecked qstat (smoke F exit 0, no active jobs), debug enabled and compatible free V100 resources, quota 101533808 KiB used against 104857600 KiB soft (~3.17 GiB headroom), COMMIT unchanged 8bf8afc. Submitted separately authorized full BTL-PD-BASE-001 qsub -P (approved project) -q debug -N dvpdbase -l select=1:ncpus=2:ngpus=1:mem=12gb:centos=skylake -l walltime=00:30:00 -l software=PYTHON -v STAGE=baseline,DV_RUNTIME=v100env,DV_ALGORITHM=padim -j oe hpc/job.sh. Job 1201170 queued and started 13:27:02 IST, actual V100 32 GB, driver 550.90.07, glibc 2.17, Python 3.11.18; pip check clean. No duplicate submissions.

Full PaDiM job 1201170 finished exit 0 in 76 s with zero-second queue wait at scheduler timestamp resolution, 48 s CPU time, PBS RAM 1044264 KB. V100 32 GB, driver 550.90.07, glibc 2.17, Python 3.11.18, torch 2.6.0+cu118, torchvision 0.21.0+cu118, CUDA 11.8, Anomalib 2.1.0, timm 1.0.32, NumPy 2.2.6, Pillow 11.3.0. Source 8bf8afce227241684b98cdf51b3e5eaae56348ee; config SHA-256 5ac6450a5b1a0a3807f06a6c534339f45ee898b7193301c36fbec670cb082b82. Actual [209,100,56,56] embeddings, Gaussian mean [100,3136], covariance/inverse [3136,100,100] finite float32 cuda:0. Setup 0.720870 s, collection 14.333096 s, Gaussian fit 0.697314 s, total 15.751280 s synchronized. CUDA peak allocated 919881728 bytes, reserved 1096810496 bytes. Artifact 137881912 bytes, SHA-256 0b71c589f852018a993cf6177a3892aaed3dbf20820cd33e2adab66c4cd3808f. GPU strict reload exact state tensors, score delta 0, max map delta 1.52587890625e-05, tolerance fraction 0.169217. Fixed GPU score 130.15457153320312, finite map [1,1,224,224], one reload forward 3.322 ms (diagnostic, not benchmark). Source sha256sum -c passed all five. Smoke PBS output also retrieved after restoring secure key exchange. GPU released.

Full retrieval and validation: scp with secure curve25519-sha256 retrieved complete full folder and both PBS logs. Verified all five SHA-256 entries with Get-FileHash before model load, exact 209 fitting IDs in frozen manifest order, same 100 selected indices as local smoke and correct algorithm, float32 CUDA artifact and geometry. HF_HUB_OFFLINE=1 python -m scripts.predict --algorithm padim artifacts/phase10b-retrieved/full/model.pt --device cpu --image data/mvtec_ad/bottle/test/broken_large/004.png --output artifacts/phase10b-retrieved/full-cpu; python -m hpc.compare artifacts/phase10b-retrieved/full/gpu artifacts/phase10b-retrieved/full-cpu. Strict CPU reload equality and finite statistics passed. GPU score 130.15457153320312, CPU 130.15455627441406, score delta 1.52587890625e-05; map max delta 0.00012087821960449219, mean 1.3224987014837097e-05. Both passed unchanged combined atol 0.001 and rtol 0.0001 on the same serialized GPU fit.

HF_HUB_OFFLINE=1 python -m scripts.evaluate artifacts/phase10b-retrieved/full/model.pt --algorithm padim --model-sha256 0b71c589f852018a993cf6177a3892aaed3dbf20820cd33e2adab66c4cd3808f --experiment-id BTL-PD-BASE-001 --split validation --output artifacts/evaluation/BTL-PD-BASE-001. Completed with exact frozen 21 validation IDs and masks, 5 good, 5 broken_large, 6 broken_small, 5 contamination. Pooled 1053696 pixels, 47574 positive. Separate image/pixel F1-max selection, equality positive and lowest tied threshold. Image threshold 42.55886459350586 (21 candidates, one maximum), pixel 29.431642532348633 (1029573 candidates, one maximum). PaDiM raw normal score range 13.791247367858887–26.033946990966797 and defective range 42.55886459350586–242.756103515625. These are PaDiM raw units and do not imply a comparison of magnitudes to PatchCore. Saved raw.npz, decisions.npz, calibration.json and metrics.json; calibration loaded and reproduced all image decisions and masks. Generated curves.png, images.png and examples.png.

| Validation metric | Image | Pixel |
|---|---:|---:|
| AUROC | 1.0 | 0.9800416142533896 |
| AP | 1.0 | 0.5836818018016394 |
| Precision | 1.0 | 0.5032485501840845 |
| Recall | 1.0 | 0.8791987219910035 |
| F1 | 1.0 | 0.6401046767874633 |
| Accuracy | 1.0 | 0.9553628370991254 |
| FPR | 0.0 | 0.04103577896119954 |
| FNR | 0.0 | 0.12080127800899651 |
| IoU | 1.0 | 0.4707014325744702 |
| TP / TN / FP / FN | 16 / 5 / 0 / 0 | 41827 / 964835 / 41287 / 5747 |

CPU benchmark after evaluation completed, no concurrent independent evaluation: HF_HUB_OFFLINE=1 python -m scripts.benchmark_inference artifacts/phase10b-retrieved/full/model.pt --algorithm padim --model-sha256 0b71c589f852018a993cf6177a3892aaed3dbf20820cd33e2adab66c4cd3808f --experiment-id BTL-PD-BASE-001 --output artifacts/evaluation/BTL-PD-BASE-001-latency. Windows CPU, Python 3.11.9, torch 2.6.0+cpu, four threads, batch 1, five warmup passes, two cycles across 21 images, 42 measured predictions, same protocol as recorded PatchCore CPU benchmark. Preprocessing includes open/decode/resize/normalize/device transfer. Forward synchronized where required, end-to-end includes raw output materialization and excludes plot/disk writes.

| Latency ms | Mean | Median | Population SD | P95 |
|---|---:|---:|---:|---:|
| Preprocess | 22.342181 | 22.447300 | 1.413306 | 24.205370 |
| Forward | 58.937264 | 60.011700 | 5.650932 | 65.399325 |
| End-to-end | 81.305329 | 83.498200 | 6.492347 | 88.950990 |

Created scripts/compare_bottle.py and ran it on verified PatchCore and PaDiM full artifacts, validation folders, and latency.json files (PatchCore repeat, PaDiM full). Checks artifact SHA, calibrated model/manifest identities, 21 exact IDs, equal binary truth masks, matching all 209 fit IDs, each independent calibration's saved decision/mask arrays and matching 5/42 CPU timing protocol. Output artifacts/evaluation/bottle-comparison/comparison.csv, comparison.md, metrics.png, resources.png, examples.png, examples.json. Visually reviewed comparison plots. Both detectors had image AUROC/AP/F1 1 on validation, and all five good-image masks empty even when per-image normalized heatmaps display bright regions. Pixel AP PatchCore 0.667232, PaDiM 0.583682; F1 0.677941 vs 0.640105, IoU 0.512792 vs 0.470701. PaDiM recall 0.879199 vs PatchCore 0.822424; false-positive pixels 41287 vs 28726 and false-negative pixels 5747 vs 8448. Per-defect pooled matching masks: broken_large PatchCore FP 9548 FN 1872, PaDiM FP 13623 FN 1818; broken_small 6460/797 vs 11965/1017; contamination 12718/5779 vs 15699/2912. In example broken_large/004 both masks extend beyond the defect, more so PaDiM (FP 2743 vs 1883); broken_small/003 PaDiM broad mask includes surrounding rim and misses part of defect (FP 2983 FN 881 vs 1339/587); contamination/002 PaDiM covers all ground-truth pixels (FN 0 vs 27) but includes a stray spot and extra surrounding area (FP 912 vs 483). Good/000 both empty masks. Display scales per image; comparisons use raw-derived binary masks.

Measured fit 38.971 vs 15.751 s, artifact 191.089 vs 131.494 MiB, CUDA peak allocated 1626.4 vs 877.268 MiB and reserved 1786 vs 1046 MiB, CPU mean forward 346.526 vs 58.937 ms, end-to-end 369.661 vs 81.305 ms (PatchCore then PaDiM). Approximately 5.88x lower measured mean CPU forward latency for PaDiM. Different backbones (WideResNet-50-2 vs ResNet-18), feature grids (28 square vs 56 square) and statistical operations; this is a complete configuration comparison, with single GPU fits and validation-only thresholds. No repeated GPU timing comparison. No claim of generalization or final selection. All 23 offline tests passed and pip check reported no broken requirements. Updated README.md, EXPERIMENTS.md, PROJECT_LOG.md and new comparison script. No held-out evaluation, other category runs or ablations. Stop at Phase 10B.

### Phase 11A · 2026-12-22 · Multi-category PatchCore

Frozen inventories verified: Metal Nut 220 normal fit/30 validation (6 per type), Screw 320 fit/40 validation (10 good, 6 per defect type). Fixed probes metal_nut/test/bent/006 and screw/test/manipulated_front/002 belong to validation. All 30 defective Screw resized masks retain foreground; grayscale RGB channel replication verified before normalization. Existing model fit and preprocessing operations preserved. Added src/categories.py frozen identity and counts, hpc/stage_category.py fit/probe-only archives, category-aware verifier/launcher/prediction/evaluation/benchmark, legacy-compatible optional configuration SHA in calibration and category mismatch checks. Full GPU training saves raw fixed-probe output following strict state equality reload inside the same process. No redundant smoke. Initial 27 tests and pip check passed. Commit bacf98cdfc9f670cf2d728a7410e9e89a36c6478.

Original verified archives Metal Nut SHA-256 86e3c8e163ceb19146ad3ddc408e85cc34ae02e0da430e07a73bac6bbb48532a, Screw 0a27a365a21e472d19b9fb48cb8e4002b49fabe083bff7f4c16fa57d78154f10. hpc.stage_category used exact members from raw archives and compared each selected local image hash. Metal Nut subset 109803520 bytes, SHA ac570dcec87c92e0221df21f6001341c818384f58f91feaa9343168902900caf; Screw subset 131143680 bytes, SHA 85dbf72c9a5dc8f43e936e1e3e793adc6332205e5742539ecce53a3f095fff6b. Source archive SHA b5eabf2f82e0a9295e24bed279eb3626fb420504c9ff6cec1901f0fc803579bb. Initial PADUM strict SSH preflight: debug enabled, V100 resources present, prior job exit 0, 2.68 GiB headroom, v100env Python 3.11.18 and clean pip check, both runtime directories present. Estimated combined subset, extraction, models about 0.94 GB. No held-out images extracted for either new category. User authorized sequential Metal Nut then Screw jobs, 1 GPU, 2 CPUs, 12 GB host, 30-minute debug limit, STAGE=baseline,DV_RUNTIME=v100env,DV_ALGORITHM=patchcore,DV_CATEGORY per run.

SCP/SFTP and direct upload reset repeatedly, including corrupted MAC with one supported cipher. Secure Curve25519 SSH commands worked. A ready-handshake paced binary upload verified source and Metal Nut index, failed after 3908608 bytes of Metal Nut archive; retained partial, no deletion. Auto-approval usage limit blocked a resume until 17:29 IST. User resumed after reset. Authenticated AES-GCM connection with 16 KiB chunks and 1 ms pacing verified partial hash and resumed both complete archives plus index. Remote source member hashes matched. Staged Metal Nut only, preflight caught shadowing of imported digest in the verifier; fixed loop variable and added test_subset_input_hashes. All 28 tests and pip check passed, commit 0b1c0ec24f4b55f220e0c1867aa09785a33d2e4c. Transferred fix archive and verified hashes before applying. Extracted Screw subset, verified all selected image hashes (221 Metal Nut and 321 Screw) and exact membership, frozen manifest SHA 396b561585c2645f5880a2491d2835032142c05afb50e410607ccb775ce6e2b6 and 7f3d48496b9c7882e7eb8472b16e80846821d84d716ac2f8ad6d1a6890776e83, pretrained SHA 03b71d65fb2c73bb0de079a1781009f27a782ec481d2f64ab3bde9b1cdec3000. Both input verifiers and pip check passed; COMMIT updated 0b1c0ec, bash -n passed, quota 102140360 KiB against 104857600 KiB soft. Preserved Bottle data, prior runs and environments. Submitted Metal Nut job 1201783 at 18:05:16 IST, started 18:05:17. Actual V100 32 GB driver 550.90.07, glibc 2.17, Python 3.11.18.

Metal Nut 1201783 exit 0, source all five hashes passed before Screw submitted. Screw 1201791 queued 18:11:45 and started 18:11:46 IST, exit 0, all five source hashes passed. Metal Nut retrieval interrupted at 133595136 bytes; VPN temporarily lost DNS, user reconnected, SFTP reget resumed Metal Nut and SCP retrieved Screw. Verified every local SHA-256 prior to load. Both strict CPU state reloads and fixed-probe cross-device hpc.compare passed unchanged tolerances. Ran scripts.predict --category metal_nut/screw --device cpu on the frozen respective probes, scripts.evaluate --category with exact source model SHA and experiment ID, scripts.benchmark_inference with same four-thread 5-warmup/2-cycle protocol (60 and 80 measured predictions) sequentially after the transfers and evaluation. Calibration includes optional explicit config SHA-256 and category checks; validated all decisions/masks on reload. User requested token conservation; no duplicate jobs. Measured full results and exact metadata below.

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

All 28 offline regression tests passed (HF_HUB_OFFLINE=1 python -m unittest discover -s tests); pip check clean. Reusable scripts.compare_categories verifies all three model/calibration/manifest/config/benchmark identities, creates CSV/JSON/Markdown, metrics/resources and qualitative best/worst/normal plots. No held-out inference. Next task review planned ablations.

### Phase 11B ? 2026-12-22 ? Metal Nut and Screw PaDiM

Reused v100env, runtime311, exact staged data subsets, ResNet-18 weights, frozen category manifests and category-aware launcher. PADUM strict Curve25519/AES-GCM SSH preflight: prior Screw job exit 0, no active jobs, debug enabled and 30-minute limit, compatible V100 resources, quota 102589688 KiB of 104857600 soft (~2.16 GiB), pinned weight SHA matched, pip check clean. Changed only category experiment routing/fit inventory validation, GPU fixed category probe and evaluation geometry; no scientific changes. 28 tests passed, source commit 76696fcb0776d7d0a7253d586bb171c33ed50110. git archive transferred src/padim.py and scripts/train.py only plus commit/hash, verified archive and individual files and updated COMMIT. User explicitly authorized both sequential submissions, Metal Nut 1201830 queued 18:36:21 started 18:36:22; exit 0 and all five source hashes passed before Screw 1201831 queued 18:38:25 started 18:38:26. Both category data verifiers ran before fit. No environment changes or data retransfer. Retrieved model, metadata, runtime lock, GPU raw prediction and logs via scp, checked every source SHA before load, exact fit IDs and category/algorithm. Ran scripts.predict --algorithm padim --category on fixed validation probe, hpc.compare --category, scripts.evaluate --algorithm padim --category and matching experiment/hash, scripts.benchmark_inference --algorithm padim --category (two validation cycles, 60/80 measured), then scripts.compare_six --output artifacts/evaluation/six-model-comparison. Both benchmarks ran sequentially without concurrent evaluation. Saved raw arrays, calibration, masks and plots; identical validation pair IDs and truth masks rechecked by six-model aggregator, configuration and calibration fingerprints verified. Results below.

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

Final HF_HUB_OFFLINE=1 python -m unittest discover -s tests: all 28 passed; pip check clean. No submissions failed, no held-out inference, tuning or ablation. Stop at Phase 11B.

### Phase 12 - 2026-12-22 - Bottle coreset ablation
Reused verified v100env/runtime311, Bottle dataset, pinned weights and frozen manifests. PADUM preflight no active jobs, debug enabled/30-minute max, compatible V100, clean pip check, quota 102859544 KiB of 104857600 soft (~1.91 GiB). Estimated three new artifacts ~562 MB. Added explicit frozen ratio/experiment identities, distinct default output directories, model/config/calibration bindings and baseline guard. All 29 tests passed before GPU execution. Source d57b018d6dcbcb90ae32d1e2a809907c80ea7f2e committed, only src/patchcore.py/scripts/train.py/hpc/job.sh transferred with archive and individual hash verification. User consolidated authorization for all three sequential jobs. Each prior job exit 0 and five source hashes passed before next. Strict secure SSH preserved, no environment reinstall/data transfers. 20% retrieval interrupted at 120455168 bytes and resumed via SFTP reget, verified all local SHA before load. CPU portability, all 21 validation images and independent thresholds verified per ablation. CPU benchmarks ran sequentially after all transfers. Existing 10% reference reused without fitting.
Ran evaluate-ablation.ps1 (scripts.predict, hpc.compare, scripts.evaluate with category, experiment and source model hash), scripts.benchmark_inference (four threads, 5 warmups/42 measurements), scripts.compare_coresets --output artifacts/evaluation/bottle-coreset-comparison. Report checks matching 209 fit/21 validation IDs, truth masks and artifact/calibration/config fingerprints. Saves CSV/JSON/Markdown plus metrics, latency, memory and identical-example localization plots. All raw maps/scores/masks/calibrations retained. Final offline suite all 29 passed; pip check clean. No extra experiments.

## BTL-PC-ABL-001 - Completed

Ratio 0.01, all 209 normal Bottle and 21 frozen validation images. Source d57b018d6dcbcb90ae32d1e2a809907c80ea7f2e, config 9ca63abdf1e014edfcabbad1b10bc9c3ef09b64bc3cc862f0b0fcc5f6a203fbc, manifest 0deb0fdd2c889701f70b9be12c8dcdf8914c6fdab8dc81869eec2143af538deb, weights 30f73aceaaa1911830a9795b83ab1908dba18719 / 03b71d65fb2c73bb0de079a1781009f27a782ec481d2f64ab3bde9b1cdec3000. All other scientific settings identical to Bottle baseline.
PBS 1201896, wait 1 s, wall 80 s, CPU 59 s, host memory 1497184 KB, exit 0. V100 32 GB driver 550.90.07, CUDA 11.8, Python 3.11.18, versions {'torch': '2.6.0+cu118', 'torchvision': '0.21.0+cu118', 'timm': '1.0.32', 'anomalib': '2.1.0', 'numpy': '2.2.6', 'pillow': '11.3.0'}. Request 1 GPU, 2 CPUs, 12 GB, debug 30 min. Embeddings [163856, 1536], projection [163856, 296], bank [1638, 1536], 10063872 bytes. Timings setup/collection/projection/sampling/total seconds 2.516994/16.036998/0.144302/2.405006/21.103300. GPU allocated/reserved 1705401856/1872756736 bytes. Artifact 109765914 bytes SHA 180db0e985becfedb8c1d3b360c4ae8b51b558d47cf61cfa9a11769de39c55aa.
All five source/local hashes and strict exact state reload passed. Portability fixed broken_large/004 score delta 0.0, map max 0.0001544952392578125, mean 2.3775777663104236e-05; unchanged atol .001 + rtol .0001 passed. Independent maximum-F1 thresholds image 44.40379333496094, pixel 38.147071838378906; equality positive, lowest tied cutoff. Calibration reload reproduced every decision/mask.

| Metric | Image | Pixel |
|---|---:|---:|
| auroc | 1 | 0.9836248 |
| average_precision | 1 | 0.6617342 |
| precision | 1 | 0.5731382 |
| recall | 1 | 0.8164333 |
| f1 | 1 | 0.6734869 |
| iou | 1 | 0.5077122 |
| accuracy | 1 | 0.9642582 |
| fpr | 0 | 0.02875198 |
| fnr | 0 | 0.1835667 |
| tp | 16 | 38841 |
| tn | 5 | 977194 |
| fp | 0 | 28928 |
| fn | 0 | 8733 |

CPU four threads, batch 1, 5 warmups and 42 measurements, sequential benchmarks.

| Latency ms | Mean | Median | Population SD | P95 |
|---|---:|---:|---:|---:|
| preprocess_ms | 22.176 | 22.122 | 1.765 | 24.192 |
| forward_ms | 140.716 | 141.325 | 11.110 | 156.961 |
| end_to_end_ms | 162.917 | 163.582 | 11.716 | 181.236 |

Model/logs artifacts/phase12-retrieved/BTL-PC-ABL-001/, validation artifacts/evaluation/BTL-PC-ABL-001/ and latency artifacts/evaluation/BTL-PC-ABL-001-latency/.

## BTL-PC-ABL-005 - Completed

Ratio 0.05, all 209 normal Bottle and 21 frozen validation images. Source d57b018d6dcbcb90ae32d1e2a809907c80ea7f2e, config c8b3b95b96fa3f0c3e68ad0066756ff51468fa3f9e4fa3e084e3f17b365ab9c9, manifest 0deb0fdd2c889701f70b9be12c8dcdf8914c6fdab8dc81869eec2143af538deb, weights 30f73aceaaa1911830a9795b83ab1908dba18719 / 03b71d65fb2c73bb0de079a1781009f27a782ec481d2f64ab3bde9b1cdec3000. All other scientific settings identical to Bottle baseline.
PBS 1201900, wait 1 s, wall 84 s, CPU 67 s, host memory 1088880 KB, exit 0. V100 32 GB driver 550.90.07, CUDA 11.8, Python 3.11.18, versions {'torch': '2.6.0+cu118', 'torchvision': '0.21.0+cu118', 'timm': '1.0.32', 'anomalib': '2.1.0', 'numpy': '2.2.6', 'pillow': '11.3.0'}. Request 1 GPU, 2 CPUs, 12 GB, debug 30 min. Embeddings [163856, 1536], projection [163856, 296], bank [8192, 1536], 50331648 bytes. Timings setup/collection/projection/sampling/total seconds 2.506541/8.801425/0.143995/11.399933/22.851894. GPU allocated/reserved 1705401856/1872756736 bytes. Artifact 150033690 bytes SHA 020eaf34a6b11cf2a57ae6fcb6d23e0996c900e3ffaa07b971c5c6fd208b2696.
All five source/local hashes and strict exact state reload passed. Portability fixed broken_large/004 score delta 0.00012969970703125, map max 0.0012590885162353516, mean 0.000125511345686391; unchanged atol .001 + rtol .0001 passed. Independent maximum-F1 thresholds image 43.88276672363281, pixel 36.674522399902344; equality positive, lowest tied cutoff. Calibration reload reproduced every decision/mask.

| Metric | Image | Pixel |
|---|---:|---:|
| auroc | 1 | 0.9838337 |
| average_precision | 1 | 0.6658853 |
| precision | 1 | 0.5728055 |
| recall | 1 | 0.8269643 |
| f1 | 1 | 0.6768109 |
| iou | 1 | 0.5114997 |
| accuracy | 1 | 0.9643417 |
| fpr | 0 | 0.02916247 |
| fnr | 0 | 0.1730357 |
| tp | 16 | 39342 |
| tn | 5 | 976781 |
| fp | 0 | 29341 |
| fn | 0 | 8232 |

CPU four threads, batch 1, 5 warmups and 42 measurements, sequential benchmarks.

| Latency ms | Mean | Median | Population SD | P95 |
|---|---:|---:|---:|---:|
| preprocess_ms | 22.982 | 23.129 | 2.064 | 26.580 |
| forward_ms | 230.164 | 230.908 | 17.378 | 262.083 |
| end_to_end_ms | 253.173 | 253.327 | 18.501 | 288.052 |

Model/logs artifacts/phase12-retrieved/BTL-PC-ABL-005/, validation artifacts/evaluation/BTL-PC-ABL-005/ and latency artifacts/evaluation/BTL-PC-ABL-005-latency/.

## BTL-PC-ABL-020 - Completed

Ratio 0.2, all 209 normal Bottle and 21 frozen validation images. Source d57b018d6dcbcb90ae32d1e2a809907c80ea7f2e, config 2f87813b5a83efd38c092ea834edf8c5fa22c82133c39d2d14e52390fbf8d6fc, manifest 0deb0fdd2c889701f70b9be12c8dcdf8914c6fdab8dc81869eec2143af538deb, weights 30f73aceaaa1911830a9795b83ab1908dba18719 / 03b71d65fb2c73bb0de079a1781009f27a782ec481d2f64ab3bde9b1cdec3000. All other scientific settings identical to Bottle baseline.
PBS 1201901, wait 1 s, wall 117 s, CPU 103 s, host memory 1090652 KB, exit 0. V100 32 GB driver 550.90.07, CUDA 11.8, Python 3.11.18, versions {'torch': '2.6.0+cu118', 'torchvision': '0.21.0+cu118', 'timm': '1.0.32', 'anomalib': '2.1.0', 'numpy': '2.2.6', 'pillow': '11.3.0'}. Request 1 GPU, 2 CPUs, 12 GB, debug 30 min. Embeddings [163856, 1536], projection [163856, 296], bank [32771, 1536], 201345024 bytes. Timings setup/collection/projection/sampling/total seconds 2.504365/8.789042/0.149333/45.346583/56.789324. GPU allocated/reserved 1705401856/2076180480 bytes. Artifact 301047066 bytes SHA f96303193b0cb6d424c71980ef8f7554b13def93cfa4213234d3bf4574a0fefd.
All five source/local hashes and strict exact state reload passed. Portability fixed broken_large/004 score delta 0.00012969970703125, map max 0.0012657642364501953, mean 0.00014681697939522564; unchanged atol .001 + rtol .0001 passed. Independent maximum-F1 thresholds image 43.374061584472656, pixel 36.27362823486328; equality positive, lowest tied cutoff. Calibration reload reproduced every decision/mask.

| Metric | Image | Pixel |
|---|---:|---:|
| auroc | 1 | 0.9838371 |
| average_precision | 1 | 0.6674636 |
| precision | 1 | 0.5783131 |
| recall | 1 | 0.8190398 |
| f1 | 1 | 0.677941 |
| iou | 1 | 0.5127918 |
| accuracy | 1 | 0.9648656 |
| fpr | 0 | 0.02823912 |
| fnr | 0 | 0.1809602 |
| tp | 16 | 38965 |
| tn | 5 | 977710 |
| fp | 0 | 28412 |
| fn | 0 | 8609 |

CPU four threads, batch 1, 5 warmups and 42 measurements, sequential benchmarks.

| Latency ms | Mean | Median | Population SD | P95 |
|---|---:|---:|---:|---:|
| preprocess_ms | 26.025 | 26.180 | 2.139 | 28.791 |
| forward_ms | 600.119 | 598.886 | 27.766 | 637.382 |
| end_to_end_ms | 626.171 | 626.183 | 28.752 | 665.386 |

Model/logs artifacts/phase12-retrieved/BTL-PC-ABL-020/, validation artifacts/evaluation/BTL-PC-ABL-020/ and latency artifacts/evaluation/BTL-PC-ABL-020-latency/.

# Bottle coreset ablation

Same 209 fitting and 21 validation IDs; independent maximum-F1 thresholds.

| Coreset | Image AUROC | Image AP | Image F1 | Pixel AUROC | Pixel AP | Pixel F1 | Pixel IoU | Fit s | CPU forward ms | Bank MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1% | 1 | 1 | 1 | 0.9836 | 0.6617 | 0.6735 | 0.5077 | 21.1 | 140.7 | 9.60 |
| 5% | 1 | 1 | 1 | 0.9838 | 0.6659 | 0.6768 | 0.5115 | 22.85 | 230.2 | 48.00 |
| 10% | 1 | 1 | 1 | 0.9839 | 0.6672 | 0.6779 | 0.5128 | 38.97 | 346.5 | 96.01 |
| 20% | 1 | 1 | 1 | 0.9838 | 0.6675 | 0.6779 | 0.5128 | 56.79 | 600.1 | 192.02 |

Validation recommendation: review 1% as the Bottle efficiency candidate. All ratios have image AUROC/AP/F1 1.0. Pixel F1 differs by less than .0045 between 1% and 10%, while 1% uses ~10x less bank storage and 2.46x faster measured CPU forward. 5% provides a middle point. 20% marginally increases AP but does not consistently improve F1 versus 10%, with substantially greater latency/storage. Single seeded fits and 21 validation images limit conclusions. Final selection and final protocol remain open.

## Finalization

Finalization - held-out evaluation completed after validation-only freeze commit 4bebc6e. Frozen Bottle 1% PatchCore, Metal Nut and Screw 10% PatchCore selection and all seven model/configuration/calibration hashes and thresholds recorded before test image access. Evaluated six baselines plus selected Bottle 1% using scripts.final_evaluate with existing strict identity validators and explicit ManifestDataset allow_test=True. No fitting, threshold selection or recalibration. Counts 62/85/120 as frozen manifests. Raw scores/maps, decisions, masks, full metrics and every defect-type representative saved per model under artifacts/final-test. Independently reopened all seven outputs and verified calibration hash unchanged, exact test IDs and decision/mask equality. Original plot helper default Validation caption was changed via optional split_label; all final examples regenerated from saved arrays with Held-out test caption. Complete safe metrics and frozen selection in summaries/. README rewritten for final overview/architecture/setup/reproduction/results/limitations. Gradio and formal report deferred.

| Model | Test n | Image AUROC | Image AP | Image F1 | Pixel AUROC | Pixel AP | Pixel F1 | Pixel IoU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BTL-PC-BASE-001 | 62 | 1.0000 | 1.0000 | 0.9556 | 0.9838 | 0.7686 | 0.7194 | 0.5618 |
| BTL-PD-BASE-001 | 62 | 1.0000 | 1.0000 | 0.9783 | 0.9782 | 0.6656 | 0.6807 | 0.5160 |
| MNT-PC-BASE-001 | 85 | 0.9991 | 0.9998 | 0.9778 | 0.9867 | 0.8779 | 0.8272 | 0.7054 |
| SCR-PC-BASE-001 | 120 | 0.9616 | 0.9832 | 0.9545 | 0.9860 | 0.2595 | 0.2958 | 0.1736 |
| MNT-PD-BASE-001 | 85 | 0.9547 | 0.9897 | 0.9371 | 0.9503 | 0.5999 | 0.6776 | 0.5124 |
| SCR-PD-BASE-001 | 120 | 0.8177 | 0.9305 | 0.8744 | 0.9756 | 0.1183 | 0.2111 | 0.1180 |
| BTL-PC-ABL-001 | 62 | 1.0000 | 1.0000 | 0.9670 | 0.9835 | 0.7628 | 0.7165 | 0.5582 |

Final checks: 29 offline regression tests passed and pip check clean. Repository audit covered all 61 tracked files and 10 staged final files, with no oversized artifacts, forbidden data/checkpoint/environment paths, credentials or private host/user patterns found. Strict model/manifest/calibration binding remains enforced. Git remote configuration is empty, so push awaits a repository URL and explicit approval. No publication performed. GitHub-ready lightweight results are in summaries/.
