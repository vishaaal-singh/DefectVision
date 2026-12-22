"""Fit from the frozen train/good manifest only."""
import argparse
import hashlib
import json
import os
import platform
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from src.patchcore import CONFIG, config, fit, infer, partition, reload_model, sync
from src import padim
from src.model_io import reload_model as reload_algorithm
from src.categories import SPECS, probe_row


def timed_gpu_fit(cfg):
    from anomalib.models.components.sampling.k_center_greedy import SparseRandomProjection

    timing = {}
    original_fit = SparseRandomProjection.fit
    original_transform = SparseRandomProjection.transform

    def start_projection(self, embedding):
        sync(cfg["device"])
        timing["start"] = perf_counter()
        return original_fit(self, embedding)

    def transform(self, embedding):
        projected = original_transform(self, embedding)
        sync(cfg["device"])
        timing["seconds"] = perf_counter() - timing["start"]
        timing["shape"] = list(projected.shape)
        return projected

    with patch.object(SparseRandomProjection, "fit", start_projection), \
         patch.object(SparseRandomProjection, "transform", transform):
        model, meta = fit(cfg)
    meta.update(projected=timing["shape"], projection_s=timing["seconds"],
                sampling_s=meta["coreset_s"] - timing["seconds"])
    return model, meta


def full_cpu(cfg):
    from anomalib.models.components.sampling.k_center_greedy import SparseRandomProjection
    from hpc.verify_inputs import REVISION, verify

    verify()
    data, fingerprint = partition(cfg, "fit")
    ids = [r["sample_id"] for r in data.rows]
    if len(ids) != 209 or len(set(ids)) != 209:
        raise ValueError("Expected all 209 normal Bottle images")
    timing = {}
    original_fit = SparseRandomProjection.fit
    original_transform = SparseRandomProjection.transform

    def start_projection(self, embedding):
        timing["start"] = perf_counter()
        return original_fit(self, embedding)

    def transform(self, embedding):
        projected = original_transform(self, embedding)
        timing["seconds"] = perf_counter() - timing["start"]
        timing["shape"] = list(projected.shape)
        return projected

    with patch.object(SparseRandomProjection, "fit", start_projection), \
         patch.object(SparseRandomProjection, "transform", transform):
        model, meta = fit(cfg)
    if (meta["fit_ids"] != ids or meta["manifest_sha256"] != fingerprint
            or meta["embeddings"] != [163856, 1536] or timing["shape"] != [163856, 296]
            or meta["bank"] != [16385, 1536] or meta["bank_bytes"] != 100669440
            or model.memory_bank.dtype != torch.float32):
        raise ValueError("Unexpected CPU baseline geometry or inventory")
    meta.update(experiment_id="BTL-PC-BASE-001", weight_revision=REVISION,
                git_commit=os.environ["DEFECTVISION_COMMIT"], projected=timing["shape"],
                projection_s=timing["seconds"], sampling_s=meta["coreset_s"] - timing["seconds"])
    return model, meta


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--algorithm", choices=["patchcore", "padim"], default="patchcore")
    parser.add_argument("--config")
    parser.add_argument("--experiment-id")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--allow-full-cpu", action="store_true")
    for name in ("category", "device", "root", "manifests", "output"):
        parser.add_argument("--" + name)
    parser.add_argument("--threads", type=int)
    args = vars(parser.parse_args())
    smoke = args.pop("smoke")
    algorithm = args.pop("algorithm")
    path = args.pop("config")
    experiment_id = args.pop("experiment_id")
    if algorithm == "padim":
        if experiment_id is not None:
            parser.error("PaDiM experiment identity is derived from category")
        train_padim(padim.config(path or padim.CONFIG, smoke, **args), smoke)
        return
    cpu = args["allow_full_cpu"]
    if cpu and (os.environ.get("DV_CPU_PARENT") != str(os.getppid()) or os.environ.get("HF_HUB_OFFLINE") != "1"):
        parser.error("Use python -m scripts.cpu_baseline --allow-full-cpu")
    cfg = config(path or CONFIG, smoke, experiment_id=experiment_id, **args)
    out = Path(cfg["output"]) / cfg["category"] / ("smoke" if smoke else "full")
    out.mkdir(parents=True, exist_ok=True)
    artifact = out / "model.pt"
    if artifact.exists():
        raise FileExistsError("Choose a fresh --output directory")
    if cfg["device"] == "cuda":
        from hpc.verify_inputs import REVISION, WEIGHT_HASH, verify

        if os.environ.get("HF_HUB_OFFLINE") != "1":
            raise RuntimeError("Set HF_HUB_OFFLINE=1 to use verified cached weights")
        verify(cfg["category"])
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    if cpu:
        model, meta = full_cpu(cfg)
    elif cfg["device"] == "cuda":
        model, meta = timed_gpu_fit(cfg)
    else:
        model, meta = fit(cfg)
    meta["config_sha256"] = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()
    if cfg["device"] == "cuda":
        torch.cuda.synchronize()
        meta.update(gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda,
                    weight_revision=REVISION, weight_sha256=WEIGHT_HASH, git_commit=os.environ.get("DEFECTVISION_COMMIT"),
                    peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                    peak_reserved_bytes=torch.cuda.max_memory_reserved())
    meta.update(algorithm="PatchCore", config=cfg, python=platform.python_version(),
                versions={p: version(p) for p in ("torch", "torchvision", "timm", "anomalib", "numpy", "pillow")},
                format="torch state_dict with config and memory_bank", smoke=smoke)
    if not smoke:
        meta["experiment_id"] = cfg.get("experiment_id", SPECS[cfg["category"]]["experiment"])
    torch.save(dict(config=cfg, bank=meta["bank"], state=model.state_dict()), artifact)
    meta["artifact_bytes"] = artifact.stat().st_size
    if smoke or cpu or cfg["device"] == "cuda":
        with artifact.open("rb") as stream:
            meta["model_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
        validation, _ = partition(cfg, "validation")
        row = probe_row(cfg["category"], validation.rows)
        with Image.open(validation.root / row["image_path"]) as image:
            score, raw, _ = infer(model, image)
            del model
            restored, embedded = reload_model(artifact, cfg["device"])
            if embedded != cfg or list(restored.memory_bank.shape) != meta["bank"]:
                raise ValueError("Reloaded configuration or bank differs")
            other, other_raw, latency = infer(restored, image)
        meta["reload"] = dict(sample=row["sample_id"], score_delta=abs(score-other),
                              max_map_delta=float(np.abs(raw-other_raw).max()), atol=1e-6, rtol=0)
        np.testing.assert_allclose(score, other, atol=1e-6, rtol=0)
        np.testing.assert_allclose(raw, other_raw, atol=1e-6, rtol=0)
        if cfg["device"] == "cuda":
            gpu = out / "gpu"
            gpu.mkdir(exist_ok=False)
            np.save(gpu / "map_0.npy", other_raw)
            (gpu / "predictions.json").write_text(json.dumps([
                dict(sample_id=row["sample_id"], label=int(row["label"]), defect_type=row["defect_type"],
                     score=other, latency_ms=latency,
                     shape=list(other_raw.shape), finite=True, map_file="map_0.npy")
            ], indent=2))
    (out / "metadata.json").write_text(json.dumps(meta, indent=2))
    print(meta)


def train_padim(cfg, smoke):
    from scripts.predict import examples

    out = Path(cfg["output"]) / cfg["category"] / ("smoke" if smoke else "full")
    out.mkdir(parents=True, exist_ok=True)
    artifact = out / "model.pt"
    if artifact.exists():
        raise FileExistsError("Choose a fresh --output directory")
    if cfg["device"] == "cuda":
        if cfg["category"] != "bottle":
            from hpc.verify_inputs import verify
            verify(cfg["category"])
        torch.cuda.reset_peak_memory_stats()
    model, meta = padim.fit(cfg)
    meta.update(algorithm="PaDiM", experiment_id=cfg["experiment_id"], config=cfg,
                config_sha256=hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest(),
                weight_revision=cfg["weight_revision"], weight_sha256=cfg["weight_sha256"],
                git_commit=os.environ.get("DEFECTVISION_COMMIT"), python=platform.python_version(),
                versions={p: version(p) for p in ("torch", "torchvision", "timm", "anomalib", "numpy", "pillow")},
                format="torch state_dict with config, feature indices and Gaussian buffers", smoke=smoke)
    if cfg["device"] == "cuda":
        meta.update(gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda,
                    peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                    peak_reserved_bytes=torch.cuda.max_memory_reserved())
    torch.save(dict(algorithm="PaDiM", config=cfg, state=model.state_dict()), artifact)
    meta["artifact_bytes"] = artifact.stat().st_size
    with artifact.open("rb") as stream:
        meta["model_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    validation, _ = partition(cfg, "validation")
    rows = examples(validation) if smoke and cfg["device"] == "cpu" else [probe_row(cfg["category"], validation.rows)]
    before = []
    for row in rows:
        with Image.open(validation.root / row["image_path"]) as image:
            before.append(infer(model, image))
    del model
    restored, embedded = reload_algorithm(artifact, cfg["device"], "padim")
    if embedded != cfg or restored.idx.tolist() != meta["selected_indices"]:
        raise ValueError("PaDiM reload configuration or indices changed")
    meta["reload"] = []
    # Identical float32 buffers can produce a few ULPs of variation as
    # covariance strides and BLAS kernels differ after strict reload.
    atol, rtol = 1e-5, 1e-6
    for row, (score, raw, _) in zip(rows, before):
        with Image.open(validation.root / row["image_path"]) as image:
            other, other_raw, latency = infer(restored, image)
        np.testing.assert_allclose(score, other, atol=atol, rtol=rtol)
        np.testing.assert_allclose(raw, other_raw, atol=atol, rtol=rtol)
        meta["reload"].append(dict(sample=row["sample_id"], score_delta=abs(score-other),
                                   max_map_delta=float(np.abs(raw-other_raw).max()),
                                   max_tolerance_fraction=float(np.max(np.abs(raw-other_raw) / (atol + rtol*np.abs(other_raw)))),
                                   atol=atol, rtol=rtol))
        if cfg["device"] == "cuda":
            gpu = out / "gpu"
            gpu.mkdir(exist_ok=False)
            np.save(gpu / "map_0.npy", other_raw)
            (gpu / "predictions.json").write_text(json.dumps([
                dict(sample_id=row["sample_id"], score=other, latency_ms=latency,
                     shape=list(other_raw.shape), finite=True, map_file="map_0.npy")
            ], indent=2))
    if os.name == "nt":
        import ctypes
        from scripts.benchmark_fit import peak_mib
        meta["peak_working_set_mib"] = peak_mib(ctypes.windll.kernel32.GetCurrentProcess())
    (out / "metadata.json").write_text(json.dumps(meta, indent=2))
    print(meta)


if __name__ == "__main__":
    main()
