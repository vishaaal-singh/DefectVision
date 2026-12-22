"""Direct Anomalib PaDiM with frozen normal-only manifest fitting."""
import hashlib
import json
import os
import random
from pathlib import Path
from time import perf_counter

import timm
import torch
from anomalib.models.image.padim.torch_model import PadimModel
from huggingface_hub import hf_hub_download
from torch.utils.data import DataLoader, Subset

from src.patchcore import fitting_indices, partition, sync
from src.categories import SPECS

CONFIG = Path(__file__).resolve().parents[1] / "configs/padim.json"
GRID = 56
CHANNELS = 100
PATCHES = GRID ** 2
REGULARIZATION = {"covariance_diagonal": 0.01, "inversion_diagonal": 1e-5}


def baseline_experiment(category):
    return SPECS[category]["experiment"].replace("-PC-", "-PD-")


def config(path=CONFIG, smoke=False, *, allow_full_cpu=False, **overrides):
    cfg = json.loads(Path(path).read_text())
    small = cfg.pop("smoke")
    if smoke:
        cfg.update(small)
    if overrides.get("category") in SPECS and not smoke:
        cfg["experiment_id"] = baseline_experiment(overrides["category"])
    cfg.update({k: v for k, v in overrides.items() if v is not None})
    if (allow_full_cpu or cfg["algorithm"] != "PaDiM" or cfg["category"] not in SPECS
            or cfg["backbone"] != "resnet18" or cfg["layers"] != ["layer1", "layer2", "layer3"]
            or cfg["n_features"] != CHANNELS or cfg["resolution"] != 224 or cfg["seed"] != 42
            or cfg["weights"] != timm.get_pretrained_cfg("resnet18").hf_hub_id
            or cfg["workers"] != 0 or cfg["batch_size"] != (1 if smoke else 8)
            or cfg["device"] not in ("cpu", "cuda")
            or (smoke and (cfg["category"] != "bottle" or cfg.get("count") != 8 or cfg.get("threads") != (4 if cfg["device"] == "cpu" else 2)
                           or cfg["experiment_id"] != "BTL-PD-SMOKE-001"))
            or (not smoke and ("count" in cfg or cfg["device"] != "cuda" or cfg.get("threads") != 2
                               or cfg["experiment_id"] != baseline_experiment(cfg["category"])))):
        raise ValueError("Invalid PaDiM configuration")
    return cfg


def verify_weights(cfg):
    if os.environ.get("HF_HUB_OFFLINE") != "1":
        raise RuntimeError("Set HF_HUB_OFFLINE=1 and use verified cached PaDiM weights")
    if not all(key in cfg for key in ("weight_revision", "weight_sha256", "weight_bytes")):
        raise RuntimeError("ResNet-18 pretrained weights have not been fingerprinted")
    path = Path(hf_hub_download(cfg["weights"], "model.safetensors", local_files_only=True))
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if (path.parent.name != cfg["weight_revision"] or digest != cfg["weight_sha256"]
            or path.stat().st_size != cfg["weight_bytes"]):
        raise ValueError("PaDiM pretrained weight fingerprint mismatch")
    return path


def build(cfg, pretrained=True):
    if pretrained:
        verify_weights(cfg)
    state = random.getstate()
    try:
        random.seed(cfg["seed"])
        model = PadimModel(backbone=cfg["backbone"], layers=cfg["layers"][:],
                           pre_trained=pretrained, n_features=cfg["n_features"])
    finally:
        random.setstate(state)
    if model.n_features_original != 448:
        raise ValueError("Unexpected ResNet-18 feature dimensions")
    return model.requires_grad_(False).eval()


def check_statistics(model, cfg):
    expected = random.Random(cfg["seed"]).sample(range(448), CHANNELS)
    if model.idx.tolist() != expected:
        raise ValueError("Unexpected PaDiM feature indices")
    for tensor, shape in ((model.gaussian.mean, (CHANNELS, PATCHES)),
                          (model.gaussian.inv_covariance, (PATCHES, CHANNELS, CHANNELS))):
        if tensor.shape != shape or tensor.dtype != torch.float32 or not torch.isfinite(tensor).all():
            raise ValueError("Invalid PaDiM Gaussian statistics")


@torch.no_grad()
def fit(cfg):
    device = cfg["device"]
    if device == "cpu":
        if "count" not in cfg:
            raise ValueError("Full PaDiM fitting requires CUDA")
        if os.name == "nt":
            from scripts.benchmark_fit import available
            if available() < 3500:
                raise MemoryError("PaDiM smoke requires at least 3500 MiB available RAM")
    torch.manual_seed(cfg["seed"])
    torch.set_num_threads(cfg.get("threads", 4))
    data, digest = partition(cfg, "fit")
    indices = fitting_indices(data.rows, cfg)
    expected_count = SPECS[cfg["category"]]["fit"]
    if len(data) != expected_count or len(set(r["sample_id"] for r in data.rows)) != expected_count:
        raise ValueError("Unexpected category fitting inventory")
    loader = DataLoader(Subset(data, indices), batch_size=cfg["batch_size"],
                        num_workers=cfg["workers"], collate_fn=data.collate_fn)
    start = perf_counter()
    model = build(cfg).to(device)
    sync(device)
    ready = perf_counter()
    bank = torch.empty((len(indices), CHANNELS, GRID, GRID), dtype=torch.float32, device=device)
    offset = 0
    shapes = {}
    for batch in loader:
        if batch.gt_label.any():
            raise ValueError("Anomaly in fitting batch")
        features = model.feature_extractor(batch.image.to(device))
        n = len(batch.image)
        actual = {k: list(v.shape) for k, v in features.items()}
        if actual != {"layer1": [n, 64, 56, 56], "layer2": [n, 128, 28, 28],
                      "layer3": [n, 256, 14, 14]}:
            raise ValueError("Unexpected PaDiM feature shapes")
        if not shapes:
            shapes = actual
        embedding = model.generate_embedding(features)
        if (embedding.shape != (n, CHANNELS, GRID, GRID) or embedding.dtype != torch.float32
                or embedding.device.type != device or not torch.isfinite(embedding).all()):
            raise ValueError("Invalid PaDiM embedding")
        bank[offset:offset+n].copy_(embedding)
        offset += n
    if offset != len(indices):
        raise ValueError("Incomplete embedding collection")
    del features, embedding
    model.memory_bank = bank
    del bank
    sync(device)
    collected = perf_counter()
    model.fit()
    sync(device)
    end = perf_counter()
    check_statistics(model, cfg)
    return model, dict(first_features=shapes, manifest_sha256=digest,
                       fit_ids=[data.rows[i]["sample_id"] for i in indices],
                       embeddings=[len(indices), CHANNELS, GRID, GRID],
                       selected_indices=model.idx.tolist(), mean=list(model.gaussian.mean.shape),
                       covariance=[PATCHES, CHANNELS, CHANNELS],
                       inv_covariance=list(model.gaussian.inv_covariance.shape),
                       regularization=REGULARIZATION, dtype=str(model.gaussian.mean.dtype),
                       device=str(model.gaussian.mean.device), setup_s=ready-start,
                       collection_s=collected-ready, gaussian_s=end-collected, total_s=end-start)


def restore(checkpoint, device):
    cfg = checkpoint["config"]
    model = build(cfg, pretrained=False)
    state = checkpoint["state"]
    for name, shape, dtype in (("idx", (CHANNELS,), torch.int64),
                                ("gaussian.mean", (CHANNELS, PATCHES), torch.float32),
                                ("gaussian.inv_covariance", (PATCHES, CHANNELS, CHANNELS), torch.float32)):
        if state[name].shape != shape or state[name].dtype != dtype:
            raise ValueError(f"Invalid PaDiM checkpoint buffer {name}")
    model.load_state_dict(state, strict=True)
    for name, tensor in model.state_dict().items():
        if not torch.equal(tensor, state[name]):
            raise ValueError(f"PaDiM checkpoint tensor changed on reload: {name}")
    check_statistics(model, cfg)
    return model.to(device).eval(), cfg
