"""Anomalib PatchCore with explicit partitions and portable state."""
import hashlib
import json
import random
from pathlib import Path
from time import perf_counter

import numpy as np
import timm
import torch
from anomalib.models.image.patchcore.torch_model import PatchcoreModel
from torch.utils.data import DataLoader, Subset

from src.dataset import ManifestDataset, REFERENCE, SIZE, preprocess
from src.categories import SPECS

CONFIG = Path(__file__).resolve().parents[1] / "configs/patchcore.json"
ABLATION_RATIOS = {"BTL-PC-ABL-001": .01, "BTL-PC-ABL-005": .05, "BTL-PC-ABL-020": .20}


def config(path=CONFIG, smoke=False, *, allow_full_cpu=False, experiment_id=None, **overrides):
    cfg = json.loads(Path(path).read_text())
    small = cfg.pop("smoke")
    if smoke:
        cfg.update(small)
    cfg.update({k: v for k, v in overrides.items() if v is not None})
    if experiment_id is not None:
        if (experiment_id not in ABLATION_RATIOS or smoke or allow_full_cpu
                or cfg["category"] != "bottle" or cfg["device"] != "cuda"
                or (cfg["batch_size"], cfg["neighbors"], cfg["seed"], cfg["workers"]) != (8, 9, 42, 0)
                or cfg.get("threads", 2) != 2):
            raise ValueError("Invalid frozen Bottle coreset ablation")
        cfg.update(ratio=ABLATION_RATIOS[experiment_id], experiment_id=experiment_id, threads=2)
        if overrides.get("output") is None:
            cfg["output"] = f"artifacts/{experiment_id}"
    elif not smoke and (cfg["ratio"] != .10 or "experiment_id" in cfg):
        raise ValueError("Use an explicit experiment ID for coreset ablations")
    if (cfg["category"] not in REFERENCE or cfg["resolution"] != SIZE[0]
            or cfg["layers"] != ["layer2", "layer3"] or cfg["backbone"] != "wide_resnet50_2"
            or cfg["device"] not in ("cuda", "cpu") or not 0 < cfg["ratio"] <= 1
            or cfg["workers"] < 0 or cfg["batch_size"] < 1 or cfg["neighbors"] < 1
            or cfg["weights"] != timm.get_pretrained_cfg(cfg["backbone"]).hf_hub_id
            or (smoke and not 0 < cfg["count"] < REFERENCE[cfg["category"]][0])):
        raise ValueError("Invalid PatchCore configuration")
    if allow_full_cpu:
        if smoke or cfg != config(CONFIG) or cfg["category"] != "bottle":
            raise ValueError("CPU fallback requires the unchanged full Bottle configuration")
        cfg.update(device="cpu", batch_size=1, threads=4, workers=0,
                   output="artifacts/BTL-PC-BASE-001")
    elif not smoke and ("count" in cfg or cfg["device"] != "cuda"):
        raise ValueError("Use CUDA, --smoke or the guarded CPU baseline launcher.")
    if not smoke and cfg["category"] != "bottle":
        cfg.setdefault("threads", 2)
        if (cfg["batch_size"], cfg["ratio"], cfg["neighbors"], cfg["seed"], cfg["workers"], cfg["threads"]) != (8, .10, 9, 42, 0, 2):
            raise ValueError("Category baseline requires the frozen PatchCore configuration")
    return cfg


def partition(cfg, split):
    if split not in ("fit", "validation"):
        raise ValueError("Only fit and validation are available")
    folder = Path(cfg["manifests"])
    filename = cfg["category"] + ".csv"
    fingerprint = hashlib.sha256((folder / filename).read_bytes()).hexdigest()
    if (fingerprint != SPECS[cfg["category"]]["manifest"]
            or f"{fingerprint}  {filename}" not in (folder / "SHA256SUMS").read_text().splitlines()):
        raise ValueError("Manifest fingerprint mismatch")
    return ManifestDataset(cfg["category"], split, cfg["root"], folder), fingerprint


def fitting_indices(rows, cfg):
    if any(r["split"] != "fit" or r["label"] != "0" or r["original_split"] != "train"
           or r["defect_type"] != "good" for r in rows):
        raise ValueError("Only train/good may enter fitting")
    ids = list(range(len(rows)))
    if len(ids) != SPECS[cfg["category"]]["fit"] or len({r["sample_id"] for r in rows}) != len(ids):
        raise ValueError("Incomplete or duplicate normal fitting inventory")
    return random.Random(cfg["seed"]).sample(ids, cfg["count"]) if "count" in cfg else ids


def build(cfg, pretrained=True):
    model = PatchcoreModel(layers=cfg["layers"], backbone=cfg["backbone"],
                           pre_trained=pretrained, num_neighbors=cfg["neighbors"])
    return model.requires_grad_(False).eval()


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


def check_bank(bank, shape):
    if tuple(bank.shape) != tuple(shape) or not bank.numel() or not torch.isfinite(bank).all():
        raise ValueError("Invalid memory bank")


@torch.no_grad()
def fit(cfg):
    seed = cfg["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if "threads" in cfg:
        torch.set_num_threads(cfg["threads"])
    data, digest = partition(cfg, "fit")
    indices = fitting_indices(data.rows, cfg)
    loader = DataLoader(Subset(data, indices), batch_size=cfg["batch_size"],
                        num_workers=cfg["workers"], collate_fn=data.collate_fn)
    device = cfg["device"]
    start = perf_counter()
    model = build(cfg).to(device)
    model.train()
    model.feature_extractor.eval()
    shapes = {}

    def capture_shapes(module, inputs, features):
        for layer, tensor in features.items():
            shapes[layer] = list(tensor.shape)
            if tensor.device.type != device:
                raise ValueError("Unexpected feature device")

    hook = model.feature_extractor.register_forward_hook(capture_shapes)
    sync(device)
    ready = perf_counter()
    # Anomalib normally concatenates the growing buffer on every training batch.
    # Drain each batch into a single allocation instead.
    offset = 0
    for batch in loader:
        if batch.gt_label.any():
            raise ValueError("Anomaly in fitting batch")
        patches = model(batch.image.to(device))
        if offset == 0:
            hook.remove()
            n = len(batch.image)
            if shapes != {"layer2": [n, 512, 28, 28], "layer3": [n, 1024, 14, 14]}:
                raise ValueError(f"Unexpected CNN features {shapes}")
            bank = patches.new_empty((len(indices) * 784, 1536))
        bank[offset:offset + len(patches)].copy_(patches)
        offset += len(patches)
        if device == "cpu" and "count" not in cfg and (offset // 784 % 25 == 0 or offset == len(bank)):
            print(f"Collected {offset // 784}/{len(indices)}", flush=True)
        model.memory_bank = patches.new_empty(0)
        del patches
    if offset != len(bank):
        raise ValueError("Unexpected patch count")
    model.memory_bank = bank
    full = list(bank.shape)
    del bank
    sync(device)
    collected = perf_counter()
    model.subsample_embedding(cfg["ratio"])
    sync(device)
    end = perf_counter()
    model.eval()
    bank = model.memory_bank
    check_bank(bank, (int(full[0] * cfg["ratio"]), full[1]))
    return model, dict(first_features=shapes, manifest_sha256=digest,
                       fit_ids=[data.rows[i]["sample_id"] for i in indices],
                       embeddings=full, bank=list(bank.shape), bank_bytes=bank.nbytes,
                       dtype=str(bank.dtype), device=str(bank.device), setup_s=ready-start,
                       collection_s=collected-ready, coreset_s=end-collected, total_s=end-start)


def reload_model(path, device="cpu"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    return restore(checkpoint, device)


def restore(checkpoint, device="cpu"):
    cfg = checkpoint["config"]
    model = build(cfg, pretrained=False)
    state = checkpoint["state"]
    model.memory_bank = torch.empty_like(state["memory_bank"])
    model.load_state_dict(state, strict=True)
    for name, tensor in model.state_dict().items():
        if not torch.equal(tensor, state[name]):
            raise ValueError(f"PatchCore checkpoint tensor changed on reload: {name}")
    check_bank(model.memory_bank, checkpoint["bank"])
    return model.to(device).eval(), cfg


@torch.inference_mode()
def infer(model, image):
    device = next(model.parameters()).device.type
    x = preprocess(image).unsqueeze(0).to(device)
    sync(device)
    start = perf_counter()
    output = model(x)
    sync(device)
    latency = (perf_counter() - start) * 1000
    score = output.pred_score.item()
    raw = output.anomaly_map.cpu().numpy()
    if raw.shape != (1, 1, *SIZE) or not np.isfinite(raw).all() or not np.isfinite(score):
        raise ValueError("Invalid raw prediction")
    return score, raw, latency
