"""Full validation only. Requires the verified SHA-256 of a trusted full artifact."""
import argparse
import csv
import hashlib
import json
import platform
from collections import Counter
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

from src.calibration import Calibration
from src.dataset import MEAN, STD, OUT, ROOT, SIZE, REFERENCE
from src.evaluation import (classify, image_metrics, pixel_metrics, select_image_threshold,
                            select_pixel_threshold, validation_only)
from src.evaluation_plots import plot_examples, plot_metrics
from src.patchcore import CONFIG, config, partition, reload_model


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("--split", choices=["validation"], default="validation")
    parser.add_argument("--model-sha256", required=True)
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--manifests", type=Path, default=OUT)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    return parser.parse_args(argv)


def load_patchcore_inputs(args):
    validation_only(args.split)
    meta = json.loads(args.artifact.with_name("metadata.json").read_text())
    if meta["smoke"] is not False or meta["algorithm"] != "PatchCore":
        raise ValueError("Expected a full PatchCore fit")
    cfg = meta["config"]
    digest = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()
    cpu = cfg["device"] == "cpu"
    expected = config(args.config, allow_full_cpu=cpu)
    if cpu and (cfg != expected or args.experiment_id != "BTL-PC-BASE-001"
                or meta.get("experiment_id") != args.experiment_id
                or meta.get("model_sha256") != args.model_sha256):
        raise ValueError("Unexpected CPU baseline identity")
    if (digest != meta["config_sha256"] or "count" in cfg
            or any(cfg[k] != v for k, v in expected.items()
                   if k not in {"root", "manifests", "output", "workers"})):
        raise ValueError("Unexpected training configuration")
    local = cfg | dict(root=args.root, manifests=args.manifests)
    data, fingerprint = partition(local, "validation")
    fit, _ = partition(local, "fit")
    if fingerprint != meta["manifest_sha256"]:
        raise ValueError("Training manifest mismatch")
    category = cfg["category"]
    with (args.manifests / "summary.csv").open(newline="") as f:
        count = next(int(r["validation"]) for r in csv.DictReader(f)
                     if r["category"] == category and r["defect_type"] == "ALL")
    ids = [r["sample_id"] for r in fit.rows]
    if (ids != meta["fit_ids"] or len(set(ids)) != REFERENCE[category][0]
            or len(data) != count or len({r["sample_id"] for r in data.rows}) != count):
        raise ValueError("Incomplete or duplicate manifest coverage")
    if args.experiment_id == "BTL-PC-BASE-001":
        expected_counts = {"good": 5, "broken_large": 5, "broken_small": 6, "contamination": 5}
        if category != "bottle" or Counter(r["defect_type"] for r in data.rows) != expected_counts:
            raise ValueError("Unexpected Bottle validation inventory")
        if (meta["embeddings"] != [163856, 1536] or meta["bank"] != [16385, 1536]
                or meta["dtype"] != "torch.float32" or meta["bank_bytes"] != 100669440):
            raise ValueError("Unexpected full Bottle embedding or bank geometry")
    with args.artifact.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != args.model_sha256:
            raise ValueError("Model fingerprint mismatch")
    model, embedded = reload_model(args.artifact, args.device)
    if embedded != cfg or model.memory_bank.shape != (int(len(ids) * 784 * cfg["ratio"]), 1536):
        raise ValueError("Checkpoint metadata mismatch")

    return data, model, dict(algorithm=meta["algorithm"], category=category,
                             model_sha256=args.model_sha256, manifest_sha256=fingerprint,
                             experiment_id=args.experiment_id)


def patchcore_inputs(args):
    data, model, identity = load_patchcore_inputs(args)

    @torch.inference_mode()
    def predict(tensor):
        result = model(tensor[None].to(args.device))
        if result.anomaly_map.shape != (1, 1, *SIZE):
            raise ValueError("Unexpected anomaly map geometry")
        return result.pred_score.item(), result.anomaly_map[0, 0].cpu().numpy()

    return data, predict, identity


def evaluate(data, predict, identity, folder):
    rows = data.rows
    if not rows or len({row["sample_id"] for row in rows}) != len(rows):
        raise ValueError("Empty or duplicate validation input")
    for row in rows:
        validation_only(row["split"])
    labels, scores, masks, maps = [], [], [], []
    examples = {}
    for index, row in enumerate(rows):
        item = data[index]
        score, raw = predict(item.image)
        if tuple(item.gt_mask.shape) != SIZE or raw.shape != SIZE:
            raise ValueError("Expected 224 × 224 masks and maps")
        labels.append(int(item.gt_label.item()))
        scores.append(score)
        masks.append(item.gt_mask.numpy())
        maps.append(raw)
        if row["defect_type"] not in examples:
            rgb = item.image.permute(1, 2, 0).numpy() * STD + MEAN
            examples[row["defect_type"]] = (index, rgb.clip(0, 1))
    labels, scores, masks, maps = map(np.asarray, (labels, scores, masks, maps))
    image = select_image_threshold(labels, scores, split="validation")
    pixel = select_pixel_threshold(masks, maps, split="validation")
    versions = {p: version(p) for p in ("numpy", "scikit-learn", "torch", "torchvision",
                                        "anomalib", "timm", "pillow", "matplotlib")}
    metrics = dict(image=image_metrics(labels, scores, image["threshold"]),
                   pixel=pixel_metrics(masks, maps, pixel["threshold"]),
                   selection=dict(image=image, pixel=pixel))
    calibration = Calibration(**identity, sample_count=len(rows), image_threshold=image["threshold"],
                              pixel_threshold=pixel["threshold"], versions=versions | {"python": platform.python_version()},
                              validation_metrics=metrics)
    folder.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(folder / "raw.npz", sample_ids=[r["sample_id"] for r in rows],
                        labels=labels, scores=scores, masks=masks, maps=maps)
    (folder / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False))
    plot_metrics(folder, labels, scores, masks, maps, calibration)
    indices, images = zip(*examples.values())
    plot_examples(folder / "examples.png", images, maps[list(indices)], masks[list(indices)],
                  calibration.pixel_threshold, [rows[i]["sample_id"] for i in indices])
    calibration.save(folder / "calibration.json")
    restored = Calibration.load(folder / "calibration.json", model_sha256=identity["model_sha256"],
                                manifest_sha256=identity["manifest_sha256"])
    decisions, binary_maps = restored.apply(scores, maps)
    np.testing.assert_array_equal(decisions, classify(scores, image["threshold"]))
    np.testing.assert_array_equal(binary_maps, classify(maps, pixel["threshold"]))
    if restored.validation_metrics != metrics:
        raise ValueError("Calibration metrics changed on reload")
    np.savez_compressed(folder / "decisions.npz", sample_ids=[r["sample_id"] for r in rows],
                        decisions=decisions, masks=binary_maps)


if __name__ == "__main__":
    options = parse_args()
    torch.set_num_threads(4)
    evaluate(*patchcore_inputs(options), options.output)
