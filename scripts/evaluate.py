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
from src.patchcore import CONFIG, ABLATION_RATIOS, config, partition
from src import padim
from src.model_io import reload_model
from src.categories import SPECS, frozen_rows
from hpc.verify_inputs import REVISION, WEIGHT_HASH


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("--split", choices=["validation"], default="validation")
    parser.add_argument("--model-sha256", required=True)
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--algorithm", choices=["patchcore", "padim"], default="patchcore")
    parser.add_argument("--category", choices=SPECS)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--manifests", type=Path, default=OUT)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    return parser.parse_args(argv)


def load_model_inputs(args):
    validation_only(args.split)
    algorithm = getattr(args, "algorithm", "patchcore")
    name = {"patchcore": "PatchCore", "padim": "PaDiM"}[algorithm]
    meta = json.loads(args.artifact.with_name("metadata.json").read_text())
    if meta["smoke"] is not False or meta["algorithm"] != name:
        raise ValueError(f"Expected a full {name} fit")
    cfg = meta["config"]
    category = cfg["category"]
    spec = SPECS[category]
    if getattr(args, "category", None) not in (None, category):
        raise ValueError("Artifact category does not match requested category")
    ablation = cfg.get("experiment_id") if algorithm == "patchcore" else None
    if ablation is not None and (category != "bottle" or ablation not in ABLATION_RATIOS):
        raise ValueError("Unexpected PatchCore ablation identity")
    expected_id = (ablation or spec["experiment"]) if algorithm == "patchcore" else padim.baseline_experiment(category)
    if args.experiment_id != expected_id:
        raise ValueError("Experiment ID/category mismatch")
    if meta.get("experiment_id", expected_id) != expected_id:
        raise ValueError("Artifact experiment ID mismatch")
    digest = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()
    cpu = cfg["device"] == "cpu"
    expected = (config(args.config or CONFIG, allow_full_cpu=cpu, category=category, experiment_id=ablation) if algorithm == "patchcore"
                else padim.config(args.config or padim.CONFIG, allow_full_cpu=cpu, category=category))
    if algorithm == "padim" and (args.experiment_id != cfg["experiment_id"]
                                or meta["experiment_id"] != args.experiment_id
                                or meta["model_sha256"] != args.model_sha256):
        raise ValueError("Unexpected PaDiM baseline identity")
    if cpu and (cfg != expected or args.experiment_id != "BTL-PC-BASE-001"
                or meta.get("experiment_id") != args.experiment_id
                or meta.get("model_sha256") != args.model_sha256):
        raise ValueError("Unexpected CPU baseline identity")
    if (digest != meta["config_sha256"] or "count" in cfg
            or any(cfg[k] != v for k, v in expected.items()
                   if k not in {"root", "manifests", "output"})):
        raise ValueError("Unexpected training configuration")
    local = cfg | dict(root=args.root, manifests=args.manifests)
    data, fingerprint = partition(local, "validation")
    fit, _ = partition(local, "fit")
    if fingerprint != meta["manifest_sha256"]:
        raise ValueError("Training manifest mismatch")
    frozen_rows(category, args.manifests)
    with (args.manifests / "summary.csv").open(newline="") as f:
        count = next(int(r["validation"]) for r in csv.DictReader(f)
                     if r["category"] == category and r["defect_type"] == "ALL")
    ids = [r["sample_id"] for r in fit.rows]
    if (ids != meta["fit_ids"] or len(set(ids)) != REFERENCE[category][0]
            or len(data) != count or len({r["sample_id"] for r in data.rows}) != count):
        raise ValueError("Incomplete or duplicate manifest coverage")
    if Counter(r["defect_type"] for r in data.rows) != spec["validation"]:
        raise ValueError("Unexpected category validation composition")
    patches = spec["fit"] * 784
    bank_rows = int(patches * expected["ratio"]) if algorithm == "patchcore" else None
    if algorithm == "patchcore":
        if (meta["embeddings"] != [patches, 1536] or meta["bank"] != [bank_rows, 1536]
                or meta["dtype"] != "torch.float32" or meta["bank_bytes"] != bank_rows*1536*4
                or meta["weight_revision"] != REVISION
                or meta.get("weight_sha256", WEIGHT_HASH if category == "bottle" and ablation is None else None) != WEIGHT_HASH):
            raise ValueError("Unexpected full PatchCore geometry or weight identity")
        if (category != "bottle" or ablation is not None) and (meta.get("experiment_id") != expected_id
                or meta.get("model_sha256") != args.model_sha256):
            raise ValueError("Missing category artifact identity")
    if algorithm == "padim" and (meta["embeddings"] != [spec["fit"], 100, 56, 56]
                or meta["mean"] != [100, 3136] or meta["inv_covariance"] != [3136, 100, 100]
                or meta["regularization"] != padim.REGULARIZATION or meta["dtype"] != "torch.float32"
                or meta["weight_revision"] != cfg["weight_revision"] or meta["weight_sha256"] != cfg["weight_sha256"]):
        raise ValueError("Unexpected full PaDiM statistics")
    with args.artifact.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != args.model_sha256:
            raise ValueError("Model fingerprint mismatch")
    model, embedded = reload_model(args.artifact, args.device, algorithm)
    if embedded != cfg:
        raise ValueError("Checkpoint metadata mismatch")
    if algorithm == "patchcore" and model.memory_bank.shape != (int(len(ids) * 784 * cfg["ratio"]), 1536):
        raise ValueError("Checkpoint bank geometry mismatch")
    if algorithm == "padim" and model.idx.tolist() != meta["selected_indices"]:
        raise ValueError("Checkpoint feature index mismatch")

    return data, model, dict(algorithm=meta["algorithm"], category=category,
                             model_sha256=args.model_sha256, manifest_sha256=fingerprint,
                             experiment_id=args.experiment_id, config_sha256=digest)


def load_patchcore_inputs(args):
    return load_model_inputs(args)


def patchcore_inputs(args):
    data, model, identity = load_model_inputs(args)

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
        if bool(item.gt_mask.any()) != bool(item.gt_label.item()):
            raise ValueError(f"Empty defective or nonempty normal mask: {row['sample_id']}")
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
                                manifest_sha256=identity["manifest_sha256"], category=identity["category"],
                                config_sha256=identity.get("config_sha256"))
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
