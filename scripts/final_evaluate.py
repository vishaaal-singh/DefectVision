"""Freeze validation choices and evaluate held-out data with saved thresholds."""
import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from scripts.evaluate import load_model_inputs
from src.calibration import Calibration
from src.categories import digest
from src.dataset import ManifestDataset, MEAN, STD
from src.evaluation import image_metrics, pixel_metrics
from src.evaluation_plots import plot_examples

MODELS = {
    "BTL-PC-BASE-001": "phase7h-retrieved/full",
    "BTL-PD-BASE-001": "phase10b-retrieved/full",
    "MNT-PC-BASE-001": "phase11a-retrieved/metal_nut/full",
    "SCR-PC-BASE-001": "phase11a-retrieved/screw/full",
    "MNT-PD-BASE-001": "phase11b-retrieved/metal_nut/full",
    "SCR-PD-BASE-001": "phase11b-retrieved/screw/full",
    "BTL-PC-ABL-001": "phase12-retrieved/BTL-PC-ABL-001/full",
}
SELECTED = {"bottle": "BTL-PC-ABL-001", "metal_nut": "MNT-PC-BASE-001", "screw": "SCR-PC-BASE-001"}


def freeze(path):
    records = []
    for experiment, folder in MODELS.items():
        model = Path("artifacts") / folder / "model.pt"
        meta = json.loads(model.with_name("metadata.json").read_text())
        calibration = Path("artifacts/evaluation") / experiment / "calibration.json"
        cal = json.loads(calibration.read_text())
        if digest(model) != cal["model_sha256"]:
            raise ValueError("Model fingerprint mismatch before freeze")
        records.append(dict(experiment=experiment, algorithm=meta["algorithm"], category=meta["config"]["category"],
                            model_sha256=cal["model_sha256"], config=meta["config"], config_sha256=meta["config_sha256"],
                            manifest_sha256=cal["manifest_sha256"], calibration_sha256=digest(calibration),
                            image_threshold=cal["image_threshold"], pixel_threshold=cal["pixel_threshold"],
                            validation_metrics=cal["validation_metrics"]))
    payload = dict(frozen_utc=datetime.now(timezone.utc).isoformat(), selected=SELECTED,
                   rationale="Bottle 1% PatchCore retains validation image AUROC/AP/F1 1.0 and pixel F1 0.6735 versus 0.6779 at 10%, with 2.46x faster CPU forward and 10x smaller bank. Metal Nut and Screw PatchCore have higher validation pixel AP/F1 than their PaDiM alternatives. Selection uses validation only.",
                   protocol="Evaluate six baselines plus selected Bottle 1% once, preserving fitted states and validation thresholds. Equality is positive. No recalibration or tuning. Pooled pixel metrics at 224 square.",
                   models=records)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2)


@torch.inference_mode()
def evaluate(freeze_path, output):
    frozen_hash = digest(freeze_path)
    frozen = json.loads(freeze_path.read_text())
    torch.set_num_threads(4)
    output.mkdir(parents=True, exist_ok=True)
    summary = []
    for record in frozen["models"]:
        experiment = record["experiment"]
        folder = output / experiment
        if folder.exists():
            metrics = json.loads((folder / "metrics.json").read_text())
            if metrics["freeze_sha256"] != frozen_hash:
                raise ValueError("Existing result belongs to another freeze")
            summary.append(metrics)
            continue
        model = Path("artifacts") / MODELS[experiment] / "model.pt"
        calibration = Path("artifacts/evaluation") / experiment / "calibration.json"
        if digest(calibration) != record["calibration_sha256"]:
            raise ValueError("Calibration changed after freeze")
        cal = Calibration.load(calibration, model_sha256=record["model_sha256"],
                               manifest_sha256=record["manifest_sha256"], category=record["category"])
        args = SimpleNamespace(split="validation", algorithm="patchcore" if record["algorithm"] == "PatchCore" else "padim",
                               category=record["category"], artifact=model, experiment_id=experiment,
                               model_sha256=record["model_sha256"], config=None, root=Path("data/mvtec_ad"),
                               manifests=Path("manifests"), device="cpu")
        _, fitted, identity = load_model_inputs(args)
        if identity["config_sha256"] != record["config_sha256"] or cal.image_threshold != record["image_threshold"] or cal.pixel_threshold != record["pixel_threshold"]:
            raise ValueError("Frozen configuration or threshold mismatch")
        data = ManifestDataset(record["category"], "test", args.root, args.manifests, allow_test=True)
        with (args.manifests / "summary.csv").open(newline="") as stream:
            expected = next(int(row["test"]) for row in csv.DictReader(stream) if row["category"] == record["category"] and row["defect_type"] == "ALL")
        if len(data) != expected or len({r["sample_id"] for r in data.rows}) != expected:
            raise ValueError("Incomplete held-out inventory")
        scores, labels, maps, masks, examples = [], [], [], [], {}
        for index, row in enumerate(data.rows):
            item = data[index]
            result = fitted(item.image[None])
            raw = result.anomaly_map[0, 0].numpy()
            if raw.shape != (224, 224) or not np.isfinite(raw).all():
                raise ValueError("Invalid held-out map")
            scores.append(result.pred_score.item())
            labels.append(int(item.gt_label))
            maps.append(raw)
            masks.append(item.gt_mask.numpy())
            if row["defect_type"] not in examples:
                examples[row["defect_type"]] = (index, (item.image.permute(1,2,0).numpy()*STD+MEAN).clip(0,1))
        scores, labels, maps, masks = map(np.asarray, (scores, labels, maps, masks))
        decisions, predicted = cal.apply(scores, maps)
        metrics = dict(experiment=experiment, category=record["category"], algorithm=record["algorithm"],
                       split="test", count=len(data), selected=SELECTED[record["category"]] == experiment,
                       freeze_sha256=frozen_hash, model_sha256=record["model_sha256"],
                       image_threshold=cal.image_threshold, pixel_threshold=cal.pixel_threshold,
                       image=image_metrics(labels, scores, cal.image_threshold),
                       pixel=pixel_metrics(masks, maps, cal.pixel_threshold))
        folder.mkdir()
        np.savez_compressed(folder/"raw.npz", sample_ids=[r["sample_id"] for r in data.rows], scores=scores,
                            labels=labels, maps=maps, masks=masks)
        np.savez_compressed(folder/"decisions.npz", decisions=decisions, masks=predicted)
        indices, images = zip(*examples.values())
        plot_examples(folder/"examples.png", images, maps[list(indices)], masks[list(indices)], cal.pixel_threshold,
                      [data.rows[i]["sample_id"] for i in indices], split_label="Held-out test")
        (folder/"metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False))
        summary.append(metrics)
        print(experiment, "completed", len(data), flush=True)
        del fitted, maps, masks, predicted
    Path("summaries").mkdir(exist_ok=True)
    Path("summaries/final_metrics.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    with Path("summaries/final_metrics.csv").open("w", newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow(["Experiment","Held-out images","Image AUROC","Image AP","Image F1","Pixel AUROC","Pixel AP","Pixel F1","Pixel IoU"])
        for row in summary:
            writer.writerow([row["experiment"],row["count"],row["image"]["auroc"],row["image"]["average_precision"],
                             row["image"]["f1"],row["pixel"]["auroc"],row["pixel"]["average_precision"],
                             row["pixel"]["f1"],row["pixel"]["iou"]])


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--selection", type=Path, default=Path("summaries/frozen_selection.json"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/final-test"))
    args=parser.parse_args()
    if args.freeze:
        freeze(args.selection)
    else:
        evaluate(args.selection,args.output)
