"""Compare two verified full Bottle validation runs without inference."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from src.calibration import Calibration
from src.categories import SPECS
from src.patchcore import partition


def read_run(model, folder, latency, algorithm, category="bottle"):
    meta = json.loads(model.with_name("metadata.json").read_text())
    spec = SPECS[category]
    if (meta["algorithm"] != algorithm or meta["smoke"] or meta["config"]["category"] != category
            or len(meta["fit_ids"]) != spec["fit"] or meta["manifest_sha256"] != spec["manifest"]):
        raise ValueError("Expected full category model")
    config_hash = hashlib.sha256(json.dumps(meta["config"], sort_keys=True).encode()).hexdigest()
    if config_hash != meta["config_sha256"]:
        raise ValueError("Configuration fingerprint mismatch")
    with model.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    cal = Calibration.load(folder / "calibration.json", model_sha256=digest,
                           manifest_sha256=meta["manifest_sha256"], category=category,
                           config_sha256=config_hash if category != "bottle" else None)
    metrics = json.loads((folder / "metrics.json").read_text())
    if (cal.algorithm != algorithm or cal.validation_metrics != metrics
            or cal.sample_count != sum(spec["validation"].values())):
        raise ValueError("Unexpected validation calibration")
    with np.load(folder / "raw.npz", allow_pickle=False) as payload:
        raw = {name: payload[name] for name in payload.files}
    decisions, masks = cal.apply(raw["scores"], raw["maps"])
    with np.load(folder / "decisions.npz", allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["sample_ids"], raw["sample_ids"])
        np.testing.assert_array_equal(saved["decisions"], decisions)
        np.testing.assert_array_equal(saved["masks"], masks)
    timing = json.loads(latency.read_text())
    if (timing["identity"]["model_sha256"] != digest or timing["device"] != "cpu"
            or timing["threads"] != 4 or timing["batch_size"] != 1
            or timing["identity"]["category"] != category
            or timing["identity"]["manifest_sha256"] != spec["manifest"]
            or timing["warmup_iterations"] != 5 or timing["measured_iterations"] != 2*cal.sample_count):
        raise ValueError("Incompatible latency benchmark")
    return dict(meta=meta, metrics=metrics, raw=raw, masks=masks, decisions=decisions,
                timing=timing["statistics"], calibration=cal)


def compare(pc, pd, output):
    data, fingerprint = partition(pc["meta"]["config"], "validation")
    ids = [row["sample_id"] for row in data.rows]
    for run in (pc, pd):
        raw = run["raw"]
        if (run["meta"]["manifest_sha256"] != fingerprint or list(raw["sample_ids"]) != ids
                or raw["maps"].shape != (21, 224, 224) or raw["masks"].shape != raw["maps"].shape
                or not np.isfinite(raw["maps"]).all() or not np.isfinite(raw["scores"]).all()):
            raise ValueError("Validation inventory or geometry mismatch")
        np.testing.assert_array_equal(raw["labels"], [int(row["label"]) for row in data.rows])
    np.testing.assert_array_equal(pc["raw"]["masks"], pd["raw"]["masks"])
    np.testing.assert_array_equal(pc["meta"]["fit_ids"], pd["meta"]["fit_ids"])
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for level in ("image", "pixel"):
        for metric in ("auroc", "average_precision", "precision", "recall", "f1", "accuracy",
                       "fpr", "fnr", "iou", "tp", "tn", "fp", "fn"):
            rows.append((f"{level} {metric}", pc["metrics"][level][metric], pd["metrics"][level][metric]))
    for label, key, divisor in (("Fit seconds", "total_s", 1), ("Artifact MiB", "artifact_bytes", 2**20),
                                ("Peak allocated GPU MiB", "peak_allocated_bytes", 2**20),
                                ("Peak reserved GPU MiB", "peak_reserved_bytes", 2**20)):
        rows.append((label, pc["meta"][key]/divisor, pd["meta"][key]/divisor))
    for key in ("preprocess_ms", "forward_ms", "end_to_end_ms"):
        for stat in ("mean_ms", "median_ms", "std_ms", "p95_ms"):
            rows.append((f"CPU {key} {stat}", pc["timing"][key][stat], pd["timing"][key][stat]))
    with (output / "comparison.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["Measurement", "PatchCore", "PaDiM"])
        writer.writerows(rows)
    with (output / "comparison.md").open("w", encoding="utf-8") as stream:
        stream.write("# Bottle validation comparison\n\n21 identical frozen validation images. "
                     "PatchCore uses WideResNet-50-2 and a 28 × 28 feature grid; PaDiM uses ResNet-18 "
                     "and a 56 × 56 grid. Complete detector configurations differ.\n\n"
                     "| Measurement | PatchCore | PaDiM |\n|---|---:|---:|\n")
        for name, a, b in rows:
            stream.write(f"| {name} | {a:.6g} | {b:.6g} |\n")
    names = ["PatchCore", "PaDiM"]
    colors = ["#2766a4", "#dc8735"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    keys = ("auroc", "average_precision", "f1", "iou")
    x = np.arange(len(keys))
    for ax, level in zip(axes, ("image", "pixel")):
        for i, run in enumerate((pc, pd)):
            ax.bar(x + (i-.5)*.34, [run["metrics"][level][k] for k in keys],
                   width=.34, color=colors[i], label=names[i])
        ax.set(xticks=x, xticklabels=["AUROC", "AP", "F1", "IoU"], ylim=(0, 1.08),
               title=f"{level.capitalize()} validation")
        ax.legend()
    fig.savefig(output / "metrics.png", dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(1, 4, figsize=(12, 4), layout="constrained")
    for ax, label, values in zip(axes, ("Fit (s)", "CPU forward (ms)", "Artifact (MiB)", "Peak GPU allocated (MiB)"),
                                [[r["meta"]["total_s"] for r in (pc, pd)],
                                 [r["timing"]["forward_ms"]["mean_ms"] for r in (pc, pd)],
                                 [r["meta"]["artifact_bytes"]/2**20 for r in (pc, pd)],
                                 [r["meta"]["peak_allocated_bytes"]/2**20 for r in (pc, pd)]]):
        bars = ax.bar(names, values, color=colors)
        ax.bar_label(bars, fmt="%.1f")
        ax.set(title=label, ylim=(0, max(values)*1.16))
        ax.tick_params(axis="x", labelrotation=15)
    fig.savefig(output / "resources.png", dpi=150)
    plt.close(fig)
    truth = pc["raw"]["masks"].astype(bool)
    examples = {}
    for i, row in enumerate(data.rows):
        examples.setdefault(row["defect_type"], i)
    fig, axes = plt.subplots(len(examples), 6, figsize=(13, 2.5*len(examples)+.6),
                             squeeze=False, layout="constrained")
    for ax, title in zip(axes[0], ("Input", "Ground truth", "PatchCore heatmap", "PatchCore mask",
                                  "PaDiM heatmap", "PaDiM mask")):
        ax.set_title(title)
    summaries = []
    for r, i in enumerate(examples.values()):
        row = data.rows[i]
        with Image.open(data.root / row["image_path"]) as image:
            axes[r, 0].imshow(image.convert("RGB").resize((224, 224)))
        axes[r, 0].set_ylabel("/".join(row["sample_id"].split("/")[-2:]))
        axes[r, 1].imshow(truth[i], cmap="gray", vmin=0, vmax=1)
        record = dict(sample_id=row["sample_id"])
        for j, run in enumerate((pc, pd)):
            pred = run["masks"][i]
            axes[r, 2+2*j].imshow(run["raw"]["maps"][i], cmap="inferno")
            axes[r, 3+2*j].imshow(pred, cmap="gray", vmin=0, vmax=1)
            record[names[j]] = dict(fp=int((pred & ~truth[i]).sum()), fn=int((~pred & truth[i]).sum()),
                                    tp=int((pred & truth[i]).sum()))
        summaries.append(record)
    for ax in axes.flat:
        ax.set(xticks=[], yticks=[])
    fig.suptitle("Matching validation examples · per-image heatmap colors · raw-threshold binary masks")
    fig.savefig(output / "examples.png", dpi=150)
    plt.close(fig)
    (output / "examples.json").write_text(json.dumps(summaries, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for algorithm in ("patchcore", "padim"):
        for kind in ("model", "eval", "latency"):
            parser.add_argument(f"--{algorithm}-{kind}", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    compare(read_run(args.patchcore_model, args.patchcore_eval, args.patchcore_latency, "PatchCore"),
            read_run(args.padim_model, args.padim_eval, args.padim_latency, "PaDiM"), args.output)


if __name__ == "__main__":
    main()
