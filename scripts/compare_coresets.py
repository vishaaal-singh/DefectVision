"""Compare the verified Bottle validation runs across four coreset ratios."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from scripts.compare_bottle import read_run
from src.categories import frozen_rows
from src.patchcore import ABLATION_RATIOS


def compare(root, output):
    experiments = {**ABLATION_RATIOS, "BTL-PC-BASE-001": .10}
    fit, validation = frozen_rows("bottle")
    rows, runs = [], []
    for experiment, ratio in sorted(experiments.items(), key=lambda item: item[1]):
        reference = experiment == "BTL-PC-BASE-001"
        model = root / ("phase7h-retrieved/full/model.pt" if reference else f"phase12-retrieved/{experiment}/full/model.pt")
        folder = root / "evaluation" / experiment
        latency = folder.with_name(experiment + ("-latency-repeat" if reference else "-latency"))
        run = read_run(model, folder, latency / "latency.json", "PatchCore")
        meta, raw, cal = run["meta"], run["raw"], run["calibration"]
        if (meta["config"]["ratio"] != ratio or cal.experiment_id != experiment
                or (not reference and (meta["experiment_id"] != experiment or cal.config_sha256 != meta["config_sha256"]))
                or meta["fit_ids"] != [r["sample_id"] for r in fit]
                or list(raw["sample_ids"]) != [r["sample_id"] for r in validation]
                or meta["bank"] != [int(209*784*ratio), 1536]
                or raw["maps"].shape != (21, 224, 224) or raw["masks"].shape != raw["maps"].shape):
            raise ValueError("Unexpected ablation identity or tensor geometry")
        np.testing.assert_array_equal(raw["labels"], [int(r["label"]) for r in validation])
        if runs:
            np.testing.assert_array_equal(raw["masks"], runs[0]["raw"]["masks"])
        row = dict(experiment=experiment, ratio=ratio, image_threshold=cal.image_threshold,
                   pixel_threshold=cal.pixel_threshold, bank_rows=meta["bank"][0])
        for level in ("image", "pixel"):
            row.update({f"{level}_{k}": v for k, v in run["metrics"][level].items()})
        for key in ("setup_s", "collection_s", "projection_s", "sampling_s", "total_s", "bank_bytes",
                    "artifact_bytes", "peak_allocated_bytes", "peak_reserved_bytes"):
            row[key] = meta[key]
        for kind, stats in run["timing"].items():
            row.update({f"{kind}_{key}": val for key, val in stats.items()})
        rows.append(row)
        runs.append(run)
    output.mkdir(parents=True, exist_ok=False)
    (output / "comparison.json").write_text(json.dumps(rows, indent=2, allow_nan=False))
    with (output / "comparison.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    with (output / "comparison.md").open("w", encoding="utf-8") as stream:
        stream.write("# Bottle coreset ablation\n\nSame 209 fitting and 21 validation IDs; independent maximum-F1 thresholds.\n\n")
        stream.write("| Coreset | Image AUROC | Image AP | Image F1 | Pixel AUROC | Pixel AP | Pixel F1 | Pixel IoU | Fit s | CPU forward ms | Bank MiB |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n")
        keys = ("image_auroc", "image_average_precision", "image_f1", "pixel_auroc", "pixel_average_precision",
                "pixel_f1", "pixel_iou", "total_s", "forward_ms_mean_ms")
        for r in rows:
            stream.write(f"| {100*r['ratio']:.0f}% | "+" | ".join(f"{r[k]:.4g}" for k in keys)+f" | {r['bank_bytes']/2**20:.2f} |\n")
    ratios = [100*r["ratio"] for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for ax, level in zip(axes, ("image", "pixel")):
        for metric in ("auroc", "average_precision", "f1", "iou"):
            ax.plot(ratios, [r[f"{level}_{metric}"] for r in rows], "o-", label=metric.replace("_", " ").upper())
        ax.set(title=f"{level.capitalize()} validation", xlabel="Coreset (%)", xticks=ratios, ylim=(0, 1.05))
        ax.legend(loc="lower right", fontsize=8)
    fig.savefig(output / "metrics.png", dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    for label, key in (("Forward mean", "forward_ms_mean_ms"), ("Forward P95", "forward_ms_p95_ms"),
                       ("End-to-end mean", "end_to_end_ms_mean_ms"), ("End-to-end P95", "end_to_end_ms_p95_ms")):
        ax.plot(ratios, [r[key] for r in rows], "o-", label=label)
    ax.set(xlabel="Coreset (%)", ylabel="CPU latency (ms)", xticks=ratios, ylim=(0, None))
    ax.legend()
    fig.savefig(output / "latency.png", dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for ax, title, keys in ((axes[0], "Saved sizes", ("bank_bytes", "artifact_bytes")),
                            (axes[1], "Peak GPU fitting memory", ("peak_allocated_bytes", "peak_reserved_bytes"))):
        for key in keys:
            ax.plot(ratios, [r[key]/2**20 for r in rows], "o-", label=key.removesuffix("_bytes").replace("_", " "))
        ax.set(title=title, xlabel="Coreset (%)", ylabel="MiB", xticks=ratios, ylim=(0, None))
        ax.legend()
    fig.savefig(output / "memory.png", dpi=150)
    plt.close(fig)
    examples = {}
    for index, row in enumerate(validation):
        examples.setdefault(row["defect_type"], index)
    fig, axes = plt.subplots(len(examples), 10, figsize=(17, 2.2*len(examples)), squeeze=False, layout="constrained")
    titles = ["Input", "Ground truth"] + [f"{r:.0f}% {kind}" for r in ratios for kind in ("map", "mask")]
    for ax, title in zip(axes[0], titles):
        ax.set_title(title, fontsize=10)
    for i, index in enumerate(examples.values()):
        row = validation[index]
        with Image.open(Path("data/mvtec_ad") / row["image_path"]) as image:
            axes[i, 0].imshow(image.convert("RGB").resize((224, 224)))
        axes[i, 0].set_ylabel(row["sample_id"].split("/")[-2] + "/" + row["sample_id"].split("/")[-1])
        axes[i, 1].imshow(runs[0]["raw"]["masks"][index], cmap="gray", vmin=0, vmax=1)
        for j, run in enumerate(runs):
            axes[i, 2+2*j].imshow(run["raw"]["maps"][index], cmap="inferno")
            axes[i, 3+2*j].imshow(run["masks"][index], cmap="gray", vmin=0, vmax=1)
    for ax in axes.flat:
        ax.set(xticks=[], yticks=[])
    fig.suptitle("Identical validation images · per-image heatmap colors · raw-threshold masks")
    fig.savefig(output / "examples.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("artifacts"))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    compare(args.root, args.output)
