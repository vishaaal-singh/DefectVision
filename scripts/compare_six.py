"""Compare the six verified full validation runs from their saved artifacts."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts.compare_bottle import read_run
from src.categories import SPECS, frozen_rows


def compare(root, output):
    paths = {
        ("bottle", "PatchCore"): "phase7h-retrieved/full",
        ("bottle", "PaDiM"): "phase10b-retrieved/full",
        ("metal_nut", "PatchCore"): "phase11a-retrieved/metal_nut/full",
        ("screw", "PatchCore"): "phase11a-retrieved/screw/full",
        ("metal_nut", "PaDiM"): "phase11b-retrieved/metal_nut/full",
        ("screw", "PaDiM"): "phase11b-retrieved/screw/full",
    }
    results = []
    for category, spec in SPECS.items():
        fit, validation = frozen_rows(category)
        truth = None
        for algorithm in ("PatchCore", "PaDiM"):
            experiment = spec["experiment"] if algorithm == "PatchCore" else spec["experiment"].replace("-PC-", "-PD-")
            folder = root / "evaluation" / experiment
            latency = folder.with_name(experiment + ("-latency-repeat" if experiment == "BTL-PC-BASE-001" else "-latency"))
            run = read_run(root / paths[category, algorithm] / "model.pt", folder, latency / "latency.json", algorithm, category)
            meta, raw, cal = run["meta"], run["raw"], run["calibration"]
            if (cal.experiment_id != experiment or meta["fit_ids"] != [r["sample_id"] for r in fit]
                    or list(raw["sample_ids"]) != [r["sample_id"] for r in validation]
                    or raw["maps"].shape != (len(validation), 224, 224)
                    or raw["masks"].shape != raw["maps"].shape):
                raise ValueError("Frozen category identity or geometry mismatch")
            np.testing.assert_array_equal(raw["labels"], [int(r["label"]) for r in validation])
            if truth is None:
                truth = raw["masks"]
            else:
                np.testing.assert_array_equal(truth, raw["masks"])
            row = dict(category=category, algorithm=algorithm, experiment=experiment,
                       fit_images=len(fit), validation_images=len(validation),
                       image_threshold=cal.image_threshold, pixel_threshold=cal.pixel_threshold)
            for level in ("image", "pixel"):
                row.update({f"{level}_{key}": val for key, val in run["metrics"][level].items()})
            for key in ("total_s", "artifact_bytes", "peak_allocated_bytes", "peak_reserved_bytes"):
                row[key] = meta[key]
            row["statistics_bytes"] = meta["bank_bytes"] if algorithm == "PatchCore" else (np.prod(meta["mean"]) + np.prod(meta["inv_covariance"])).item()*4
            for kind, stats in run["timing"].items():
                row.update({f"{kind}_{key}": val for key, val in stats.items()})
            results.append(row)
    output.mkdir(parents=True, exist_ok=False)
    (output / "comparison.json").write_text(json.dumps(results, indent=2, allow_nan=False))
    with (output / "comparison.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    with (output / "comparison.md").open("w", encoding="utf-8") as stream:
        stream.write("# Six-model validation comparison\n\nIndependent category/model thresholds. "
                     "PatchCore uses WideResNet-50-2 and PaDiM uses ResNet-18. "
                     "All pairs share the frozen category fitting and validation inventories.\n\n"
                     "| Category | Model | Image AUROC | Image F1 | Pixel AUROC | Pixel AP | Pixel F1 | Pixel IoU | Fit s | CPU forward ms |\n"
                     "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|\n")
        for row in results:
            keys = ("image_auroc","image_f1","pixel_auroc","pixel_average_precision","pixel_f1","pixel_iou","total_s","forward_ms_mean_ms")
            stream.write(f"| {row['category']} | {row['algorithm']} | "+" | ".join(f"{row[k]:.4g}" for k in keys)+" |\n")
    x = np.arange(3)
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), layout="constrained")
    for ax, key, title in zip(axes.flat, ("image_auroc", "pixel_auroc", "pixel_average_precision", "pixel_f1", "total_s", "forward_ms_mean_ms"),
                              ("Image AUROC", "Pixel AUROC", "Pixel AP", "Pixel F1", "Fitting (s)", "CPU forward (ms)")):
        for i, algorithm in enumerate(("PatchCore", "PaDiM")):
            values = [r[key] for r in results if r["algorithm"] == algorithm]
            bars = ax.bar(x + (i-.5)*.36, values, width=.35, label=algorithm)
            ax.bar_label(bars, fmt="%.3g", fontsize=8)
        ax.set(xticks=x, xticklabels=["Bottle", "Metal Nut", "Screw"], title=title)
        ax.set_ylim(0, 1.15 if key in ("image_auroc","pixel_auroc","pixel_average_precision","pixel_f1") else max(r[key] for r in results)*1.2)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2)
    fig.savefig(output / "metrics.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("artifacts"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    compare(args.root, args.output)
