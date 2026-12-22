"""Summarize verified PatchCore validation outputs across frozen categories."""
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
from src.categories import SPECS, frozen_rows


def compare(runs, output):
    summaries, examples = [], []
    for category, run in runs.items():
        fit, val = frozen_rows(category)
        raw = run["raw"]
        cal = run["calibration"]
        if (cal.experiment_id != SPECS[category]["experiment"]
                or run["meta"]["fit_ids"] != [r["sample_id"] for r in fit]
                or list(raw["sample_ids"]) != [r["sample_id"] for r in val]
                or raw["maps"].shape != (len(val), 224, 224) or raw["masks"].shape != raw["maps"].shape
                or not np.isfinite(raw["maps"]).all() or not np.isfinite(raw["scores"]).all()):
            raise ValueError("Unexpected frozen category artifact or validation geometry")
        np.testing.assert_array_equal(raw["labels"], [int(r["label"]) for r in val])
        truth = raw["masks"].astype(bool)
        pred = run["masks"].astype(bool)
        area = truth.sum((1, 2))
        tp = (truth & pred).sum((1, 2))
        fp = (~truth & pred).sum((1, 2))
        fn = (truth & ~pred).sum((1, 2))
        defect = np.flatnonzero(raw["labels"])
        if not np.all(area[defect] > 0):
            raise ValueError("A defective validation mask lost foreground")
        iou = tp[defect] / (tp[defect] + fp[defect] + fn[defect])
        choices = ((int(defect[iou.argmax()]), "Highest defective IoU"),
                   (int(defect[iou.argmin()]), "Lowest defective IoU"),
                   (int(np.flatnonzero(raw["labels"] == 0)[0]), "Normal example"))
        for index, label in choices:
            examples.append((category, val[index], label, raw["maps"][index], pred[index], truth[index],
                             dict(fp=int(fp[index]), fn=int(fn[index]), tp=int(tp[index]))))
        summary = dict(category=category, fit_count=len(fit), validation_count=len(val),
                       image_threshold=cal.image_threshold, pixel_threshold=cal.pixel_threshold,
                       median_defective_area_pixels=float(np.median(area[defect])),
                       min_defective_area_pixels=int(area[defect].min()),
                       median_defective_iou=float(np.median(iou)),
                       normal_fp_pixels=int(fp[raw["labels"] == 0].sum()))
        for level in ("image", "pixel"):
            summary.update({f"{level}_{k}": v for k, v in run["metrics"][level].items()})
        for key in ("total_s", "artifact_bytes", "bank_bytes", "peak_allocated_bytes", "peak_reserved_bytes"):
            summary[key] = run["meta"][key]
        for kind, stats in run["timing"].items():
            summary.update({f"cpu_{kind}_{key}": val for key, val in stats.items()})
        summary["per_defect"] = {
            kind: dict(count=len(ix), median_area_pixels=float(np.median(area[ix])),
                       fp=int(fp[ix].sum()), fn=int(fn[ix].sum()), tp=int(tp[ix].sum()))
            for kind in SPECS[category]["validation"]
            for ix in [[i for i, row in enumerate(val) if row["defect_type"] == kind]]
        }
        summaries.append(summary)
    output.mkdir(parents=True, exist_ok=False)
    (output / "comparison.json").write_text(json.dumps(summaries, indent=2, allow_nan=False))
    columns = [key for key in summaries[0] if key != "per_defect"]
    with (output / "comparison.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(summaries)
    with (output / "comparison.md").open("w", encoding="utf-8") as stream:
        stream.write("# PatchCore category validation comparison\n\nIndependent category-specific raw thresholds. "
                     "All models use the same WideResNet-50-2 configuration. Validation only.\n\n")
        stream.write("| Measurement | Bottle | Metal Nut | Screw |\n|---|---:|---:|---:|\n")
        for key in columns[1:]:
            values = [("-" if r[key] is None else f"{r[key]:.6g}") for r in summaries]
            stream.write(f"| {key} | {' | '.join(values)} |\n")
    names = ["Bottle", "Metal Nut", "Screw"]
    colors = ["#2766a4", "#dc8735", "#28a078"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    keys = ("auroc", "average_precision", "f1", "iou")
    x = np.arange(len(keys))
    for ax, level in zip(axes, ("image", "pixel")):
        for i, run in enumerate(summaries):
            ax.bar(x + (i-1)*.25, [run[f"{level}_{key}"] for key in keys],
                   width=.24, color=colors[i], label=names[i])
        ax.set(xticks=x, xticklabels=["AUROC", "AP", "F1", "IoU"], ylim=(0, 1.08),
               title=f"{level.capitalize()} validation")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3)
    fig.savefig(output / "metrics.png", dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(10, 4), layout="constrained")
    for ax, title, key, divisor in zip(axes, ("Fit time (s)", "CPU mean forward (ms)", "Peak allocated GPU (MiB)"),
                                      ("total_s", "cpu_forward_ms_mean_ms", "peak_allocated_bytes"), (1, 1, 2**20)):
        bars = ax.bar(names, [r[key]/divisor for r in summaries], color=colors)
        ax.bar_label(bars, fmt="%.1f")
        ax.set_title(title)
        ax.set_ylim(0, max(r[key]/divisor for r in summaries)*1.2)
        ax.tick_params(axis="x", labelrotation=20)
    fig.savefig(output / "resources.png", dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(len(examples), 4, figsize=(10, 2.3*len(examples)),
                             squeeze=False, layout="constrained")
    records = []
    for ax, title in zip(axes[0], ("Input", "Display-scaled heatmap", "Raw-threshold mask", "Ground truth")):
        ax.set_title(title)
    for i, (category, row, label, raw, pred, truth, counts) in enumerate(examples):
        with Image.open(Path("data/mvtec_ad") / row["image_path"]) as image:
            axes[i, 0].imshow(image.convert("RGB").resize((224, 224)))
        axes[i, 0].set_ylabel(f"{category}\n{label}\n{row['defect_type']}/{Path(row['image_path']).stem}")
        axes[i, 1].imshow(raw, cmap="inferno")
        axes[i, 2].imshow(pred, cmap="gray", vmin=0, vmax=1)
        axes[i, 3].imshow(truth, cmap="gray", vmin=0, vmax=1)
        records.append(dict(category=category, sample_id=row["sample_id"], selection=label, **counts))
    for ax in axes.flat:
        ax.set(xticks=[], yticks=[])
    fig.savefig(output / "examples.png", dpi=130)
    plt.close(fig)
    (output / "examples.json").write_text(json.dumps(records, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for category in SPECS:
        for kind in ("model", "eval", "latency"):
            parser.add_argument(f"--{category}-{kind}", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = vars(parser.parse_args())
    runs = {category: read_run(args[f"{category}_model"], args[f"{category}_eval"],
                               args[f"{category}_latency"], "PatchCore", category)
            for category in SPECS}
    compare(runs, args["output"])


if __name__ == "__main__":
    main()
