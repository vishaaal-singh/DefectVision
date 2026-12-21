"""Aggregate integrity metadata and plot only fitting and validation samples."""
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from scripts.splits import OUT, ROOT, REFERENCE, audit, inventory, generate
from scripts.verify_dataset import audit_category


def read(path):
    with Image.open(ROOT / path) as image:
        return np.array(image)


def main():
    dest = OUT.parent / "artifacts" / "eda"
    dest.mkdir(parents=True, exist_ok=True)
    summary = {}
    gallery, axes = plt.subplots(3, 4, figsize=(11, 9), layout="constrained")
    chart, (bars, dots) = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for i, category in enumerate(REFERENCE):
        with (OUT / f"{category}.csv").open(newline="") as f:
            rows = list(csv.DictReader(f))
        paths = inventory(category)
        audit(paths, rows)
        if rows != generate(paths):
            raise ValueError("Manifest differs from seed-42 assignment")
        stats = summary[category] = audit_category(category)
        fit = next(r for r in rows if r["split"] == "fit")
        defects = [r for r in rows if r["split"] == "validation" and r["label"] == "1"]
        areas, values = [], set()
        for r in defects:
            mask = read(r["mask_path"])
            values.update(np.unique(mask).tolist())
            areas.append(np.count_nonzero(mask) / mask.size)
        if values - {0, 1, 255} or min(areas) <= 0:
            raise ValueError(f"Unexpected validation masks for {category}")
        stats["validation_mask_values"] = sorted(values)
        stats["validation_defective_pixel_fraction"] = dict(
            count=len(areas), mean=float(np.mean(areas)), median=float(np.median(areas)),
            minimum=min(areas), maximum=max(areas))
        print(category, stats)
        example = defects[np.argsort(areas)[len(areas) // 2]]
        image = read(example["image_path"])
        if image.ndim == 2:
            image = np.repeat(image[..., None], 3, axis=2)
        mask = read(example["mask_path"]) > 0
        overlay = image.copy()
        overlay[mask] = image[mask] * 0.35 + np.array([255, 75, 30]) * 0.65
        for ax, data, title in zip(axes[i], [read(fit["image_path"]), image, mask, overlay],
                                   [category + " • fit", example["defect_type"], "Ground truth",
                                    f"Overlay • {mask.mean():.2%}"]):
            ax.imshow(data, cmap="gray", interpolation="nearest")
            ax.set_title(title.replace("_", " "))
            ax.axis("off")
        left = 0
        for split, color in zip(["fit", "validation", "test"], ["#225779", "#efaa42", "#6ab6ad"]):
            n = sum(r["split"] == split for r in rows)
            bars.barh(i, n, left=left, color=color, label=split if i == 0 else None)
            bars.text(left + n / 2, i, str(n), ha="center", va="center",
                      color="white" if not left else "black", fontsize=9)
            left += n
        dots.scatter(np.array(sorted(areas)) * 100, i + np.linspace(-.17, .17, len(areas)),
                     color="#225779", s=18, alpha=.8)
    for ax in (bars, dots):
        ax.set_yticks(range(3), [c.replace("_", " ").title() for c in REFERENCE])
        ax.invert_yaxis()
        ax.spines[["top", "right"]].set_visible(False)
    bars.set_title("Images by partition")
    bars.legend(ncols=3, loc="upper center", bbox_to_anchor=(.5, -.1))
    dots.set_xscale("log")
    dots.set_title("Defective validation images")
    dots.set_xlabel("Foreground pixels (% of image, log scale)")
    gallery.suptitle("Normal fitting samples and validation defects near the median mask area")
    gallery.savefig(dest / "examples.png", dpi=150)
    chart.savefig(dest / "composition.png", dpi=150)
    (dest / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
