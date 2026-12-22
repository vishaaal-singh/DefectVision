"""Raw predictions for validation samples or one external image."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from src.dataset import ROOT, SIZE
from src.patchcore import infer, partition
from src.model_io import reload_model
from src.categories import SPECS


def examples(data):
    result = []
    for kind in sorted({row["defect_type"] for row in data.rows}):
        matches = [r for r in data.rows if r["defect_type"] == kind]
        result.extend(matches[:2 if kind == "good" else 1])
    return result


def single(path, data):
    path = path.resolve()
    for row in data.rows:
        if path == (data.root / row["image_path"]).resolve():
            return row
    if any(path.is_relative_to(root.resolve()) for root in (ROOT, data.root)) or "test" in path.parts:
        raise ValueError("Dataset input must be a frozen validation image")
    return dict(sample_id=path.stem, image_path=str(path), label=None, defect_type="external")


def draw(axes, image, raw, row, root, score):
    rgb = image.convert("RGB").resize(SIZE, Image.Resampling.BILINEAR)
    display = (raw - raw.min()) / max(float(np.ptp(raw)), 1e-12)
    axes[0].imshow(rgb)
    axes[0].set_ylabel(row["defect_type"].replace("_", " ") + f"\n{score:.3f}", rotation=0,
                       ha="right", va="center")
    axes[1].imshow(display, cmap="inferno", vmin=0, vmax=1)
    axes[2].imshow(rgb)
    axes[2].imshow(display, cmap="inferno", alpha=.5, vmin=0, vmax=1)
    if row.get("mask_path"):
        with Image.open(root / row["mask_path"]) as mask:
            axes[3].imshow(mask.resize(SIZE, Image.Resampling.NEAREST), cmap="gray", vmin=0, vmax=255)
    elif row["label"] == "0":
        axes[3].imshow(np.zeros(SIZE), cmap="gray", vmin=0, vmax=1)
    else:
        axes[3].text(.5, .5, "Unavailable", ha="center")
    for ax in axes:
        ax.set(xticks=[], yticks=[])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("artifact", type=Path)
    parser.add_argument("--algorithm", choices=["patchcore", "padim"], default="patchcore")
    parser.add_argument("--category", choices=SPECS)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--validation", action="store_true")
    group.add_argument("--image", type=Path)
    parser.add_argument("--plot", action="store_true")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--root")
    parser.add_argument("--manifests")
    args = parser.parse_args()
    torch.set_num_threads(4)
    model, cfg = reload_model(args.artifact, args.device, args.algorithm)
    if args.category is not None and cfg["category"] != args.category:
        raise ValueError("Artifact category does not match requested category")
    for key in ("root", "manifests"):
        if getattr(args, key):
            cfg[key] = getattr(args, key)
    data, _ = partition(cfg, "validation")
    rows = examples(data) if args.validation else [single(args.image, data)]
    out = args.output or args.artifact.parent / ("validation" if args.validation else "single")
    out.mkdir(parents=True, exist_ok=True)
    if args.plot:
        fig, axes = plt.subplots(len(rows), 4, figsize=(10, 2.2*len(rows)+1),
                                 squeeze=False, layout="constrained")
        for ax, title in zip(axes[0], ["Input", "Anomaly map", "Overlay", "Ground truth"]):
            ax.set_title(title)
        fig.suptitle(f"{cfg.get('algorithm', 'PatchCore')}  /  raw scores  •  per-image min–max colors for display only")
    results = []
    for i, row in enumerate(rows):
        with Image.open(data.root / row["image_path"]) as image:
            score, raw, ms = infer(model, image)
            name = f"map_{i}.npy"
            np.save(out / name, raw)
            results.append(dict(sample_id=row["sample_id"], label=int(row["label"]) if row["label"] else None,
                                defect_type=row["defect_type"], score=score, latency_ms=ms,
                                shape=list(raw.shape), minimum=float(raw.min()), maximum=float(raw.max()),
                                finite=True, map_file=name))
            if args.plot:
                draw(axes[i], image, raw[0, 0], row, data.root, score)
    (out / "predictions.json").write_text(json.dumps(results, indent=2))
    if args.plot:
        fig.savefig(out / "overview.png", dpi=140)
    print(results)


if __name__ == "__main__":
    main()
