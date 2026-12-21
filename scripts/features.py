"""CPU-only feature diagnostic. Never call PatchcoreModel.forward here."""
import json
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from anomalib.models.image.patchcore.torch_model import PatchcoreModel
from PIL import Image

from src.dataset import ManifestDataset, OUT

DEST = OUT.parent / "artifacts" / "features"


def load_backbone():
    model = PatchcoreModel(layers=["layer2", "layer3"], backbone="wide_resnet50_2",
                           pre_trained=True)
    return model.eval().requires_grad_(False)


@torch.inference_mode()
def extract(model, x):
    start = perf_counter()
    features = model.feature_extractor(x)
    elapsed = perf_counter() - start
    pooled = {name: model.feature_pooler(value) for name, value in features.items()}
    grid = model.generate_embedding(pooled)
    return features, grid, model.reshape_embedding(grid), elapsed


def plot(path, features):
    fig, axes = plt.subplots(2, 4, figsize=(11, 5.8), layout="constrained")
    with Image.open(path) as image:
        axes[0, 0].imshow(image)
    axes[0, 0].set_title("Bottle • normal fit")
    axes[1, 0].text(.05, .6, "Top three channels\nby spatial mean\n\nIndependent scales\nDark = low\nGold = high",
                    transform=axes[1, 0].transAxes, va="center")
    for row, (name, values) in enumerate(features.items()):
        indices = values[0].mean((1, 2)).argsort(descending=True, stable=True)[:3]
        for ax, channel in zip(axes[row, 1:], indices):
            ax.imshow(values[0, channel], cmap="magma", interpolation="nearest")
            ax.set_title(f"{name} • channel {channel.item()}")
    for ax in axes.flat:
        ax.axis("off")
    fig.suptitle("WideResNet-50-2   /   Intermediate CNN activations", fontsize=16)
    fig.savefig(DEST / "activations.png", dpi=140)
    plt.close(fig)


def storage(images, flat):
    count = images * len(flat)
    return {ratio: {"rows": int(count * ratio),
                    "bytes": int(count * ratio) * flat.shape[1] * flat.element_size()}
            for ratio in (1, .01, .05, .10, .20)}


def main():
    torch.set_num_threads(4)
    data = ManifestDataset("bottle", "fit")
    start = perf_counter()
    model = load_backbone()
    report = dict(load_seconds=perf_counter() - start, threads=torch.get_num_threads(),
                  parameters=sum(p.numel() for p in model.feature_extractor.parameters()),
                  trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
                  runs=[])
    if report["trainable"] or model.training:
        raise RuntimeError("Backbone must be frozen")
    DEST.mkdir(exist_ok=True, parents=True)
    for i in range(2):
        sample = data[i]
        x = sample.image.unsqueeze(0)
        features, grid, flat, elapsed = extract(model, x)
        run = dict(sample=data.rows[i]["sample_id"], seconds=elapsed, device=str(x.device),
                   input=list(x.shape), dtype=str(x.dtype), grid=list(grid.shape),
                   flat=list(flat.shape))
        for key, value in features.items():
            run[key] = dict(shape=list(value.shape), dtype=str(value.dtype),
                            finite=torch.isfinite(value).all().item(), minimum=value.min().item(),
                            maximum=value.max().item(), mean=value.mean().item(),
                            std=value.std(correction=0).item())
        if not all(torch.isfinite(t).all() for t in [*features.values(), flat]):
            raise ValueError("Nonfinite activations")
        report["runs"].append(run)
        if i == 0:
            report["theoretical_storage"] = storage(len(data), flat)
            plot(sample.image_path, features)
    print(report)
    (DEST / "diagnostic.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
