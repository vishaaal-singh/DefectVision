"""Validation plots. Heatmap scaling is strictly display-only."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay, roc_curve

from src.evaluation import classify, paired, threshold_curve


def curves(axes, labels, scores, threshold, level):
    y, s = paired(labels, scores, pixel=level == "Pixel")
    t, precision, recall, f1 = threshold_curve(y, s)
    fpr, tpr, _ = roc_curve(y, s)
    axes[0].plot(fpr, tpr)
    axes[0].plot([0, 1], [0, 1], "--", color="gray")
    axes[0].set(title=f"{level} ROC", xlabel="False positive rate", ylabel="Recall")
    axes[1].step(np.r_[recall, 0], np.r_[precision, 1], where="post")
    axes[1].axhline(y.mean(), ls="--", color="gray")
    axes[1].set(title=f"{level} precision–recall", xlabel="Recall", ylabel="Precision")
    for values, label in [(precision, "Precision"), (recall, "Recall"), (f1, "F1")]:
        axes[2].plot(t, values, label=label)
    axes[2].axvline(threshold, color="black", ls=":")
    axes[2].set(title=f"{level} threshold selection", xlabel="Raw threshold", ylim=(-.03, 1.03))
    axes[2].legend(fontsize=8)


def plot_metrics(folder, labels, scores, masks, maps, calibration):
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), layout="constrained")
    curves(axes[0], labels, scores, calibration.image_threshold, "Image")
    curves(axes[1], masks, maps, calibration.pixel_threshold, "Pixel")
    fig.savefig(folder / "curves.png", dpi=130)
    plt.close(fig)
    fig, (dist, matrix) = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    names = ["Normal", "Defective"]
    for i, name in enumerate(names):
        points = scores[labels == i]
        dist.scatter(points, np.full(len(points), i), alpha=.7)
    dist.axvline(calibration.image_threshold, color="black", ls=":", label="Validation threshold")
    dist.set(yticks=[0, 1], yticklabels=names, xlabel="Raw score", ylim=(-.5, 1.5),
             title="Validation image scores")
    dist.legend()
    ConfusionMatrixDisplay.from_predictions(labels, classify(scores, calibration.image_threshold),
                                           labels=[0, 1], display_labels=names,
                                           colorbar=False, cmap="Blues", ax=matrix)
    fig.savefig(folder / "images.png", dpi=130)
    plt.close(fig)


def plot_examples(path, images, maps, masks, threshold, sample_ids, split_label="Validation"):
    predicted = classify(maps, threshold)
    fig, axes = plt.subplots(len(images), 5, figsize=(12, 2.5 * len(images) + .7),
                             squeeze=False, layout="constrained")
    for i, image in enumerate(images):
        axes[i, 0].imshow(image)
        axes[i, 0].set_ylabel(" / ".join(sample_ids[i].split("/")[-2:]))
        axes[i, 1].imshow(maps[i], cmap="inferno")
        axes[i, 2].imshow(image)
        axes[i, 2].imshow(maps[i], cmap="inferno", alpha=.45)
        for j, values in enumerate((predicted[i], masks[i]), start=3):
            axes[i, j].imshow(values, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    for ax, name in zip(axes[0], ["Input", "Anomaly heatmap", "Overlay", "Predicted mask", "Ground truth"]):
        ax.set_title(name)
    for ax in axes.flat:
        ax.set(xticks=[], yticks=[])
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.suptitle(f"{split_label} • per-image heatmap colors for display only • masks use raw thresholds")
    fig.savefig(path, dpi=130)
    plt.close(fig)
