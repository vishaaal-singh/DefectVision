"""Model-independent metrics in raw score units. Undefined ratios return None."""
import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score


def validation_only(split):
    if split != "validation":
        raise ValueError("Only validation is enabled")


def paired(labels, scores, pixel=False):
    y, s = np.asarray(labels), np.asarray(scores)
    if not y.size or y.shape != s.shape or y.ndim not in ((2, 3) if pixel else (1,)):
        raise ValueError("Expected matching nonempty vectors or HxW / NxHxW pixel arrays")
    if (y.dtype.kind not in "biuf" or s.dtype.kind not in "iuf"
            or not np.isin(y, [0, 1]).all() or not np.isfinite(s).all()):
        raise ValueError("Expected binary truth and finite real scores")
    return y.ravel().astype(bool, copy=False), s.ravel().astype(float, copy=False)


def classify(scores, threshold):
    s = np.asarray(scores)
    if (type(threshold) not in (int, float) and not isinstance(threshold, (np.integer, np.floating))
            or not np.isfinite(threshold) or not np.isfinite(s).all()):
        raise ValueError("Expected finite scores and threshold")
    return s.astype(float, copy=False) >= threshold


def ratio(n, d):
    return n / d if d else None


def _metrics(y, s, threshold):
    pred = classify(s, threshold)
    tp = int((pred & y).sum())
    fp = int(pred.sum()) - tp
    fn = int(y.sum()) - tp
    tn = y.size - tp - fp - fn
    both = 0 < tp + fn < y.size
    return dict(auroc=float(roc_auc_score(y, s)) if both else None,
                average_precision=float(average_precision_score(y, s)) if both else None,
                precision=ratio(tp, tp + fp), recall=ratio(tp, tp + fn),
                f1=ratio(2 * tp, 2 * tp + fp + fn), iou=ratio(tp, tp + fp + fn),
                accuracy=(tp + tn) / y.size, fpr=ratio(fp, fp + tn), fnr=ratio(fn, fn + tp),
                tp=tp, tn=tn, fp=fp, fn=fn)


def image_metrics(labels, scores, threshold):
    return _metrics(*paired(labels, scores), threshold)


def pixel_metrics(masks, maps, threshold):
    """Micro-average over every pixel, including all background in good samples."""
    return _metrics(*paired(masks, maps, pixel=True), threshold)


def threshold_curve(y, s):
    if not y.any() or y.all():
        raise ValueError("Threshold selection requires both classes")
    precision, recall, thresholds = precision_recall_curve(y, s, drop_intermediate=False)
    # The final PR endpoint has no threshold. Compute F1 from counts so
    # mathematically equal fractions tie even if P and R round differently.
    precision, recall = precision[:-1], recall[:-1]
    positives = int(y.sum())
    tp = np.rint(recall * positives).astype(np.int64)
    predicted = len(s) - np.searchsorted(np.sort(s), thresholds)
    return thresholds, precision, recall, 2 * tp / (predicted + positives)


def _select(y, s):
    t, p, r, f = threshold_curve(y, s)
    i = int(f.argmax())  # ascending candidates, first maximum
    return dict(threshold=float(t[i]), f1=float(f[i]), precision=float(p[i]),
                recall=float(r[i]), candidates=len(t), ties=int((f == f[i]).sum()),
                positives=int(y.sum()), observations=y.size)


def select_image_threshold(labels, scores, *, split):
    validation_only(split)
    return _select(*paired(labels, scores))


def select_pixel_threshold(masks, maps, *, split):
    validation_only(split)
    return _select(*paired(masks, maps, pixel=True))
