"""Benchmark verified full-model batch-1 validation inference on CPU."""
import json
import platform
from time import perf_counter

import numpy as np
import torch
from PIL import Image

from scripts.evaluate import load_patchcore_inputs, parse_args
from src.dataset import preprocess
from src.patchcore import sync


def summary(values):
    values = np.asarray(values, dtype=float)
    return dict(mean_ms=float(values.mean()), median_ms=float(np.median(values)),
                std_ms=float(values.std(ddof=0)), p95_ms=float(np.percentile(values, 95)))


@torch.inference_mode()
def measure(model, path, device):
    sync(device)
    start = perf_counter()
    with Image.open(path) as image:
        tensor = preprocess(image).unsqueeze(0).to(device)
    sync(device)
    prepared = perf_counter()
    result = model(tensor)
    sync(device)
    forwarded = perf_counter()
    score = result.pred_score.item()
    raw = result.anomaly_map.cpu().numpy()
    finished = perf_counter()
    if raw.shape != (1, 1, 224, 224) or not np.isfinite(score) or not np.isfinite(raw).all():
        raise ValueError("Invalid benchmark prediction")
    return dict(preprocess_ms=(prepared-start)*1000, forward_ms=(forwarded-prepared)*1000,
                end_to_end_ms=(finished-start)*1000)


def main():
    args = parse_args()
    torch.set_num_threads(4)
    data, model, identity = load_patchcore_inputs(args)
    warmup, repetitions = 5, 2
    for row in data.rows[:warmup]:
        measure(model, data.root / row["image_path"], args.device)
    samples = []
    for _ in range(repetitions):
        for row in data.rows:
            samples.append(dict(sample_id=row["sample_id"],
                                **measure(model, data.root / row["image_path"], args.device)))
    report = dict(identity=identity, device=args.device, python=platform.python_version(),
                  torch=torch.__version__, threads=torch.get_num_threads(), batch_size=1,
                  warmup_iterations=warmup, measured_iterations=len(samples),
                  preprocessing="Image open, decode, resize, normalize, and device transfer",
                  end_to_end="Image open through raw score and map materialization; excludes plotting and disk output",
                  statistics={key: summary([sample[key] for sample in samples])
                              for key in ("preprocess_ms", "forward_ms", "end_to_end_ms")},
                  samples=samples)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "latency.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(json.dumps({k: v for k, v in report.items() if k != "samples"}, indent=2))


if __name__ == "__main__":
    main()
