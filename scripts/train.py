"""Fit from the frozen train/good manifest only."""
import argparse
import hashlib
import json
import os
import platform
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.patchcore import CONFIG, config, fit, infer, partition, reload_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=CONFIG)
    parser.add_argument("--smoke", action="store_true")
    for name in ("category", "device", "root", "manifests", "output"):
        parser.add_argument("--" + name)
    args = vars(parser.parse_args())
    smoke = args.pop("smoke")
    cfg = config(args.pop("config"), smoke, **args)
    out = Path(cfg["output"]) / cfg["category"] / ("smoke" if smoke else "full")
    out.mkdir(parents=True, exist_ok=True)
    artifact = out / "model.pt"
    if artifact.exists():
        raise FileExistsError("Choose a fresh --output directory")
    if cfg["device"] == "cuda":
        from hpc.verify_inputs import REVISION, verify

        if os.environ.get("HF_HUB_OFFLINE") != "1":
            raise RuntimeError("Set HF_HUB_OFFLINE=1 to use verified cached weights")
        verify()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    model, meta = fit(cfg)
    meta["config_sha256"] = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()
    if cfg["device"] == "cuda":
        torch.cuda.synchronize()
        meta.update(gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda,
                    weight_revision=REVISION, git_commit=os.environ.get("DEFECTVISION_COMMIT"),
                    peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                    peak_reserved_bytes=torch.cuda.max_memory_reserved())
    meta.update(algorithm="PatchCore", config=cfg, python=platform.python_version(),
                versions={p: version(p) for p in ("torch", "torchvision", "timm", "anomalib", "numpy", "pillow")},
                format="torch state_dict with config and memory_bank", smoke=smoke)
    torch.save(dict(config=cfg, bank=meta["bank"], state=model.state_dict()), artifact)
    meta["artifact_bytes"] = artifact.stat().st_size
    if smoke:
        validation, _ = partition(cfg, "validation")
        row = validation.rows[0]
        with Image.open(validation.root / row["image_path"]) as image:
            score, raw, _ = infer(model, image)
            del model
            restored, _ = reload_model(artifact, cfg["device"])
            other, other_raw, _ = infer(restored, image)
        meta["reload"] = dict(sample=row["sample_id"], score_delta=abs(score-other),
                              max_map_delta=float(np.abs(raw-other_raw).max()), atol=1e-6, rtol=0)
        np.testing.assert_allclose(score, other, atol=1e-6, rtol=0)
        np.testing.assert_allclose(raw, other_raw, atol=1e-6, rtol=0)
    (out / "metadata.json").write_text(json.dumps(meta, indent=2))
    print(meta)


if __name__ == "__main__":
    main()
