"""Versioned JSON contract for validation-only calibration."""
import json
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from src.evaluation import classify, validation_only


@dataclass(frozen=True)
class Calibration:
    algorithm: str
    category: str
    experiment_id: str
    model_sha256: str
    manifest_sha256: str
    sample_count: int
    image_threshold: float
    pixel_threshold: float
    versions: dict[str, str]
    split: str = "validation"
    resolution: tuple[int, int] = (224, 224)
    method: str = "max_f1"
    tie_break: str = "lowest_threshold"
    comparison: str = ">="
    schema_version: int = 1
    created_utc: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    validation_metrics: dict | None = None
    config_sha256: str | None = None

    def __post_init__(self):
        validation_only(self.split)
        if (self.schema_version != 1 or tuple(self.resolution) != (224, 224)
                or self.method != "max_f1" or self.tie_break != "lowest_threshold"
                or self.comparison != ">=" or type(self.sample_count) is not int
                or self.sample_count < 1 or not isinstance(self.versions, dict) or not self.versions):
            raise ValueError("Invalid calibration policy or metadata")
        for value in (self.algorithm, self.category, self.experiment_id, *self.versions.values()):
            if not isinstance(value, str) or not value.strip():
                raise ValueError("Missing calibration metadata")
        if datetime.fromisoformat(self.created_utc).tzinfo is None:
            raise ValueError("Timestamp requires a time zone")
        for digest in (self.model_sha256, self.manifest_sha256):
            if not re.fullmatch("[0-9a-f]{64}", digest):
                raise ValueError("Invalid SHA-256")
        if self.config_sha256 is not None and not re.fullmatch("[0-9a-f]{64}", self.config_sha256):
            raise ValueError("Invalid configuration fingerprint")
        for threshold in (self.image_threshold, self.pixel_threshold):
            classify([0.], threshold)
        if self.validation_metrics is not None:
            if set(self.validation_metrics) != {"image", "pixel", "selection"}:
                raise ValueError("Invalid validation metrics")
            json.dumps(self.validation_metrics, allow_nan=False)

    def save(self, path):
        payload = asdict(self)
        if self.validation_metrics is None:
            payload.pop("validation_metrics")
        if self.config_sha256 is None:
            payload.pop("config_sha256")
        with Path(path).open("x", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, allow_nan=False)

    @classmethod
    def load(cls, path, *, model_sha256, manifest_sha256, category=None, config_sha256=None):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if set(data) | {"validation_metrics", "config_sha256"} != set(cls.__dataclass_fields__):
            raise ValueError("Unexpected calibration fields")
        data["resolution"] = tuple(data["resolution"])
        result = cls(**data)
        if (model_sha256, manifest_sha256) != (result.model_sha256, result.manifest_sha256):
            raise ValueError("Model or manifest fingerprint mismatch")
        if category is not None and result.category != category:
            raise ValueError("Calibration category mismatch")
        if config_sha256 is not None and result.config_sha256 != config_sha256:
            raise ValueError("Calibration configuration fingerprint mismatch")
        return result

    def apply(self, scores, maps):
        if np.shape(maps)[-2:] != self.resolution:
            raise ValueError("Calibration resolution mismatch")
        return classify(scores, self.image_threshold), classify(maps, self.pixel_threshold)
