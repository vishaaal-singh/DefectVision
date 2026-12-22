"""Algorithm-aware checkpoint loading, including legacy PatchCore artifacts."""
import torch

from src import patchcore, padim


def reload_model(path, device="cpu", algorithm="patchcore"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    expected = {"patchcore": "PatchCore", "padim": "PaDiM"}[algorithm]
    if checkpoint.get("algorithm", "PatchCore") != expected:
        raise ValueError("Artifact does not match requested algorithm")
    return (patchcore if algorithm == "patchcore" else padim).restore(checkpoint, device)
