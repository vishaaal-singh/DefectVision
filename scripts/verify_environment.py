"""Check the local CPU environment without loading weights or data."""

import inspect
import sys
from importlib.metadata import version
from pathlib import Path


def main() -> None:
    print(sys.executable, sys.version)
    if Path(sys.prefix).resolve() != Path(__file__).resolve().parents[1] / ".venv":
        raise RuntimeError("Run with the project .venv interpreter")
    if sys.version_info[:2] != (3, 11):
        raise RuntimeError("Expected Python 3.11")

    import numpy as np
    import torch
    import torchvision

    print("torch", torch.__version__, "torchvision", torchvision.__version__)
    print("numpy", np.__version__, "anomalib", version("anomalib"))
    print("CUDA available", torch.cuda.is_available())
    expected = {"torch": "2.6.0+cpu", "torchvision": "0.21.0+cpu", "anomalib": "2.1.0"}
    for name, pin in expected.items():
        if version(name) != pin:
            raise RuntimeError(f"Expected {name}=={pin}")
    x = torch.arange(6).reshape(2, 3)
    np.testing.assert_array_equal((x @ x.T).numpy(), [[5, 14], [14, 50]])
    print("CPU matrix multiplication passed")

    from anomalib.data import MVTecAD
    from anomalib.engine import Engine
    from anomalib.models import Padim, Patchcore

    for api in (Patchcore, Padim, Engine, MVTecAD):
        print(api.__name__, inspect.signature(api))


if __name__ == "__main__":
    main()
