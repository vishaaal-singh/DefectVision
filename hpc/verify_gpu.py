"""Run inside a scheduler GPU allocation only."""
import platform
import sys
from importlib.metadata import version

import torch
import torchvision
from anomalib.data import ImageBatch
from anomalib.models.image.patchcore.torch_model import PatchcoreModel


def main():
    print("Python", platform.python_version(), ImageBatch.__name__, PatchcoreModel.__name__)
    print("torchvision", torchvision.__version__)
    if sys.version_info[:2] != (3, 11):
        raise RuntimeError("Expected Python 3.11")
    for package, required in {"torch": "2.6.0", "torchvision": "0.21.0",
                              "anomalib": "2.1.0", "timm": "1.0.32"}.items():
        actual = version(package)
        print(package, actual)
        if actual.split("+")[0] != required:
            raise RuntimeError(f"Expected {package} {required}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    props = torch.cuda.get_device_properties(0)
    print("GPU", props.name, "memory bytes", props.total_memory, "CUDA", torch.version.cuda)
    x = torch.arange(6, device="cuda", dtype=torch.float32).view(2, 3)
    torch.testing.assert_close((x @ x.T).cpu(), torch.tensor([[5., 14.], [14., 50.]]))
    print("CUDA matrix product verified")


if __name__ == "__main__":
    main()
