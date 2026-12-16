"""Vérifie l'environnement : `python -m src.utils.check_env [--hardware local]`."""
import argparse
import platform
from importlib.metadata import PackageNotFoundError, version

import torch

from src.utils.config import load_hardware
from src.utils.env import autocast, get_device, peak_memory_gb, resolve_amp_dtype

PACKAGES = ["medmnist", "torchmetrics", "scikit-learn", "lpips", "gradio", "pyyaml"]
SMOKE_SIZE = 2048  # taille de la matrice du test GPU


def print_versions() -> None:
    """Affiche Python, PyTorch et les paquets du projet."""
    print(f"Python      : {platform.python_version()} ({platform.system()})")
    print(f"PyTorch     : {torch.__version__} (CUDA compilé : {torch.version.cuda})")
    for pkg in PACKAGES:
        try:
            print(f"{pkg:<12}: {version(pkg)}")
        except PackageNotFoundError:
            print(f"{pkg:<12}: NON INSTALLÉ")


def print_gpu() -> bool:
    """Affiche le GPU et la VRAM ; renvoie True si CUDA est utilisable."""
    if not torch.cuda.is_available():
        print("CUDA        : NON DISPONIBLE (exécution sur CPU)")
        return False
    free, total = torch.cuda.mem_get_info()
    print(f"GPU         : {torch.cuda.get_device_name(0)}")
    print(f"cuDNN       : {torch.backends.cudnn.version()}")
    print(f"VRAM        : {total / 1024**3:.2f} Go au total, {free / 1024**3:.2f} Go libres")
    print(f"bf16        : {'oui' if torch.cuda.is_bf16_supported() else 'non'}")
    return True


def smoke_test(amp_name: str) -> None:
    """Petit produit matriciel sous autocast pour confirmer que le GPU calcule."""
    device = get_device("auto")
    dtype = resolve_amp_dtype(amp_name, device)
    a = torch.randn(SMOKE_SIZE, SMOKE_SIZE, device=device)
    with autocast(device, dtype):
        out = a @ a
    if device.type == "cuda":
        torch.cuda.synchronize()
    print(f"Test calcul : OK sur {device} en {out.dtype} (pic mémoire {peak_memory_gb():.3f} Go)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hardware", default="local")
    args = parser.parse_args()
    hw = load_hardware(args.hardware)
    print_versions()
    cuda_ok = print_gpu()
    smoke_test(hw["amp_dtype"])
    print(f"Config      : {args.hardware} (AMP {hw['amp_dtype']}, batch {hw['batch_size']})")
    print("RÉSULTAT    : CUDA utilisable" if cuda_ok else "RÉSULTAT    : CPU uniquement")


if __name__ == "__main__":
    main()
