"""Device, précision mixte (AMP) et suivi de la mémoire GPU."""
import warnings
from contextlib import AbstractContextManager, nullcontext

import torch

AMP_DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


def get_device(name: str = "auto") -> torch.device:
    """`auto` choisit CUDA si disponible, sinon CPU."""
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def resolve_amp_dtype(name: str, device: torch.device) -> torch.dtype:
    """Convertit `bf16|fp16|fp32` en dtype ; repli sur fp16 si le GPU ne gère pas bf16.

    Sur CPU, l'AMP est désactivée (fp32) pour garder des tests simples et stables.
    """
    if name not in AMP_DTYPES:
        raise ValueError(f"amp_dtype inconnu : {name!r} (attendu : {list(AMP_DTYPES)})")
    if device.type != "cuda":
        return torch.float32
    if name == "bf16" and not torch.cuda.is_bf16_supported():
        warnings.warn("bf16 non supporté par ce GPU : repli sur fp16.")
        return torch.float16
    return AMP_DTYPES[name]


def autocast(device: torch.device, dtype: torch.dtype) -> AbstractContextManager:
    """Contexte autocast ; ne fait rien en fp32."""
    if dtype == torch.float32:
        return nullcontext()
    return torch.autocast(device_type=device.type, dtype=dtype)


def make_grad_scaler(device: torch.device, dtype: torch.dtype) -> torch.amp.GradScaler:
    """GradScaler actif seulement en fp16 sur GPU (inutile en bf16 et fp32)."""
    enabled = device.type == "cuda" and dtype == torch.float16
    return torch.amp.GradScaler(device.type, enabled=enabled)


def hardware_name() -> str:
    """Nom du GPU utilisé (colonne `hardware` des CSV de résultats), ou `cpu`."""
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"


def peak_memory_gb(reset: bool = True) -> float:
    """Pic de mémoire GPU allouée (Go) depuis le dernier reset ; 0 sans GPU."""
    if not torch.cuda.is_available():
        return 0.0
    peak = torch.cuda.max_memory_allocated() / 1024**3
    if reset:
        torch.cuda.reset_peak_memory_stats()
    return peak
