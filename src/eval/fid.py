"""FID à partir des features Inception (2048, pool3), avec cache disque des features réelles.

Extracteur : Inception de référence de la FID (torch-fidelity, via torchmetrics), images uint8 redimensionnées
en 299 × 299 en interne.
"""
from pathlib import Path

import numpy as np
import torch
from scipy import linalg


def build_inception(device: torch.device) -> torch.nn.Module:
    from torchmetrics.image.fid import NoTrainInceptionV3

    return NoTrainInceptionV3(name="inception-v3-compat", features_list=["2048"]).to(device).eval()


@torch.no_grad()
def inception_features(net: torch.nn.Module, images: np.ndarray, batch_size: int, device: torch.device) -> np.ndarray:
    """Images uint8 (N, H, W, 3) -> features (N, 2048) en float64."""
    feats = []
    for i in range(0, len(images), batch_size):
        x = torch.from_numpy(images[i:i + batch_size]).permute(0, 3, 1, 2).to(device)
        feats.append(net(x).double().cpu())
    return torch.cat(feats).numpy()


def cached_features(net, images: np.ndarray, path: Path, batch_size: int, device: torch.device) -> np.ndarray:
    """Features des images réelles, calculées une seule fois puis relues depuis `path` (.npy)."""
    if path.exists():
        return np.load(path)
    feats = inception_features(net, images, batch_size, device)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, feats)
    return feats


def fid_from_features(f1: np.ndarray, f2: np.ndarray) -> float:
    """Distance de Fréchet entre deux gaussiennes ajustées sur les features.

    Tr((Σ1 Σ2)^½) = Σ √λ, λ valeurs propres de la matrice symétrique Σ1^½ Σ2 Σ1^½ (même valeur que
    `scipy.linalg.sqrtm`, ≈ 10 fois plus rapide en dimension 2048).
    """
    mu1, mu2 = f1.mean(axis=0), f2.mean(axis=0)
    s1, s2 = np.cov(f1, rowvar=False), np.cov(f2, rowvar=False)
    w, v = linalg.eigh(s1)
    sqrt_s1 = (v * np.sqrt(np.clip(w, 0, None))) @ v.T
    tr_covmean = np.sqrt(np.clip(linalg.eigvalsh(sqrt_s1 @ s2 @ sqrt_s1), 0, None)).sum()
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1) + np.trace(s2) - 2 * tr_covmean)
