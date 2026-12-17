"""Génère les images synthétiques des phases 5 à 8 à partir des checkpoints du CVAE et du cGAN.

Usage : .venv\\Scripts\\python -m src.generate --config configs/generate.yaml [--models cvae cgan]
Écrit data/synthetic/<modèle>/rare.npz (classes rares, 2 × effectif réel) et tstr.npz (toutes les classes,
effectifs du train réel). Clés : `images` uint8 (N, 64, 64, 3), `labels` int64 (N,).
Aucun bandeau dans ces fichiers : le bandeau « SYNTHÉTIQUE » est ajouté à l'affichage (src/utils/watermark.py).
"""
import argparse
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from torch import nn

from src.data.dermamnist import ROOT, class_counts, classes_in_group
from src.models import cgan, cvae
from src.utils.checkpoint import load_checkpoint
from src.utils.config import load_yaml
from src.utils.env import get_device

Sampler = Callable[[int, int, int], np.ndarray]  # (classe, n, graine) -> images uint8 (n, H, W, 3)


def load_generator(name: str, gen_cfg: dict[str, Any], device: torch.device) -> Sampler:
    """Charge le meilleur checkpoint du CVAE ou du cGAN (générateur EMA) et renvoie sa fonction d'échantillonnage."""
    entry = gen_cfg["generators"][name]
    model_cfg = load_yaml(ROOT / entry["config"])["model"]
    if name == "cvae":
        model = cvae.build_cvae(model_cfg).to(device)
        load_checkpoint(ROOT / entry["checkpoint"], model, map_location=device)
        model.eval()

        @torch.no_grad()
        def fn(c: int, n: int, seed: int) -> np.ndarray:
            z = torch.randn(n, model.latent_dim, generator=torch.Generator().manual_seed(seed))
            out = []
            for zb in z.split(gen_cfg["batch_size"]):
                y = torch.full((len(zb),), c, dtype=torch.long, device=device)
                out.append(cvae.to_uint8(model.decode(zb.to(device), y)))
            return np.concatenate(out)
        return fn
    if name == "cgan":
        g, d = cgan.build_cgan(model_cfg)
        nets = nn.ModuleDict({"g": g, "d": d, "g_ema": cgan.make_ema(g)}).to(device)
        load_checkpoint(ROOT / entry["checkpoint"], nets, map_location=device)
        g_ema = nets["g_ema"]
        return lambda c, n, seed: cgan.sample(g_ema, c, n, seed, device, gen_cfg["batch_size"])
    raise ValueError(f"Modèle génératif inconnu : {name}")


def generate_set(sampler: Sampler, per_class: dict[int, int], seed_base: int) -> tuple[np.ndarray, np.ndarray]:
    """`per_class[c]` images de chaque classe c, graine `seed_base + c` ; renvoie (images, labels)."""
    images = [sampler(c, n, seed_base + c) for c, n in per_class.items()]
    labels = [np.full(n, c, dtype=np.int64) for c, n in per_class.items()]
    return np.concatenate(images), np.concatenate(labels)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/generate.yaml")
    parser.add_argument("--models", nargs="+", default=["cvae", "cgan"])
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    cfg = load_yaml(ROOT / args.config)
    counts = class_counts(load_yaml(ROOT / cfg["data_config"]))
    train = dict(zip(counts["class_id"].astype(int), counts["train"].astype(int)))
    rare = classes_in_group(counts, "rare")
    device = get_device(args.device)
    for name in args.models:
        sampler = load_generator(name, cfg, device)
        out = ROOT / cfg["out_dir"] / name
        out.mkdir(parents=True, exist_ok=True)
        sets = {"rare": ({c: cfg["rare_multiplier_max"] * train[c] for c in rare}, cfg["seed_rare"]),
                "tstr": (train, cfg["seed_tstr"])}
        for set_name, (per_class, seed) in sets.items():
            x, y = generate_set(sampler, per_class, seed)
            np.savez_compressed(out / f"{set_name}.npz", images=x, labels=y,
                                checkpoint=cfg["generators"][name]["checkpoint"], seed_base=seed)
            print(f"{name}/{set_name}.npz : {len(y)} images, effectifs {np.bincount(y, minlength=len(train)).tolist()}")


if __name__ == "__main__":
    main()
