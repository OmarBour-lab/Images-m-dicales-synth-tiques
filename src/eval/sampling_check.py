"""Vérifie les fréquences de tirage par epoch des variantes de la phase 6 (avant de lancer les runs).

Usage : .venv\\Scripts\\python -m src.eval.sampling_check [--generator cgan] [--epochs 1]
Pour chaque variante : tirages attendus par epoch (probabilités du sampler × 7 007) et tirages observés avec le
vrai sampler du train (WeightedRandomSampler), par classe rare (réelles / synthétiques), par image rare réelle,
et pour les autres classes. Écrit results/tables/sampling_check.csv.
"""
import argparse

import numpy as np
import pandas as pd
import torch
from torch.utils.data import WeightedRandomSampler

from src.data.dermamnist import ROOT
from src.train.train_classifier import prepare_data
from src.utils.config import load_config

VARIANTS = ["b", "aug100", "aug100add", "b_rare2x"]


def variant_cfg(variant: str, generator: str, seed: int) -> dict:
    cfg = load_config(ROOT / "configs" / "classifier.yaml", "local", {"seed": seed})
    cfg.update(cfg.pop("variants")[variant])
    if cfg.get("synthetic"):
        cfg["generator"] = generator
    return cfg


def check(variant: str, generator: str, epochs: int, seed: int) -> list[dict]:
    data = prepare_data(variant_cfg(variant, generator, seed))
    y, n_real, n = data["y_train"], data["n_real"], data["samples_per_epoch"]
    p = data["weights"] / data["weights"].sum()
    sampler = WeightedRandomSampler(torch.as_tensor(data["weights"], dtype=torch.double), n * epochs, replacement=True,
                                    generator=torch.Generator().manual_seed(seed))
    drawn = np.bincount(np.fromiter(iter(sampler), dtype=np.int64), minlength=len(y)) / epochs
    is_syn = np.arange(len(y)) >= n_real
    rows = []
    groups = {f"classe {c} réelles": (y == c) & ~is_syn for c in data["rare"]}
    groups.update({f"classe {c} synthétiques": (y == c) & is_syn for c in data["rare"]})
    groups["autres classes"] = ~np.isin(y, data["rare"])
    for name, mask in groups.items():
        k = int(mask.sum())
        rows.append({"variant": variant, "group": name, "n_images": k, "expected_draws_per_epoch": n * p[mask].sum(),
                     "observed_draws_per_epoch": drawn[mask].sum(),
                     "expected_draws_per_image": n * p[mask].mean() if k else 0.0})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generator", default="cgan")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    df = pd.DataFrame([r for v in VARIANTS for r in check(v, args.generator, args.epochs, args.seed)])
    df.to_csv(ROOT / "results" / "tables" / "sampling_check.csv", index=False)
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
