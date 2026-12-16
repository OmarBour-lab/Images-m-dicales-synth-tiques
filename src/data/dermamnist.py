"""Chargement de DermaMNIST en RAM, effectifs par classe et groupes de classes (rare / intermédiaire / courante).

Usage : .venv\\Scripts\\python -m src.data.dermamnist [--config configs/data.yaml]
écrit le tableau des effectifs dans `class_counts_csv` (configs/data.yaml).
"""
import argparse
from pathlib import Path
from typing import Any

import medmnist
import numpy as np
import pandas as pd

from src.utils.config import load_yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "data.yaml"


def npz_path(cfg: dict[str, Any]) -> Path:
    """Chemin du fichier .npz téléchargé par `data/download.py`."""
    return ROOT / cfg["root"] / f"{cfg['dataset']}_{cfg['size']}.npz"


def load_split(cfg: dict[str, Any], split: str) -> tuple[np.ndarray, np.ndarray]:
    """Images uint8 (N, H, W, 3) et étiquettes int64 (N,) d'un split officiel, en RAM."""
    with np.load(npz_path(cfg)) as data:
        return data[f"{split}_images"], data[f"{split}_labels"].reshape(-1).astype(np.int64)


def class_names(cfg: dict[str, Any]) -> list[str]:
    """Noms des classes dans l'ordre des identifiants."""
    labels = medmnist.INFO[cfg["dataset"]]["label"]
    return [labels[str(i)] for i in range(len(labels))]


def class_counts(cfg: dict[str, Any]) -> pd.DataFrame:
    """Effectifs par classe et par split, avec le groupe de chaque classe selon sa part du train :
    `rare` (< `rare_threshold`, classes ciblées), `intermediate` (< `intermediate_threshold`,
    classes de contrôle non ciblées), sinon `common`."""
    names = class_names(cfg)
    df = pd.DataFrame({"class_id": range(len(names)), "class_name": names})
    for split in cfg["splits"]:
        _, labels = load_split(cfg, split)
        df[split] = np.bincount(labels, minlength=len(names))
    df["total"] = df[cfg["splits"]].sum(axis=1)
    df["train_share"] = (df["train"] / df["train"].sum()).round(4)
    df["group"] = np.select(
        [df["train_share"] < cfg["rare_threshold"], df["train_share"] < cfg["intermediate_threshold"]],
        ["rare", "intermediate"],
        "common",
    )
    return df


def classes_in_group(counts: pd.DataFrame, group: str) -> list[int]:
    """Identifiants des classes d'un groupe (`rare`, `intermediate` ou `common`)."""
    return counts.loc[counts["group"] == group, "class_id"].tolist()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    cfg = load_yaml(parser.parse_args().config)
    counts = class_counts(cfg)
    out = ROOT / cfg["class_counts_csv"]
    out.parent.mkdir(parents=True, exist_ok=True)
    counts.to_csv(out, index=False)
    print(counts.to_string(index=False))
    print(f"Rares : {classes_in_group(counts, 'rare')}, intermédiaires : "
          f"{classes_in_group(counts, 'intermediate')} -> {out}")


if __name__ == "__main__":
    main()
