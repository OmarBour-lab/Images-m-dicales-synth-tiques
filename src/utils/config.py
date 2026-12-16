"""Chargement des configs YAML, fusion avec la config matérielle et surcharges CLI."""
import argparse
from pathlib import Path
from typing import Any

import yaml

HARDWARE_DIR = Path(__file__).resolve().parents[2] / "configs" / "hardware"


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Lit un fichier YAML et renvoie un dict (vide si le fichier est vide)."""
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_hardware(name: str) -> dict[str, Any]:
    """Charge `configs/hardware/<name>.yaml` (ex. `local`, `colab`)."""
    return load_yaml(HARDWARE_DIR / f"{name}.yaml")


def load_config(
    path: str | Path,
    hardware: str = "local",
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Config d'expérience + section `hardware` + surcharges (les valeurs None sont ignorées)."""
    cfg = load_yaml(path)
    cfg["hardware"] = load_hardware(hardware)
    for key, value in (overrides or {}).items():
        if value is not None:
            cfg[key] = value
    return cfg


def add_common_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Ajoute les arguments communs à tous les scripts d'entraînement."""
    parser.add_argument("--config", required=True, help="Fichier YAML de l'expérience")
    parser.add_argument("--hardware", default="local", help="local | colab")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--subset", type=int, default=None, help="Nb d'images du train (debug)")
    parser.add_argument("--resume", default=None, help="Checkpoint à reprendre")
    return parser


def config_from_args(args: argparse.Namespace) -> dict[str, Any]:
    """Construit la config finale à partir des arguments parsés."""
    overrides = {k: getattr(args, k) for k in ("seed", "epochs", "subset", "resume")}
    return load_config(args.config, args.hardware, overrides)
