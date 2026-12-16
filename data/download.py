"""Télécharge DermaMNIST (MedMNIST+) dans `data/raw/` à la résolution de `configs/data.yaml`.

Usage : .venv\\Scripts\\python data/download.py [--config configs/data.yaml]
"""
import argparse
from pathlib import Path

import medmnist
import yaml

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "data.yaml"))
    args = parser.parse_args()
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    root = ROOT / cfg["root"]
    root.mkdir(parents=True, exist_ok=True)
    dataset_cls = getattr(medmnist, medmnist.INFO[cfg["dataset"]]["python_class"])
    for split in cfg["splits"]:
        ds = dataset_cls(split=split, download=True, size=cfg["size"], root=str(root))
        print(f"{split:5s} : {len(ds)} images, forme {ds.imgs.shape}, étiquettes {ds.labels.shape}")
    print(f"Fichiers dans {root} : {sorted(p.name for p in root.iterdir())}")


if __name__ == "__main__":
    main()
