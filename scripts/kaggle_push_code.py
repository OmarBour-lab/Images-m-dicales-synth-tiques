"""Zippe le dépôt (fichiers suivis ou non ignorés par Git, hors exclusions) et le publie comme dataset Kaggle privé.

Usage : .venv\\Scripts\\python scripts/kaggle_push_code.py [-m "message"]
Crée le dataset la première fois (`kaggle datasets create`), puis publie une nouvelle version (`kaggle datasets version`).
"""
import argparse
import json
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
KAGGLE = str(Path(sys.executable).with_name("kaggle"))


def load_cfg() -> dict:
    return yaml.safe_load((ROOT / "configs" / "kaggle.yaml").read_text(encoding="utf-8"))


def repo_files(exclude: list[str]) -> list[str]:
    """Fichiers du dépôt hors .gitignore (donc sans .venv, data/raw, runs, checkpoints) et hors `exclude`."""
    out = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard"], cwd=ROOT,
                         capture_output=True, text=True, encoding="utf-8", check=True).stdout.splitlines()
    return [f for f in out if (ROOT / f).is_file() and not any(f.startswith(e) for e in exclude)]


def extra_files(include: list[str]) -> list[str]:
    """Fichiers ignorés par Git mais nécessaires sur Kaggle (ex. images synthétiques de data/synthetic/)."""
    return [p.relative_to(ROOT).as_posix() for d in include for p in sorted((ROOT / d).rglob("*")) if p.is_file()]


def kaggle(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([KAGGLE, *args], capture_output=True, text=True, encoding="utf-8", errors="replace")


def wait_ready(dataset_id: str, timeout_s: int = 600) -> None:
    """Attend que la nouvelle version du dataset soit prête avant de lancer un notebook dessus."""
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        status = kaggle("datasets", "status", dataset_id).stdout.strip().lower()
        if "ready" in status:
            return
        time.sleep(10)
    raise TimeoutError(f"Dataset {dataset_id} toujours pas prêt après {timeout_s} s")


def push_code(message: str) -> str:
    cfg = load_cfg()
    dataset_id = f"{cfg['username']}/{cfg['code_dataset']}"
    files = repo_files(cfg["exclude"]) + extra_files(cfg.get("include", []))
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        with zipfile.ZipFile(tmp / "code.zip", "w", zipfile.ZIP_DEFLATED) as zf:
            for f in files:
                zf.write(ROOT / f, f)
        meta = {"title": cfg["code_dataset"], "id": dataset_id, "licenses": [{"name": "CC0-1.0"}]}
        (tmp / "dataset-metadata.json").write_text(json.dumps(meta), encoding="utf-8")
        exists = kaggle("datasets", "status", dataset_id).returncode == 0
        args = ["datasets", "version", "-p", str(tmp), "-m", message] if exists else ["datasets", "create", "-p", str(tmp)]
        res = kaggle(*args)  # sans --public : le dataset reste privé
        print(res.stdout.strip(), res.stderr.strip(), sep="\n")
        if res.returncode != 0:
            raise RuntimeError(f"Échec de `kaggle {' '.join(args[:2])}`")
    print(f"{len(files)} fichiers -> {dataset_id} ; attente de la disponibilité…")
    wait_ready(dataset_id)
    return dataset_id


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-m", "--message", default="mise à jour du code")
    push_code(parser.parse_args().message)
