"""Prépare puis lance un bloc sur Kaggle : (re)génère kaggle/<bloc>/ (notebook + kernel-metadata.json),
publie le code à jour (dataset privé) puis pousse et exécute le notebook sur GPU T4 x2.

Usage : .venv\\Scripts\\python scripts/kaggle_run.py <bloc> [--prepare-only]
Les blocs (commandes par GPU) sont définis dans configs/kaggle.yaml.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

from kaggle_push_code import KAGGLE, ROOT, load_cfg, push_code

NOTEBOOK_TEMPLATE = '''import os, shutil, subprocess, sys, zipfile
from pathlib import Path

JOBS = {jobs}
KEEP = {keep}
REPO, OUT = Path("/tmp/repo"), Path("/kaggle/working/out")

# 1. Code : code.zip du dataset attaché (ou dossier déjà extrait par Kaggle)
zips = list(Path("/kaggle/input").rglob("code.zip"))
if zips:
    zipfile.ZipFile(zips[0]).extractall(REPO)
else:
    src = next(p.parent for p in Path("/kaggle/input").rglob("src") if (p.parent / "configs").is_dir())
    shutil.copytree(src, REPO)
os.chdir(REPO)

# 2. Dépendances (torch est déjà installé sur Kaggle) et données
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"], check=True)  # sans torch
subprocess.run([sys.executable, "data/download.py"], check=True)
subprocess.run(["nvidia-smi"])

# 3. Runs : commandes en séquence sur chaque GPU (un échec n'arrête pas les suivantes), les deux GPU en parallèle
(OUT / "logs").mkdir(parents=True, exist_ok=True)
procs = []
for gpu, cmds in JOBS.items():
    if not cmds:
        continue
    env = {{**os.environ, "CUDA_VISIBLE_DEVICES": gpu[-1], "PYTHONUNBUFFERED": "1"}}
    script = " ; ".join(c.replace("python ", f"{{sys.executable}} ", 1) for c in cmds)
    log = open(OUT / "logs" / f"{{gpu}}.log", "w")
    procs.append((gpu, subprocess.Popen(script, shell=True, env=env, stdout=log, stderr=subprocess.STDOUT)))
for gpu, p in procs:
    print(gpu, "code de sortie", p.wait())

# 4. Sorties : seulement CSV, figures, logs, configs et checkpoints final (last.pt) et meilleur (best.pt)
for top in ("results", "runs"):
    for f in (REPO / top).rglob("*"):
        if f.is_file() and any(f.match(k) for k in KEEP) and "cache" not in f.parts:
            dest = OUT / f.relative_to(REPO)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, dest)
print(subprocess.run(["du", "-sh", str(OUT)], capture_output=True, text=True).stdout)
'''


def write_block(block: str) -> Path:
    """Écrit kaggle/<bloc>/notebook.ipynb et kernel-metadata.json depuis configs/kaggle.yaml."""
    cfg = load_cfg()
    jobs = cfg["blocks"][block]
    if not any(jobs.values()):
        raise SystemExit(f"Le bloc {block!r} n'a aucune commande (configs/kaggle.yaml).")
    folder = ROOT / "kaggle" / block
    folder.mkdir(parents=True, exist_ok=True)
    code = NOTEBOOK_TEMPLATE.format(jobs=json.dumps(jobs, indent=1), keep=json.dumps(cfg["keep_patterns"]))
    nb = {"cells": [{"cell_type": "markdown", "metadata": {}, "source": [f"# Bloc `{block}` (généré par scripts/kaggle_run.py)"]},
                    {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": code.splitlines(True)}],
          "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    (folder / "notebook.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    meta = {"id": f"{cfg['username']}/{cfg['kernel_prefix']}-{block.replace('_', '-')}",
            "title": f"{cfg['kernel_prefix']}-{block.replace('_', '-')}", "code_file": "notebook.ipynb",
            "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": True,
            "enable_internet": True, "machine_shape": cfg["accelerator"],
            "dataset_sources": [f"{cfg['username']}/{cfg['code_dataset']}"], "competition_sources": [], "kernel_sources": []}
    (folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return folder


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("block")
    parser.add_argument("--prepare-only", action="store_true", help="Génère kaggle/<bloc>/ sans rien publier")
    parser.add_argument("--skip-code", action="store_true", help="Réutilise le dataset de code déjà publié (code inchangé)")
    args = parser.parse_args()
    folder = write_block(args.block)
    print("Bloc préparé :", folder)
    if args.prepare_only:
        return
    if not args.skip_code:
        push_code(f"code pour le bloc {args.block}")
    res = subprocess.run([KAGGLE, "kernels", "push", "-p", str(folder), "--accelerator", load_cfg()["accelerator"]],
                         capture_output=True, text=True, encoding="utf-8", errors="replace")
    print(res.stdout.strip(), res.stderr.strip(), sep="\n")
    sys.exit(res.returncode)


if __name__ == "__main__":
    main()
