"""Range la sortie d'un bloc Kaggle (kaggle_out/<bloc>/out/) dans le dépôt.

- runs/<run>/ : copiés tels quels (un run déjà présent n'est pas écrasé) ;
- results/tables/*.csv avec colonnes `experiment` et `seed` : fusion ligne par ligne (même (expérience, graine)
  = remplacée) ; autres CSV et figures / grilles : copiés ;
- logs : kaggle_out/<bloc>/out/logs/ reste en place (kaggle_out/ est ignoré par Git).

Usage : .venv\\Scripts\\python scripts/import_kaggle_results.py kaggle_out/<bloc>
"""
import argparse
import shutil
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def merge_csv(src: Path, dest: Path) -> None:
    new = pd.read_csv(src)
    if dest.exists() and {"experiment", "seed"} <= set(new.columns):
        old = pd.read_csv(dest)
        keys = set(zip(new["experiment"], new["seed"]))
        old = old[[(e, s) not in keys for e, s in zip(old["experiment"], old["seed"])]]
        new = pd.concat([old, new], ignore_index=True).sort_values(["experiment", "seed"])
    dest.parent.mkdir(parents=True, exist_ok=True)
    new.to_csv(dest, index=False)


def import_results(out_dir: Path) -> None:
    base = out_dir / "out"
    if not base.is_dir():
        raise SystemExit(f"Pas de dossier out/ dans {out_dir}")
    for run in sorted((base / "runs").glob("*")) if (base / "runs").is_dir() else []:
        dest = ROOT / "runs" / run.name
        if dest.exists():
            print("déjà présent, ignoré :", dest)
            continue
        shutil.copytree(run, dest) if run.is_dir() else shutil.copy2(run, dest)
        print("run :", dest)
    for f in sorted((base / "results").rglob("*")) if (base / "results").is_dir() else []:
        if not f.is_file():
            continue
        dest = ROOT / f.relative_to(base)
        if f.suffix == ".csv":
            merge_csv(f, dest)
        else:
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, dest)
        print("résultat :", dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out_dir")
    import_results(Path(parser.parse_args().out_dir))
