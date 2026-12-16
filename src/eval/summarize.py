"""Agrège les résultats par expérience : moyenne ± écart-type sur les graines (règle absolue n° 3).

Usage : .venv\\Scripts\\python -m src.eval.summarize results/tables/baseline.csv
écrit `<nom>_summary.csv` à côté du fichier d'entrée.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.dermamnist import ROOT

MAIN_METRICS = ["accuracy", "balanced_accuracy", "macro_f1", "auc_macro", "rare_recall", "rare_f1"]


def summarize(df: pd.DataFrame, metrics: list[str]) -> pd.DataFrame:
    """Une ligne par expérience : nb de graines, puis `<métrique>_mean` et `<métrique>_std` (ddof=1)."""
    grouped = df.groupby("experiment")
    out = grouped[metrics].agg(["mean", "std"])
    out.columns = [f"{m}_{stat}" for m, stat in out.columns]
    out.insert(0, "n_seeds", grouped.size())
    return out.reset_index()


def mean_confusion(runs: list[str], runs_dir: str = "runs") -> np.ndarray:
    """Matrice de confusion du test normalisée par ligne (rappel), moyennée sur les runs."""
    mats = []
    for run in runs:
        cm = np.array(json.loads((ROOT / runs_dir / run / "test_metrics.json").read_text())["confusion_matrix"], float)
        mats.append(cm / cm.sum(axis=1, keepdims=True))
    return np.mean(mats, axis=0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv")
    path = Path(parser.parse_args().csv)
    df = pd.read_csv(path)
    metrics = MAIN_METRICS + [c for c in df.columns if c.startswith(("recall_c", "f1_c"))]
    summary = summarize(df, metrics)
    out = path.with_name(f"{path.stem}_summary.csv")
    summary.to_csv(out, index=False)
    print(summary[["experiment", "n_seeds"] + [f"{m}_mean" for m in MAIN_METRICS]].round(4).to_string(index=False))
    print("->", out)


if __name__ == "__main__":
    main()
