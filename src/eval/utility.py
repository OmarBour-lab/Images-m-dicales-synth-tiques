"""Phase 6 : analyse de l'utilité des images synthétiques (résultats T4 de results/tables/utility.csv).

Usage : .venv\\Scripts\\python -m src.eval.utility
- moyenne ± écart-type par expérience (toutes les graines disponibles) -> results/tables/utility_summary.csv ;
- différence avec (b) T4 et IC 95 % par bootstrap apparié sur le test (mêmes images retirées pour toutes les
  graines et les deux expériences ; métrique moyennée sur les graines) -> results/tables/utility_vs_b.csv ;
- reproductibilité : (b) local (RTX A500, baseline.csv) contre (b) T4, graines 0-2 ;
- figure principale : rappel des classes rares, (b) contre AUG-100 et AUG-200, CVAE et cGAN.
"""
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data.dermamnist import ROOT, class_counts, classes_in_group
from src.eval.metrics import _scores_from_confusion
from src.eval.summarize import MAIN_METRICS, summarize
from src.utils.config import load_yaml

KEYS = ["rare_recall", "rare_f1", "macro_f1", "balanced_accuracy"]
LABELS = {"baseline_b": "(b) réel + aug. classique", "aug100_cvae": "AUG-100 CVAE", "aug100_cgan": "AUG-100 cGAN",
          "aug200_cvae": "AUG-200 CVAE", "aug200_cgan": "AUG-200 cGAN", "tstr_cvae": "TSTR CVAE", "tstr_cgan": "TSTR cGAN"}
COLORS = {"baseline_b": "#8c8c8c", "cvae": "#257de0", "cgan": "#f47230"}


def load_preds(runs: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Étiquettes du test et prédictions (n_runs, N) lues dans runs/<run>/test_predictions.npz."""
    preds, y = [], None
    for r in runs:
        with np.load(ROOT / "runs" / r / "test_predictions.npz") as d:
            preds.append(d["probs"].argmax(1))
            y = d["labels"]
    return y, np.stack(preds)


def scores(y: np.ndarray, preds: np.ndarray, idx: np.ndarray, rare: list[int], k: int) -> dict[str, float]:
    """Métriques moyennées sur les graines, sur le sous-échantillon `idx` du test."""
    vals = [_scores_from_confusion(np.bincount(y[idx] * k + p[idx], minlength=k * k).reshape(k, k), rare) for p in preds]
    return {m: float(np.mean([v[m] for v in vals])) for m in KEYS}


def paired_bootstrap(df: pd.DataFrame, exp: str, ref: str, rare: list[int], n_boot: int, seed: int) -> dict:
    """Différence exp − ref (métriques moyennées sur les graines) et IC 95 % par bootstrap apparié sur le test."""
    y, pa = load_preds(df[df.experiment == exp]["run"].tolist())
    _, pb = load_preds(df[df.experiment == ref]["run"].tolist())
    k = 7
    full = np.arange(len(y))
    diff0 = {m: scores(y, pa, full, rare, k)[m] - scores(y, pb, full, rare, k)[m] for m in KEYS}
    rng = np.random.default_rng(seed)
    boots = {m: [] for m in KEYS}
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        sa, sb = scores(y, pa, idx, rare, k), scores(y, pb, idx, rare, k)
        for m in KEYS:
            boots[m].append(sa[m] - sb[m])
    out = {"experiment": exp, "reference": ref, "n_seeds": len(pa), "n_seeds_ref": len(pb)}
    for m in KEYS:
        lo, hi = np.quantile(boots[m], [0.025, 0.975])
        out.update({f"{m}_diff": diff0[m], f"{m}_diff_ci_low": lo, f"{m}_diff_ci_high": hi,
                    f"{m}_p_le_0": float(np.mean(np.array(boots[m]) <= 0))})
    return out


def main_figure(df: pd.DataFrame, path) -> None:
    """Rappel des classes rares par graine (points) et moyenne ± écart-type, (b) contre AUG-x par modèle."""
    order = [e for e in ["baseline_b", "aug100_cvae", "aug200_cvae", "aug100_cgan", "aug200_cgan"] if e in set(df.experiment)]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    rng = np.random.default_rng(0)
    for i, e in enumerate(order):
        v = df[df.experiment == e]["rare_recall"].to_numpy()
        color = COLORS["baseline_b"] if e == "baseline_b" else COLORS[e.split("_")[1]]
        ax.scatter(i + rng.uniform(-0.08, 0.08, len(v)), v, s=28, color=color, alpha=0.7, edgecolor="white", linewidth=0.8, zorder=3)
        ax.errorbar(i + 0.22, v.mean(), yerr=v.std(ddof=1) if len(v) > 1 else 0, fmt="o", ms=8, color=color, capsize=4, zorder=4)
        ax.text(i + 0.32, v.mean(), f"{v.mean():.3f}\n(n = {len(v)})", va="center", fontsize=8)
    b = df[df.experiment == "baseline_b"]["rare_recall"].mean()
    ax.axhline(b, color=COLORS["baseline_b"], linestyle="--", linewidth=1, zorder=1)
    ax.set_xticks(range(len(order)), [LABELS[e] for e in order], fontsize=9, rotation=12)
    ax.set_ylabel("Rappel moyen des classes rares (test)")
    ax.set_title("Rappel des classes rares (dermatofibroma, vascular) — Tesla T4, protocole figé", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-boot", type=int, default=2000)
    args = parser.parse_args()
    cfg = load_yaml(ROOT / "configs" / "classifier.yaml")
    rare = classes_in_group(class_counts(load_yaml(ROOT / cfg["data_config"])), "rare")
    tables = ROOT / "results" / "tables"
    df = pd.read_csv(tables / "utility.csv")
    per_class = [f"{k}_c{c}" for k in ("recall", "f1") for c in range(7)]
    summarize(df, MAIN_METRICS + per_class).to_csv(tables / "utility_summary.csv", index=False)
    rows = [paired_bootstrap(df, e, "baseline_b", rare, args.n_boot, 0) for e in sorted(set(df.experiment)) if e != "baseline_b"]
    local = pd.read_csv(tables / "baseline.csv")
    local = local[local.experiment == "baseline_b"].assign(experiment="baseline_b_local")
    t4 = df[(df.experiment == "baseline_b") & df.seed.isin(local.seed)]
    both = pd.concat([local, t4])
    rows.append(paired_bootstrap(both, "baseline_b", "baseline_b_local", rare, args.n_boot, 0))
    pd.DataFrame(rows).to_csv(tables / "utility_vs_b.csv", index=False)
    main_figure(df, ROOT / "results" / "figures" / "utility_rare_recall.png")
    print(pd.DataFrame(rows)[["experiment", "reference", "n_seeds", "rare_recall_diff", "rare_recall_diff_ci_low",
                              "rare_recall_diff_ci_high", "macro_f1_diff"]].round(3).to_string())


if __name__ == "__main__":
    main()
