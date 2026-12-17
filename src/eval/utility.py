"""Phase 6 : analyse de l'utilité des images synthétiques (résultats T4 de results/tables/utility.csv).

Usage : .venv\\Scripts\\python -m src.eval.utility
- moyenne ± écart-type par expérience (toutes les graines disponibles) -> results/tables/utility_summary.csv ;
- différence avec (b) T4 et IC 95 % par bootstrap apparié sur le test (mêmes images retirées pour toutes les
  graines et les deux expériences ; métrique moyennée sur les graines) -> results/tables/utility_vs_b.csv ;
- reproductibilité : (b) local (RTX A500, baseline.csv) contre (b) T4, graines 0-2 ;
- comparaisons : AUG-100 additif contre (b) rares × 2 (effet du synthétique, à tirages réels égaux) ;
  AUG-100 et AUG-200 contre (b) (effet en pratique, avec dilution du réel) ; TSTR contre (b) ;
- figure principale : rappel des classes rares par graine, deux groupes (avec dilution / additif).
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

KEYS = ["rare_recall", "rare_f1", "macro_f1", "balanced_accuracy", "recall_c3", "recall_c6", "recall_c0"]  # c0 : contrôle
COMPARISONS = [  # (expérience, référence)
    ("aug100add_cvae", "baseline_b_rare2x"), ("aug100add_cgan", "baseline_b_rare2x"),
    ("aug100_cvae", "baseline_b"), ("aug100_cgan", "baseline_b"), ("aug200_cvae", "baseline_b"), ("aug200_cgan", "baseline_b"),
    ("tstr_cvae", "baseline_b"), ("tstr_cgan", "baseline_b"), ("baseline_b_rare2x", "baseline_b")]
LABELS = {"baseline_b": "(b)", "baseline_b_rare2x": "(b) rares × 2", "aug100add_cvae": "AUG-100 additif\nCVAE",
          "aug100add_cgan": "AUG-100 additif\ncGAN", "aug100_cvae": "AUG-100\nCVAE", "aug100_cgan": "AUG-100\ncGAN",
          "aug200_cvae": "AUG-200\nCVAE", "aug200_cgan": "AUG-200\ncGAN", "tstr_cvae": "TSTR CVAE", "tstr_cgan": "TSTR cGAN"}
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
    vals = []
    for p in preds:
        cm = np.bincount(y[idx] * k + p[idx], minlength=k * k).reshape(k, k)
        recall = np.diag(cm) / np.maximum(cm.sum(axis=1), 1)
        vals.append({**_scores_from_confusion(cm, rare), **{f"recall_c{c}": recall[c] for c in range(k)}})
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


def color_of(exp: str) -> str:
    return COLORS["baseline_b"] if exp.startswith("baseline") else COLORS[exp.split("_")[-1]]


def main_figure(df: pd.DataFrame, path) -> None:
    """Rappel des classes rares par graine (points) et moyenne ± écart-type ; groupe « avec dilution » (référence (b))
    et groupe « additif » (référence (b) rares × 2), chacun avec sa référence en pointillés."""
    groups = [("Avec dilution du réel (tirages des rares fixes)", ["baseline_b", "aug100_cvae", "aug100_cgan", "aug200_cvae", "aug200_cgan"]),
              ("Additif (images rares réelles tirées comme dans (b))", ["baseline_b_rare2x", "aug100add_cvae", "aug100add_cgan"])]
    groups = [(t, [e for e in g if e in set(df.experiment)]) for t, g in groups]
    groups = [(t, g) for t, g in groups if g]
    fig, axes = plt.subplots(1, len(groups), figsize=(5.2 * len(groups) + 1, 4.4), sharey=True, squeeze=False,
                             gridspec_kw={"width_ratios": [len(g) for _, g in groups]})
    rng = np.random.default_rng(0)
    for ax, (title, order) in zip(axes[0], groups):
        for i, e in enumerate(order):
            v = df[df.experiment == e]["rare_recall"].to_numpy()
            ax.scatter(i + rng.uniform(-0.08, 0.08, len(v)), v, s=28, color=color_of(e), alpha=0.7, edgecolor="white",
                       linewidth=0.8, zorder=3)
            ax.errorbar(i + 0.25, v.mean(), yerr=v.std(ddof=1) if len(v) > 1 else 0, fmt="o", ms=7, color=color_of(e),
                        capsize=4, zorder=4)
            ax.text(i + 0.33, v.mean(), f"{v.mean():.3f}\nn={len(v)}", va="center", fontsize=7.5)
        ref = df[df.experiment == order[0]]["rare_recall"].mean()
        ax.axhline(ref, color=COLORS["baseline_b"], linestyle="--", linewidth=1, zorder=1)
        ax.set_xticks(range(len(order)), [LABELS[e] for e in order], fontsize=8.5)
        ax.set_xlim(-0.5, len(order) - 0.2)
        ax.set_title(title, fontsize=9.5)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.3)
    axes[0][0].set_ylabel("Rappel moyen des classes rares (test)")
    fig.suptitle("Rappel des classes rares (dermatofibroma, vascular) — Tesla T4, protocole figé, une graine par point", fontsize=10)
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
    present = set(df.experiment)
    rows = [paired_bootstrap(df, e, r, rare, args.n_boot, 0) for e, r in COMPARISONS if e in present and r in present]
    if {"baseline_b", "baseline_b_rare2x"} <= present:  # même comparaison sur les graines communes (0-2)
        common = df[df.experiment.isin(["baseline_b", "baseline_b_rare2x"]) & df.seed.isin(
            df[df.experiment == "baseline_b_rare2x"].seed)]
        row = paired_bootstrap(common, "baseline_b_rare2x", "baseline_b", rare, args.n_boot, 0)
        rows.append({**row, "reference": "baseline_b (graines communes)"})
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
