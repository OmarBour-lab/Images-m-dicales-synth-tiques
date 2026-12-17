"""Quasi-doublons test → train (HAM10000 : plusieurs photos d'une même lésion ; MedMNIST découpe au niveau de l'image).

Usage : .venv\\Scripts\\python -m src.eval.near_duplicates --config configs/memorization.yaml
À lancer après src.eval.memorization (lit results/tables/memorization.csv).
- comptage des images du test dont le plus proche voisin du train (LPIPS) est sous chaque seuil, par classe ;
- exemples visuels par tranche de distance ;
- distributions complètes (fonctions de répartition) synthétique → train contre test → train ;
- effet sur le classifieur : métriques des expériences de la phase 6 sur le test privé de ses quasi-doublons
  (les comparaisons tiennent-elles ?).
Sorties : results/tables/near_duplicates.csv, near_duplicates_impact.csv, results/figures/memorization/.
"""
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data.dermamnist import ROOT, class_names, load_split
from src.eval.samples import save_image_grid
from src.eval.utility import COMPARISONS, load_preds, scores
from src.utils.config import load_yaml

COLORS = {"test_real": "#8c8c8c", "cvae": "#257de0", "cgan": "#f47230"}
LABELS = {"test_real": "test réel → train", "cvae": "CVAE → train", "cgan": "cGAN → train"}


def count_table(test: pd.DataFrame, thresholds: list[float], names: list[str]) -> pd.DataFrame:
    rows = []
    for th in thresholds:
        dup = test["lpips"] < th
        row = {"threshold_lpips": th, "n_test": len(test), "n_near_dup": int(dup.sum()), "share": float(dup.mean())}
        row.update({f"n_c{c}": int((dup & (test["class_id"] == c)).sum()) for c in range(len(names))})
        rows.append(row)
    return pd.DataFrame(rows)


def example_grid(test: pd.DataFrame, bands: list[float], x_test, x_train, names, path) -> None:
    """Une ligne par tranche de LPIPS : 4 paires (test | plus proche du train), les plus proches de la tranche."""
    rows, labels = [], []
    for lo, hi in zip(bands[:-1], bands[1:]):
        sub = test[(test["lpips"] >= lo) & (test["lpips"] < hi)].sort_values("lpips").head(4)
        rows.append(np.stack([im for i, j in zip(sub["index"], sub["lpips_nn"]) for im in (x_test[i], x_train[j])]))
        labels.append(f"LPIPS [{lo:.2f} ; {hi:.2f}[\n(n = {((test['lpips'] >= lo) & (test['lpips'] < hi)).sum()})")
    n = max(len(r) for r in rows) // 2
    save_image_grid(rows, labels, path, "Quasi-doublons test → train (images réelles, aucune n'est générée)",
                    col_titles=["test", "train"] * n, synthetic_cols=[False, False] * n, title_note=False)


def ecdf_plot(df: pd.DataFrame, thresholds: list[float], path) -> None:
    """Fonctions de répartition complètes des distances au plus proche voisin du train ; seuils de quasi-doublon."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, metric in zip(axes, ("lpips", "l2")):
        for src in ("test_real", "cvae", "cgan"):
            v = np.sort(df[df.source == src][metric].to_numpy())
            ax.step(v, np.arange(1, len(v) + 1) / len(v), where="post", color=COLORS[src], linewidth=2,
                    label=f"{LABELS[src]} (n = {len(v)})")
        if metric == "lpips":
            for th in thresholds:
                ax.axvline(th, color="black", linestyle=":", linewidth=1)
                ax.text(th, 0.5, f" {th}", fontsize=8, rotation=90, va="center")
        ax.set_xlim(0, df[metric].quantile(0.995))
        ax.set(xlabel=f"{metric.upper()} au plus proche voisin du train", ylabel="part cumulée",
               title=f"Distribution complète — {metric.upper()}")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def impact(test: pd.DataFrame, thresholds: list[float], rare: list[int], n_test: int) -> pd.DataFrame:
    """Métriques (moyennes sur les graines) et différences des comparaisons de la phase 6 sur le test complet,
    sans ses quasi-doublons, et sur ses quasi-doublons seuls (optimisme des scores absolus), pour chaque seuil."""
    df = pd.read_csv(ROOT / "results" / "tables" / "utility.csv")
    subsets = {"full": np.arange(n_test)}
    for th in thresholds:
        dup = test.loc[test["lpips"] < th, "index"].to_numpy()
        subsets[f"no_dup_{th}"] = np.setdiff1d(np.arange(n_test), dup)
        subsets[f"only_dup_{th}"] = np.sort(dup)
    rows = []
    for exp, ref in [("baseline_b", None)] + COMPARISONS:
        if exp not in set(df.experiment) or (ref and ref not in set(df.experiment)):
            continue
        y, pa = load_preds(df[df.experiment == exp]["run"].tolist())
        pb = load_preds(df[df.experiment == ref]["run"].tolist())[1] if ref else None
        for name, idx in subsets.items():
            sa = scores(y, pa, idx, rare, 7)
            acc = float(np.mean([(p[idx] == y[idx]).mean() for p in pa]))
            row = {"experiment": exp, "reference": ref or "", "subset": name, "n_test": len(idx),
                   "n_rare": int(np.isin(y[idx], rare).sum()), "accuracy": acc,
                   "rare_recall": sa["rare_recall"], "macro_f1": sa["macro_f1"]}
            if ref:
                sb = scores(y, pb, idx, rare, 7)
                row.update(rare_recall_diff=sa["rare_recall"] - sb["rare_recall"], macro_f1_diff=sa["macro_f1"] - sb["macro_f1"])
            rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/memorization.yaml")
    cfg = load_yaml(ROOT / parser.parse_args().config)
    nd = cfg["near_duplicates"]
    data_cfg = load_yaml(ROOT / cfg["data_config"])
    names = class_names(data_cfg)
    x_train, _ = load_split(data_cfg, "train")
    x_test, _ = load_split(data_cfg, "test")
    df = pd.read_csv(ROOT / cfg["tables_dir"] / "memorization.csv")
    test = df[df.source == "test_real"]
    tables, figs = ROOT / cfg["tables_dir"], ROOT / cfg["figures_dir"]
    counts = count_table(test, nd["thresholds"], names)
    counts.to_csv(tables / "near_duplicates.csv", index=False)
    print(counts.to_string(index=False))
    example_grid(test, nd["bands"], x_test, x_train, names, figs / "near_duplicates_examples.png")
    ecdf_plot(df, nd["impact_thresholds"], figs / "ecdf_distances.png")
    rare = [int(c) for c in cfg["rare_classes"]]
    imp = impact(test, nd["impact_thresholds"], rare, len(x_test))
    imp.to_csv(tables / "near_duplicates_impact.csv", index=False)
    print(imp[imp.subset.str.startswith(("full", "no_dup"))].round(3).to_string(index=False))
    shares = []  # part des images de chaque source sous chaque seuil (toutes classes et classes rares)
    for src, g in df.groupby("source", sort=False):
        r = g[g.class_id.isin(rare)]
        shares += [{"source": src, "threshold_lpips": th, "share_all": (g.lpips < th).mean(),
                    "share_rare": (r.lpips < th).mean()} for th in nd["thresholds"] + nd["impact_thresholds"]]
    shares = pd.DataFrame(shares).drop_duplicates(["source", "threshold_lpips"]).sort_values(["source", "threshold_lpips"])
    shares.to_csv(tables / "near_duplicates_shares.csv", index=False)
    print(shares.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
