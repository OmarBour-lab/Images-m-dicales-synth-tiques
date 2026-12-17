"""Phase 7 : les générateurs recopient-ils le train ?

Usage : .venv\\Scripts\\python -m src.eval.memorization --config configs/memorization.yaml
Pour chaque image (synthétique, ou test réel en référence), plus proche voisin dans le train :
- distance L2 en pixels (images en [0, 1], RMSE par pixel) sur tout le train ;
- distance perceptuelle LPIPS (AlexNet) sur les `lpips_candidates` plus proches voisins L2 (pré-filtrage).
Si les synthétiques sont nettement plus proches du train que le test réel, c'est un signe de copie.
Sorties : results/tables/memorization.csv (une ligne par image), memorization_summary.csv,
results/figures/memorization/ (histogrammes, 10 paires les plus proches par modèle, bandeau sur le synthétique).
"""
import argparse
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.data.dermamnist import ROOT, class_names, load_split
from src.eval.samples import save_image_grid
from src.utils.config import load_yaml
from src.utils.env import get_device


def to_unit(images: np.ndarray, device: torch.device) -> torch.Tensor:
    """uint8 (N, H, W, 3) -> float (N, 3, H, W) en [0, 1]."""
    return torch.from_numpy(images).to(device).permute(0, 3, 1, 2).float().div_(255)


@torch.no_grad()
def l2_neighbors(query: np.ndarray, train: np.ndarray, k: int, device: torch.device, batch: int = 256) -> tuple[np.ndarray, np.ndarray]:
    """k plus proches voisins L2 de chaque image de `query` dans `train` ; renvoie (RMSE par pixel (N, k), indices (N, k))."""
    t = to_unit(train, device).flatten(1)
    dims = t.shape[1]
    dist, idx = [], []
    for i in range(0, len(query), batch):
        d = torch.cdist(to_unit(query[i:i + batch], device).flatten(1), t)
        v, j = d.topk(k, dim=1, largest=False)
        dist.append((v / dims ** 0.5).cpu()), idx.append(j.cpu())
    return torch.cat(dist).numpy(), torch.cat(idx).numpy()


@torch.no_grad()
def lpips_nearest(query: np.ndarray, train: np.ndarray, cand: np.ndarray, net, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    """Parmi les candidats L2 `cand` (N, k), voisin de plus petite distance LPIPS ; renvoie (distance (N,), indice (N,))."""
    k = cand.shape[1]
    best_d, best_i = [], []
    for i in range(len(query)):
        q = to_unit(query[i:i + 1], device).mul(2).sub(1).expand(k, -1, -1, -1)
        r = to_unit(train[cand[i]], device).mul(2).sub(1)
        d = net(q, r).flatten().cpu().numpy()
        best_d.append(d.min()), best_i.append(cand[i, d.argmin()])
    return np.array(best_d), np.array(best_i)


def query_sets(cfg: dict[str, Any], x_test, y_test) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Images interrogées : test réel (référence) et, par modèle, les images de la phase 6
    (rare.npz en entier + `n_per_class_tstr` images par classe de tstr.npz)."""
    sets = {"test_real": (x_test, y_test)}
    for m in cfg["models"]:
        parts = []
        for f in ("rare", "tstr"):
            with np.load(ROOT / cfg["synthetic_dir"] / m / f"{f}.npz") as d:
                x, y = d["images"], d["labels"]
            if f == "tstr":
                keep = np.concatenate([np.flatnonzero(y == c)[: cfg["n_per_class_tstr"]] for c in np.unique(y)])
                x, y = x[keep], y[keep]
            parts.append((x, y))
        sets[m] = (np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts]))
    return sets


def plot_histograms(df: pd.DataFrame, cfg: dict[str, Any], out_dir, rare: list[int]) -> None:
    colors = {"test_real": "#8c8c8c", "cvae": "#257de0", "cgan": "#f47230"}
    labels = {"test_real": "test réel → train (référence)", "cvae": "CVAE → train", "cgan": "cGAN → train"}
    for metric, xl in (("l2", "RMSE pixel au plus proche voisin du train"), ("lpips", "LPIPS au plus proche voisin du train")):
        fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
        for ax, (title, sub) in zip(axes, (("toutes classes", df), ("classes rares", df[df.class_id.isin(rare)]))):
            bins = np.linspace(0, sub[metric].quantile(0.995), 50)
            for s in ("test_real", *cfg["models"]):
                v = sub[sub.source == s][metric]
                ax.hist(v, bins=bins, density=True, histtype="step", linewidth=2, color=colors[s], label=f"{labels[s]} (n = {len(v)})")
            ax.set(title=f"{metric.upper()} — {title}", xlabel=xl, ylabel="densité")
            ax.spines[["top", "right"]].set_visible(False)
            ax.legend(fontsize=8, frameon=False)
        fig.tight_layout()
        fig.savefig(out_dir / f"hist_{metric}.png", dpi=130)
        plt.close(fig)


def concentration(df: pd.DataFrame, y_train: np.ndarray, classes: list[int]) -> pd.DataFrame:
    """Concentration des plus proches voisins (LPIPS) par source et classe : nombre de voisins distincts, part des
    images couverte par les 5 voisins les plus fréquents, part des voisins de la même classe."""
    rows = []
    for (src, c), g in df[df.class_id.isin(classes)].groupby(["source", "class_id"], sort=False):
        counts = g["lpips_nn"].value_counts()
        rows.append({"source": src, "class_id": c, "n": len(g), "distinct_nn": len(counts),
                     "top5_nn_share": counts.head(5).sum() / len(g), "nn_same_class": (y_train[g["lpips_nn"]] == c).mean(),
                     "lpips_median": g["lpips"].median(), "lpips_p05": g["lpips"].quantile(0.05)})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/memorization.yaml")
    cfg = load_yaml(ROOT / parser.parse_args().config)
    import lpips

    device = get_device("auto")
    data_cfg = load_yaml(ROOT / cfg["data_config"])
    names = class_names(data_cfg)
    x_train, y_train = load_split(data_cfg, "train")
    x_test, y_test = load_split(data_cfg, "test")
    net = lpips.LPIPS(net=cfg["lpips_net"], verbose=False).to(device).eval()
    rows = []
    for src, (x, y) in query_sets(cfg, x_test, y_test).items():
        d_l2, cand = l2_neighbors(x, x_train, cfg["lpips_candidates"], device)
        d_lp, nn_lp = lpips_nearest(x, x_train, cand, net, device)
        rows.append(pd.DataFrame({"source": src, "index": np.arange(len(y)), "class_id": y, "l2": d_l2[:, 0],
                                  "l2_nn": cand[:, 0], "nn_same_class": y_train[cand[:, 0]] == y,
                                  "lpips": d_lp, "lpips_nn": nn_lp}))
        print(src, len(y), "images ; médianes L2 %.4f LPIPS %.4f" % (np.median(d_l2[:, 0]), np.median(d_lp)), flush=True)
    df = pd.concat(rows, ignore_index=True)
    tables = ROOT / cfg["tables_dir"]
    df.to_csv(tables / "memorization.csv", index=False)
    ref = df[df.source == "test_real"]
    summary = []
    for src, g in df.groupby("source", sort=False):
        s = {"source": src, "n": len(g)}
        for m in ("l2", "lpips"):
            q = ref[m].quantile(cfg["reference_quantile"])  # seuil : 1er centile du test réel → train
            s.update({f"{m}_median": g[m].median(), f"{m}_p05": g[m].quantile(0.05), f"{m}_min": g[m].min(),
                      f"{m}_frac_below_test_q": (g[m] < q).mean(), f"{m}_test_q": q})
        summary.append(s)
    pd.DataFrame(summary).to_csv(tables / "memorization_summary.csv", index=False)
    concentration(df, y_train, [int(c) for c in cfg["rare_classes"]] + [int(cfg["control_class"])]).to_csv(
        tables / "memorization_concentration.csv", index=False)
    out_dir = ROOT / cfg["figures_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    rare = [int(c) for c in cfg["rare_classes"]]
    plot_histograms(df, cfg, out_dir, rare)
    sets = query_sets(cfg, x_test, y_test)
    for src in ("test_real", *cfg["models"]):
        top = df[df.source == src].nsmallest(cfg["n_pairs"], "lpips")
        q = sets[src][0][top["index"].to_numpy()]
        nn = x_train[top["lpips_nn"].to_numpy()]
        rows_img = [np.stack([a, b]) for a, b in zip(q, nn)]
        labels = [f"{names[c][:14]} LPIPS {d:.3f}" for c, d in zip(top["class_id"], top["lpips"])]
        synthetic = src != "test_real"
        save_image_grid(rows_img, labels, out_dir / f"top{cfg['n_pairs']}_pairs_{src}.png",
                        f"{src} : 10 paires les plus proches du train (LPIPS)",
                        col_titles=["requête" if not synthetic else "générée", "plus proche (train)"],
                        synthetic_cols=[synthetic, False])
    print(pd.DataFrame(summary).round(4).to_string())


if __name__ == "__main__":
    main()
