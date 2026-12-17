"""Phase 5 : qualité des images générées par le CVAE et le cGAN.

Usage : .venv\\Scripts\\python -m src.eval.gen_quality --config configs/eval.yaml
- global : FID, KID, précision / rappel génératifs (k = 3), images générées dans les proportions de classes du test ;
- par classe : KID (FID donnée avec avertissement : trop peu d'images réelles), précision / rappel, taux de bonne
  classe par le classifieur (b) ; 1000 images générées par classe ;
- témoin `real_train` : images réelles du train à la place des images générées (même protocole).
Écrit results/tables/generation_quality.csv et la grille réel / CVAE / cGAN (bandeau sur les images générées).
"""
import argparse
from typing import Any

import numpy as np
import pandas as pd
import torch

from src.data.dermamnist import ROOT, class_names, load_split
from src.data.loaders import to_eval_tensor
from src.eval.fid import build_inception, cached_features, fid_from_features, inception_features
from src.eval.samples import save_image_grid
from src.generate import load_generator
from src.models.classifier import build_classifier
from src.utils.checkpoint import load_checkpoint
from src.utils.config import load_yaml
from src.utils.env import get_device


def kid(f_real: np.ndarray, f_fake: np.ndarray, n_subsets: int, max_size: int, seed: int) -> tuple[float, float]:
    """KID (MMD² sans biais, noyau polynomial cubique) moyenné sur des sous-ensembles ; renvoie (moyenne, écart-type)."""
    rng = np.random.default_rng(seed)
    m = min(max_size, len(f_real), len(f_fake))
    d = f_real.shape[1]
    vals = []
    for _ in range(n_subsets):
        x = f_real[rng.choice(len(f_real), m, replace=False)]
        y = f_fake[rng.choice(len(f_fake), m, replace=False)]
        kxx, kyy, kxy = [(a @ b.T / d + 1) ** 3 for a, b in ((x, x), (y, y), (x, y))]
        off = lambda k: (k.sum() - np.trace(k)) / (m * (m - 1))
        vals.append(off(kxx) + off(kyy) - 2 * kxy.mean())
    return float(np.mean(vals)), float(np.std(vals))


def precision_recall(f_real: np.ndarray, f_fake: np.ndarray, k: int) -> tuple[float, float]:
    """Précision (part des générées dans la variété réelle) et rappel (part des réelles dans la variété générée),
    variétés estimées par des boules de rayon = distance au k-ième plus proche voisin."""
    r, f = torch.from_numpy(f_real).float(), torch.from_numpy(f_fake).float()
    radius = lambda a: torch.cdist(a, a).kthvalue(k + 1, dim=1).values  # +1 : distance à soi-même = 0
    rr, rf = radius(r), radius(f)
    d = torch.cdist(f, r)  # (n_fake, n_real)
    precision = (d <= rr[None, :]).any(dim=1).float().mean().item()
    recall = (d.T <= rf[None, :]).any(dim=1).float().mean().item()
    return precision, recall


def class_accuracy(cfg: dict[str, Any], images: np.ndarray, target: int, device: torch.device) -> float:
    """Part des images classées dans la classe `target` par le classifieur (b) de référence."""
    model = cfg["_classifier"]
    x = to_eval_tensor(images, cfg["_cls_cfg"]["normalize"])
    preds = []
    with torch.no_grad():
        for xb in x.split(cfg["classifier"]["batch_size"]):
            preds.append(model(xb.to(device)).argmax(1).cpu())
    return float((torch.cat(preds).numpy() == target).mean())


def row_metrics(cfg, f_real, f_fake, fake_images, target, seed) -> dict[str, float]:
    """Métriques d'une ligne du CSV (global si `target` est None)."""
    k_mean, k_std = kid(f_real, f_fake, cfg["kid"]["n_subsets"], cfg["kid"]["max_subset_size"], seed)
    # précision / rappel sur des échantillons de même taille (sinon les rayons des k-NN ne sont pas comparables)
    prec, rec = precision_recall(f_real, f_fake[: len(f_real)], cfg["prdc_k"])
    out = {"n_real": len(f_real), "n_gen": len(f_fake), "fid": fid_from_features(f_real, f_fake),
           "kid": k_mean, "kid_std": k_std, "precision": prec, "recall": rec}
    if target is not None:
        out["class_accuracy"] = class_accuracy(cfg, fake_images, target, cfg["_device"])
    out["fid_warning"] = len(f_real) < 2048  # moins d'images que de dimensions : covariance singulière, FID peu fiable
    return out


def setup(cfg: dict[str, Any], device: torch.device) -> None:
    cls_cfg = load_yaml(ROOT / cfg["classifier"]["config"])
    model = build_classifier(cls_cfg["model"]).to(device)
    load_checkpoint(ROOT / cfg["classifier"]["checkpoint"], model, map_location=device)
    cfg.update(_classifier=model.eval(), _cls_cfg=cls_cfg, _device=device)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/eval.yaml")
    cfg = load_yaml(ROOT / parser.parse_args().config)
    device = get_device("auto")
    data_cfg = load_yaml(ROOT / cfg["data_config"])
    names = class_names(data_cfg)
    x_ref, y_ref = load_split(data_cfg, cfg["reference_split"])
    x_train, y_train = load_split(data_cfg, "train")
    setup(cfg, device)
    net = build_inception(device)
    bs = cfg["inception_batch_size"]
    f_ref = cached_features(net, x_ref, ROOT / cfg["cache_dir"] / f"inception_{data_cfg['dataset']}{data_cfg['size']}_{cfg['reference_split']}.npy", bs, device)
    f_train = cached_features(net, x_train, ROOT / cfg["cache_dir"] / f"inception_{data_cfg['dataset']}{data_cfg['size']}_train.npy", bs, device)
    gen_cfg = load_yaml(ROOT / cfg["generate_config"])
    ref_counts = np.bincount(y_ref, minlength=len(names))
    rng = np.random.default_rng(cfg["seed_eval"])
    rows, grid = [], {"real": [x_ref[y_ref == c][: cfg["grid_n_per_source"]] for c in range(len(names))]}
    sources = ["real_train", *cfg["models"]]
    for src in sources:
        if src == "real_train":  # témoin : images réelles du train, mêmes tailles
            idx = {c: rng.permutation(np.flatnonzero(y_train == c))[: max(cfg["n_per_class"], ref_counts[c])]
                   for c in range(len(names))}
            per_class = {c: x_train[i] for c, i in idx.items()}
            feats = {c: f_train[i] for c, i in idx.items()}
        else:
            sampler = load_generator(src, gen_cfg, device)
            per_class = {c: sampler(c, max(cfg["n_per_class"], int(ref_counts[c])), cfg["seed_eval"] + c) for c in range(len(names))}
            feats = {c: inception_features(net, per_class[c], bs, device) for c in per_class}
            grid[src] = [per_class[c][: cfg["grid_n_per_source"]] for c in range(len(names))]
        f_glob = np.concatenate([feats[c][: ref_counts[c]] for c in feats])  # proportions du test
        rows.append({"source": src, "scope": "global", "class_id": -1, "class_name": "all",
                     **row_metrics(cfg, f_ref, f_glob, None, None, cfg["seed_eval"])})
        for c in range(len(names)):
            n = min(cfg["n_per_class"], len(per_class[c]))
            rows.append({"source": src, "scope": "class", "class_id": c, "class_name": names[c],
                         **row_metrics(cfg, f_ref[y_ref == c], feats[c][:n], per_class[c][:n], c, cfg["seed_eval"] + c)})
            print(rows[-1], flush=True)
    for c in range(len(names)):  # témoin du taux de bonne classe : test réel (= rappel du classifieur)
        rows.append({"source": "real_test", "scope": "class", "class_id": c, "class_name": names[c],
                     "n_real": int(ref_counts[c]), "class_accuracy": class_accuracy(cfg, x_ref[y_ref == c], c, device)})
    out = ROOT / cfg["out_csv"]
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print("->", out)
    imgs = [np.concatenate([grid[s][c] for s in ("real", *cfg["models"])]) for c in range(len(names))]
    k = cfg["grid_n_per_source"]
    save_image_grid(imgs, [n[:24] for n in names], ROOT / cfg["grid_path"], "Réel (test) | CVAE | cGAN",
                    col_titles=["réel"] * k + ["CVAE"] * k + ["cGAN"] * k,
                    synthetic_cols=[False] * k + [True] * 2 * k)


if __name__ == "__main__":
    main()
