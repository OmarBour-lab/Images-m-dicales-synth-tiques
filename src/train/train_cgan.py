"""Entraîne le cGAN (phase 4) : budget fixe, FID du générateur EMA toutes les `fid.every` epochs, meilleur
checkpoint = FID minimale (référence : validation, jamais le test).

Usage : .venv\\Scripts\\python -m src.train.train_cgan --config configs/cgan.yaml [--hardware kaggle]
Debug : ajouter `--subset 500 --epochs 1` (FID à la fin ; sorties dans le dossier du run, pas dans results/).
"""
import argparse
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from torch import nn
from torchvision.transforms import v2

from src.data.dermamnist import ROOT, class_counts, class_names, classes_in_group, load_split
from src.data.loaders import class_balancing_weights, make_train_loader, subset_indices
from src.eval.fid import build_inception, cached_features, fid_from_features, inception_features
from src.eval.samples import save_image_grid, save_loss_curves
from src.models.cgan import (build_cgan, d_hinge_loss, g_hinge_loss, intra_class_diversity, make_ema, sample,
                              to_uint8, update_ema)
from src.train.train_classifier import make_run_dir
from src.utils.checkpoint import load_checkpoint, save_checkpoint
from src.utils.config import add_common_args, config_from_args, load_yaml
from src.utils.env import autocast, get_device, hardware_name, make_grad_scaler, peak_memory_gb, resolve_amp_dtype
from src.utils.seed import set_seed


def prepare_data(cfg: dict[str, Any]) -> dict[str, Any]:
    """Train (sous-ensemble éventuel), poids ∝ 1/effectif^power, référence FID, noms de classes."""
    data_cfg = load_yaml(ROOT / cfg["data_config"])
    x_train, y_train = load_split(data_cfg, "train")
    idx = subset_indices(len(y_train), cfg.get("subset"), cfg["seed"])
    x_train, y_train = x_train[idx], y_train[idx]
    x_ref, y_ref = load_split(data_cfg, cfg["fid"]["reference_split"])
    rare = classes_in_group(class_counts(data_cfg), "rare")
    names = [f"{n[:24]}{' (rare)' if c in rare else ''}" for c, n in enumerate(class_names(data_cfg))]
    return {"x_train": x_train, "y_train": y_train, "x_ref": x_ref, "y_ref": y_ref, "names": names,
            "weights": class_balancing_weights(y_train, cfg["sampling"]["class_weight_power"]),
            "samples_per_epoch": len(y_train) if cfg.get("subset") is not None else cfg["samples_per_epoch"],
            "ref_cache": ROOT / cfg["cache_dir"] / f"inception_{data_cfg['dataset']}{data_cfg['size']}_{cfg['fid']['reference_split']}.npy"}


def compute_fid(g_ema, data, cfg, inception, device) -> float:
    """FID entre `n_generated` images EMA (classes réparties comme la référence) et les images réelles de référence."""
    f = cfg["fid"]
    real = cached_features(inception, data["x_ref"], data["ref_cache"], f["batch_size"], device)
    counts = np.bincount(data["y_ref"], minlength=g_ema.num_classes)
    per_class = np.round(counts / counts.sum() * f["n_generated"]).astype(int)
    fake = np.concatenate([sample(g_ema, c, int(n), 10_000 + c, device, f["batch_size"])
                           for c, n in enumerate(per_class) if n > 0])
    fid = fid_from_features(real, inception_features(inception, fake, f["batch_size"], device))
    if device.type == "cuda":
        torch.cuda.empty_cache()  # rend la mémoire de la FID (GPU partagé avec d'autres runs)
    return fid


def train_one_epoch(g, d, g_ema, loader, opt_g, opt_d, sc_g, sc_d, device, dtype, cfg) -> dict[str, float]:
    """Une epoch : `n_dis` pas de D (hinge) puis un pas de G, mise à jour de l'EMA."""
    g.train(), d.train()
    sums, n = {"d_loss": 0.0, "g_loss": 0.0, "d_real": 0.0, "d_fake": 0.0}, 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        for _ in range(cfg["optim"]["n_dis"]):
            z = torch.randn(len(y), g.z_dim, device=device)
            with autocast(device, dtype):
                real_logits, fake_logits = d(x, y), d(g(z, y).detach(), y)
            d_loss = d_hinge_loss(real_logits, fake_logits)
            opt_d.zero_grad(set_to_none=True)
            sc_d.scale(d_loss).backward()
            sc_d.step(opt_d)
            sc_d.update()
        z = torch.randn(len(y), g.z_dim, device=device)
        with autocast(device, dtype):
            g_logits = d(g(z, y), y)
        g_loss = g_hinge_loss(g_logits)
        opt_g.zero_grad(set_to_none=True)
        sc_g.scale(g_loss).backward()
        sc_g.step(opt_g)
        sc_g.update()
        update_ema(g_ema, g, cfg["ema_decay"])
        for k, v in (("d_loss", d_loss), ("g_loss", g_loss), ("d_real", real_logits.float().mean()),
                     ("d_fake", fake_logits.float().mean())):
            sums[k] += v.item() * len(y)
        n += len(y)
    return {k: v / n for k, v in sums.items()}


def fit(cfg: dict[str, Any], data: dict[str, Any], run_dir: Path, device, dtype) -> tuple[nn.Module, int, float]:
    """Budget fixe d'epochs ; FID toutes les `fid.every` epochs et à la dernière ; renvoie (G EMA, meilleure epoch, FID)."""
    g, d = build_cgan(cfg["model"])
    g, d = g.to(device), d.to(device)
    g_ema = make_ema(g)
    o = cfg["optim"]
    opt_g = torch.optim.Adam(g.parameters(), lr=o["lr_g"], betas=tuple(o["betas"]))
    opt_d = torch.optim.Adam(d.parameters(), lr=o["lr_d"], betas=tuple(o["betas"]))
    sc_g, sc_d = make_grad_scaler(device, dtype), make_grad_scaler(device, dtype)
    aug = cfg["augment"]
    transform = v2.Compose([v2.ToImage(), v2.RandomHorizontalFlip(aug["hflip_p"]), v2.RandomVerticalFlip(aug["vflip_p"]),
                            v2.ToDtype(torch.float32, scale=True), v2.Normalize(cfg["normalize"]["mean"], cfg["normalize"]["std"])])
    loader = make_train_loader(data["x_train"], data["y_train"], transform, cfg["batch_size"],
                               cfg["hardware"]["num_workers"], data["weights"], data["samples_per_epoch"])
    nets = nn.ModuleDict({"g": g, "d": d, "g_ema": g_ema})
    start, best, best_epoch, log = 1, float("inf"), 0, []
    if cfg.get("resume"):
        state = load_checkpoint(cfg["resume"], nets, opt_g, sc_g, map_location=device)
        ex = state["extra"]
        opt_d.load_state_dict(ex["opt_d"]), sc_d.load_state_dict(ex["sc_d"])
        start, best, best_epoch, log = state["epoch"] + 1, ex["best"], ex["best_epoch"], ex["log"]
    inception = build_inception(device)
    dv = cfg["diversity"]
    real_div = intra_class_diversity([data["x_ref"][data["y_ref"] == c][:dv["n_per_class"]] for c in range(g.num_classes)])
    print("Diversité réelle (validation, par classe) :", np.round(real_div, 1), flush=True)
    for epoch in range(start, cfg["epochs"] + 1):
        t0 = time.time()
        row = {"epoch": epoch, **train_one_epoch(g, d, g_ema, loader, opt_g, opt_d, sc_g, sc_d, device, dtype, cfg)}
        row.update(fid=np.nan, diversity=np.nan, diversity_min=np.nan)
        if epoch % cfg["fid"]["every"] == 0 or epoch == cfg["epochs"]:
            row["fid"] = compute_fid(g_ema, data, cfg, inception, device)
            div = intra_class_diversity([sample(g_ema, c, dv["n_per_class"], 20_000 + c, device)
                                         for c in range(g.num_classes)])
            row.update(diversity=float(div.mean()), diversity_min=float(div.min()))
            if row["fid"] < best:
                best, best_epoch = row["fid"], epoch
                save_checkpoint(run_dir / "best.pt", nets, opt_g, epoch, sc_g)
        row.update({"seconds": time.time() - t0, "peak_vram_gb": peak_memory_gb()})
        log.append(row)
        print(" | ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in row.items()), flush=True)
        save_checkpoint(run_dir / "last.pt", nets, opt_g, epoch, sc_g,
                        extra={"opt_d": opt_d.state_dict(), "sc_d": sc_d.state_dict(), "best": best,
                               "best_epoch": best_epoch, "log": log})
        pd.DataFrame(log).to_csv(run_dir / "log.csv", index=False)
        if epoch == dv["abort_epoch"] and row["diversity"] < dv["abort_below"]:
            print(f"ARRÊT : diversité intra-classe {row['diversity']:.2f} < {dv['abort_below']} à l'epoch {epoch} "
                  "(effondrement de mode persistant)", flush=True)
            break
    load_checkpoint(run_dir / "best.pt", nets, map_location=device)
    return g_ema, best_epoch, best


def save_outputs(cfg, data, g_ema, run_dir: Path, debug: bool, device) -> None:
    """Grilles (une ligne par classe), interpolation latente, courbes de pertes et de FID, CSV de la FID."""
    o, k = cfg["outputs"], g_ema.num_classes
    out_dir = run_dir / "samples" if debug else ROOT / cfg["samples_dir"]
    fig_dir = run_dir if debug else ROOT / cfg["figures_dir"]
    rows = [sample(g_ema, c, o["n_per_class"], o["sample_seed"] + c, device) for c in range(k)]
    save_image_grid(rows, data["names"], out_dir / "samples_per_class.png", "cGAN (EMA) — échantillons par classe")
    gen = torch.Generator().manual_seed(o["sample_seed"])
    z0, z1 = torch.randn(2, g_ema.z_dim, generator=gen).to(device)
    t = torch.linspace(0, 1, o["n_interp_steps"], device=device)[:, None]
    z = (1 - t) * z0 + t * z1
    with torch.no_grad():
        interp = [to_uint8(g_ema(z, torch.full((len(z),), c, device=device))) for c in range(k)]
    save_image_grid(interp, data["names"], out_dir / "interpolation.png", "cGAN — interpolation latente z0 → z1 (même z par colonne)")
    log = pd.read_csv(run_dir / "log.csv")
    save_loss_curves(log, ["d_loss", "g_loss", "d_real", "d_fake"], fig_dir / "cgan_losses.png", "cGAN — pertes et scores de D")
    cols = ["epoch", "fid"] + [c for c in ("diversity", "diversity_min") if c in log]
    fid = log.dropna(subset=["fid"])[cols].assign(hardware=hardware_name(), run=run_dir.name)
    if "diversity" in fid:
        save_loss_curves(fid, ["diversity", "diversity_min"], fig_dir / "cgan_diversity.png",
                         "cGAN — diversité intra-classe (écart-type des pixels, 16 images / classe)")
    save_loss_curves(fid, ["fid"], fig_dir / "cgan_fid.png", f"cGAN — FID (EMA, référence : {cfg['fid']['reference_split']})")
    fid.to_csv((run_dir if debug else ROOT / cfg["tables_dir"]) / "cgan_fid_curve.csv", index=False)


def main() -> None:
    parser = add_common_args(argparse.ArgumentParser(description=__doc__))
    cfg = config_from_args(parser.parse_args())
    set_seed(cfg["seed"])
    run_dir = make_run_dir(cfg)
    with open(run_dir / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)
    data = prepare_data(cfg)
    device = get_device(cfg["hardware"]["device"])
    dtype = resolve_amp_dtype(cfg["hardware"]["amp_dtype"] if cfg["use_amp"] else "fp32", device)
    print(f"Run : {run_dir.name} | train {len(data['y_train'])} images | {data['samples_per_epoch']} images / epoch | "
          f"AMP {dtype} | {hardware_name()}", flush=True)
    g_ema, best_epoch, best_fid = fit(cfg, data, run_dir, device, dtype)
    save_outputs(cfg, data, g_ema, run_dir, cfg.get("subset") is not None, device)
    print(f"Meilleure FID : {best_fid:.2f} (epoch {best_epoch})", flush=True)


if __name__ == "__main__":
    main()
