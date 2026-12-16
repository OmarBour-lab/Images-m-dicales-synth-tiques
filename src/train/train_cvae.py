"""Entraîne le CVAE conditionnel (phase 3) puis produit grilles, reconstructions, interpolation et courbes.

Usage : .venv\\Scripts\\python -m src.train.train_cvae --config configs/cvae.yaml
Debug : ajouter `--subset 500 --epochs 1` (sorties écrites dans le dossier du run, pas dans results/).
Meilleur checkpoint choisi sur la perte de validation (reconstruction + β_final·KL), jamais sur le test.
"""
import argparse
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from torchvision.transforms import v2

from src.data.dermamnist import ROOT, class_counts, class_names, classes_in_group, load_split
from src.data.loaders import class_balancing_weights, make_train_loader, subset_indices, to_eval_tensor
from src.eval.samples import save_image_grid, save_loss_curves
from src.models.cvae import CVAE, build_cvae, kl_divergence, kl_weight, reconstruction_loss, sample, to_uint8
from src.train.train_classifier import make_run_dir
from src.utils.checkpoint import load_checkpoint, save_checkpoint
from src.utils.config import add_common_args, config_from_args, load_yaml
from src.utils.env import autocast, get_device, make_grad_scaler, peak_memory_gb, resolve_amp_dtype
from src.utils.seed import set_seed

UNIT = {"mean": [0.0] * 3, "std": [1.0] * 3}  # images en [0, 1], sans normalisation
VAL_SEED = 0  # bruit de reparamétrisation fixe : perte de validation comparable d'une epoch à l'autre


def train_one_epoch(model, loader, optimizer, scaler, device, dtype, beta: float, accum: int, clip: float) -> dict[str, float]:
    """Une epoch (gradient écrêté à la norme `clip`) ; renvoie les moyennes par image de la reconstruction, du KL et de la perte."""
    model.train()
    sums, n = {"recon": 0.0, "kl": 0.0, "loss": 0.0}, 0
    optimizer.zero_grad(set_to_none=True)
    for step, (x, y) in enumerate(loader, start=1):
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with autocast(device, dtype):
            x_hat, mu, logvar = model(x, y)
        recon, kl = reconstruction_loss(x_hat, x), kl_divergence(mu, logvar)
        loss = recon + beta * kl
        scaler.scale(loss / accum).backward()
        if step % accum == 0 or step == len(loader):
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
        for k, v in (("recon", recon), ("kl", kl), ("loss", loss)):
            sums[k] += v.item() * len(y)
        n += len(y)
    return {k: v / n for k, v in sums.items()}


@torch.no_grad()
def validate(model, x_val, y_val, batch_size: int, device, dtype, beta: float) -> dict[str, float]:
    """Perte de validation (reconstruction + β·KL) avec un bruit de reparamétrisation fixé."""
    model.eval()
    sums, n = {"recon": 0.0, "kl": 0.0}, 0
    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
        torch.manual_seed(VAL_SEED)
        for i in range(0, len(x_val), batch_size):
            x = x_val[i:i + batch_size].to(device)
            y = torch.as_tensor(y_val[i:i + batch_size], device=device)
            with autocast(device, dtype):
                x_hat, mu, logvar = model(x, y)
            sums["recon"] += reconstruction_loss(x_hat, x).item() * len(y)
            sums["kl"] += kl_divergence(mu, logvar).item() * len(y)
            n += len(y)
    out = {k: v / n for k, v in sums.items()}
    out["loss"] = out["recon"] + beta * out["kl"]
    return out


def prepare_data(cfg: dict[str, Any]) -> dict[str, Any]:
    """Train (sous-ensemble éventuel, poids ∝ 1/effectif^power), validation en [0, 1], noms des classes."""
    data_cfg = load_yaml(ROOT / cfg["data_config"])
    x_train, y_train = load_split(data_cfg, "train")
    idx = subset_indices(len(y_train), cfg.get("subset"), cfg["seed"])
    x_train, y_train = x_train[idx], y_train[idx]
    x_val, y_val = load_split(data_cfg, "val")
    rare = classes_in_group(class_counts(data_cfg), "rare")
    names = [f"{n[:24]}{' (rare)' if c in rare else ''}" for c, n in enumerate(class_names(data_cfg))]
    return {"x_train": x_train, "y_train": y_train, "x_val": to_eval_tensor(x_val, UNIT), "y_val": y_val,
            "weights": class_balancing_weights(y_train, cfg["sampling"]["class_weight_power"]), "names": names}


def fit(cfg: dict[str, Any], data: dict[str, Any], run_dir: Path, model: CVAE, device, dtype) -> int:
    """Entraînement avec arrêt anticipé sur la perte de validation ; renvoie l'epoch du meilleur checkpoint."""
    hw, lcfg = cfg["hardware"], cfg["loss"]
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["optim"]["lr"], betas=tuple(cfg["optim"]["betas"]))
    scaler = make_grad_scaler(device, dtype)
    aug = cfg["augment"]
    transform = v2.Compose([v2.ToImage(), v2.RandomHorizontalFlip(aug["hflip_p"]), v2.RandomVerticalFlip(aug["vflip_p"]),
                            v2.ToDtype(torch.float32, scale=True)])
    loader = make_train_loader(data["x_train"], data["y_train"], transform, hw["batch_size"], hw["num_workers"],
                               data["weights"])
    start, best, best_epoch, log = 1, float("inf"), 0, []
    if cfg.get("resume"):
        state = load_checkpoint(cfg["resume"], model, optimizer, scaler, map_location=device)
        start, best, best_epoch, log = state["epoch"] + 1, state["extra"]["best"], state["extra"]["best_epoch"], state["extra"]["log"]
    patience, warmup = cfg["early_stopping"]["patience"], lcfg["kl_warmup_epochs"]
    for epoch in range(start, cfg["epochs"] + 1):
        t0 = time.time()
        beta = kl_weight(epoch, lcfg["beta"], warmup)
        tr = train_one_epoch(model, loader, optimizer, scaler, device, dtype, beta, hw["grad_accum_steps"],
                             cfg["optim"]["grad_clip_norm"])
        va = validate(model, data["x_val"], data["y_val"], cfg["eval_batch_size"], device, dtype, lcfg["beta"])
        log.append({"epoch": epoch, "beta": beta, "train_recon": tr["recon"], "train_kl": tr["kl"],
                    "val_recon": va["recon"], "val_kl": va["kl"], "val_loss": va["loss"],
                    "seconds": time.time() - t0, "peak_vram_gb": peak_memory_gb()})
        print(" | ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in log[-1].items()), flush=True)
        if va["loss"] < best:
            best, best_epoch = va["loss"], epoch
            save_checkpoint(run_dir / "best.pt", model, optimizer, epoch, scaler)
        save_checkpoint(run_dir / "last.pt", model, optimizer, epoch, scaler,
                        extra={"best": best, "best_epoch": best_epoch, "log": log})
        pd.DataFrame(log).to_csv(run_dir / "log.csv", index=False)
        if epoch > warmup and epoch - best_epoch >= patience:
            print(f"Arrêt anticipé à l'epoch {epoch} (meilleure : {best_epoch})", flush=True)
            break
    return best_epoch


@torch.no_grad()
def save_outputs(cfg: dict[str, Any], data: dict[str, Any], model: CVAE, out_dir: Path, device) -> None:
    """Grille d'échantillons, reconstructions (validation) et interpolation latente, une ligne par classe."""
    model.eval()
    o, names, k = cfg["outputs"], data["names"], model.num_classes
    rows = [sample(model, c, o["n_per_class"], o["sample_seed"] + c, device) for c in range(k)]
    save_image_grid(rows, names, out_dir / "samples_per_class.png", "CVAE — échantillons par classe")

    pairs = []
    for c in range(k):
        idx = np.flatnonzero(data["y_val"] == c)[: o["n_recon_per_class"]]
        x = data["x_val"][idx].to(device)
        mu, _ = model.encode(x, torch.full((len(idx),), c, device=device))
        rec = to_uint8(model.decode(mu, torch.full((len(idx),), c, device=device)))
        pairs.append(np.stack([im for pair in zip(to_uint8(x), rec) for im in pair]))
    save_image_grid(pairs, names, out_dir / "reconstructions.png", "CVAE — réel / reconstruction (validation)",
                    col_titles=["réel", "recon."] * o["n_recon_per_class"],
                    synthetic_cols=[False, True] * o["n_recon_per_class"])

    gen = torch.Generator().manual_seed(o["sample_seed"])
    z0, z1 = torch.randn(2, model.latent_dim, generator=gen).to(device)
    t = torch.linspace(0, 1, o["n_interp_steps"], device=device)[:, None]
    z = (1 - t) * z0 + t * z1
    interp = [to_uint8(model.decode(z, torch.full((len(z),), c, device=device))) for c in range(k)]
    save_image_grid(interp, names, out_dir / "interpolation.png", "CVAE — interpolation latente z0 → z1 (même z par colonne)")


def main() -> None:
    parser = add_common_args(argparse.ArgumentParser(description=__doc__))
    cfg = config_from_args(parser.parse_args())
    set_seed(cfg["seed"])
    run_dir = make_run_dir(cfg)
    with open(run_dir / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)
    data = prepare_data(cfg)
    device = get_device(cfg["hardware"]["device"])
    dtype = resolve_amp_dtype(cfg["hardware"]["amp_dtype"], device)
    model = build_cvae(cfg["model"]).to(device)
    print(f"Run : {run_dir.name} | train {len(data['y_train'])} images | AMP {dtype}")
    best_epoch = fit(cfg, data, run_dir, model, device, dtype)
    load_checkpoint(run_dir / "best.pt", model, map_location=device)
    debug = cfg.get("subset") is not None
    out_dir = run_dir / "samples" if debug else ROOT / cfg["samples_dir"]
    fig_path = (run_dir if debug else ROOT / cfg["figures_dir"]) / "cvae_losses.png"
    save_outputs(cfg, data, model, out_dir, device)
    save_loss_curves(pd.read_csv(run_dir / "log.csv"), ["train_recon", "train_kl", "val_loss", "beta"], fig_path,
                     "CVAE — courbes d'entraînement")
    print(f"Meilleure epoch : {best_epoch} -> {out_dir}")


if __name__ == "__main__":
    main()
