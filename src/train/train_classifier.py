"""Entraîne le classifieur de référence sur les images réelles (phase 2).

Protocole figé : budget fixe de `epochs` epochs de `samples_per_epoch` images, cosinus sur tout le budget,
évaluation principale sur le checkpoint final ; le meilleur checkpoint (macro-F1 de validation) est une
information secondaire (colonnes `best_ckpt_*`).

Usage : .venv\\Scripts\\python -m src.train.train_classifier --config configs/classifier.yaml --variant b --seed 0
Debug : ajouter `--subset 500 --epochs 1` (epoch = taille du sous-ensemble ; résultat non écrit dans `results_csv`).
Écrit dans `runs/<date>_<expérience>_s<graine>/` : config, log.csv, last.pt, best.pt, test_metrics.json.
"""
import argparse
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from torch import nn

from src.data.dermamnist import ROOT, class_counts, classes_in_group, load_split
from src.data.loaders import (anchored_oversampling_weights, build_transform, make_train_loader, oversampling_weights,
                              subset_indices, to_eval_tensor)
from src.eval.metrics import bootstrap_ci, classification_metrics
from src.models.classifier import build_classifier
from src.utils.checkpoint import load_checkpoint, save_checkpoint
from src.utils.config import add_common_args, config_from_args, load_yaml
from src.utils.env import autocast, get_device, hardware_name, make_grad_scaler, peak_memory_gb, resolve_amp_dtype
from src.utils.seed import set_seed

CI_KEYS = ["macro_f1", "rare_recall", "rare_f1", "balanced_accuracy"]
SECONDARY_KEYS = ["macro_f1", "balanced_accuracy", "rare_recall", "rare_f1"]  # meilleur checkpoint (val)


def parse_config() -> dict[str, Any]:
    """Config de base + variante choisie (`--variant`) + config matérielle + surcharges CLI."""
    parser = add_common_args(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--variant", required=True, help="Clé de `variants` dans la config (a | b | aug100 | aug200 | tstr)")
    parser.add_argument("--generator", default=None, help="cvae | cgan (variantes avec images synthétiques)")
    parser.add_argument("--results-csv", default=None, help="Remplace `results_csv` (ex. results/tables/utility.csv)")
    args = parser.parse_args()
    cfg = config_from_args(args)
    cfg.update(cfg.pop("variants")[args.variant])
    cfg["variant"] = args.variant
    if args.results_csv:
        cfg["results_csv"] = args.results_csv
    if cfg.get("synthetic"):
        if args.generator is None:
            parser.error(f"--generator est obligatoire pour la variante {args.variant}")
        cfg["generator"] = args.generator
        cfg["experiment"] = f"{cfg['experiment']}_{args.generator}"
    return cfg


def add_synthetic(cfg: dict[str, Any], x_train: np.ndarray, y_train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Train de la phase 6 : ajoute (mode `add`) `multiplier` × l'effectif réel de chaque classe présente dans le
    fichier synthétique, ou remplace le train (mode `replace`, TSTR). Ne touche jamais la validation ni le test."""
    syn = cfg["synthetic"]
    with np.load(ROOT / cfg["synthetic_dir"] / cfg["generator"] / syn["file"]) as f:
        x_syn, y_syn = f["images"], f["labels"]
    if syn["mode"] == "replace":
        idx = subset_indices(len(y_syn), cfg.get("subset"), cfg["seed"])
        return x_syn[idx], y_syn[idx]
    real = np.bincount(y_train, minlength=y_syn.max() + 1)
    keep = np.concatenate([np.flatnonzero(y_syn == c)[: syn["multiplier"] * real[c]] for c in np.unique(y_syn)])
    if any((y_syn[keep] == c).sum() < syn["multiplier"] * real[c] for c in np.unique(y_syn)):
        raise ValueError("Pas assez d'images synthétiques : relancer src.generate avec un multiplicateur plus grand")
    return np.concatenate([x_train, x_syn[keep]]), np.concatenate([y_train, y_syn[keep]])


def make_run_dir(cfg: dict[str, Any]) -> Path:
    """Dossier du run ; en reprise, celui du checkpoint repris."""
    if cfg.get("resume"):
        return Path(cfg["resume"]).resolve().parent
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = ROOT / cfg["runs_dir"] / f"{stamp}_{cfg['experiment']}_s{cfg['seed']}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


@torch.no_grad()
def predict(model: nn.Module, x: torch.Tensor, batch_size: int, device: torch.device, dtype: torch.dtype) -> np.ndarray:
    """Probabilités softmax (N, C) sur un split entier."""
    model.eval()
    probs = []
    for i in range(0, len(x), batch_size):
        with autocast(device, dtype):
            logits = model(x[i:i + batch_size].to(device, non_blocking=True))
        probs.append(logits.float().softmax(dim=1).cpu())
    return torch.cat(probs).numpy()


def train_one_epoch(model, loader, optimizer, scaler, criterion, device, dtype, accum: int) -> float:
    """Une epoch d'entraînement (accumulation de gradients sur `accum` batchs) ; renvoie la perte moyenne."""
    model.train()
    total, n = 0.0, 0
    optimizer.zero_grad(set_to_none=True)
    for step, (x, y) in enumerate(loader, start=1):
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with autocast(device, dtype):
            loss = criterion(model(x), y)
        scaler.scale(loss / accum).backward()
        if step % accum == 0 or step == len(loader):
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
        total += loss.item() * len(y)
        n += len(y)
    return total / n


def prepare_data(cfg: dict[str, Any]) -> dict[str, Any]:
    """Splits officiels en RAM, sous-ensemble éventuel du train, classes rares, poids de sur-échantillonnage,
    taille d'une epoch."""
    data_cfg = load_yaml(ROOT / cfg["data_config"])
    counts = class_counts(data_cfg)
    rare = classes_in_group(counts, "rare")
    x_train, y_train = load_split(data_cfg, "train")
    idx = subset_indices(len(y_train), cfg.get("subset"), cfg["seed"])
    x_train, y_train = x_train[idx], y_train[idx]
    n_real = len(y_train)
    if cfg.get("synthetic"):
        x_train, y_train = add_synthetic(cfg, x_train, y_train)
    weights = None
    if cfg["oversample"]:
        group = classes_in_group(counts, cfg["oversample"]["target_group"])
        target = np.bincount(y_train, minlength=len(counts))[group].mean()
        if cfg["oversample"].get("anchor_real"):  # contrôle « additif » de la phase 6
            weights = anchored_oversampling_weights(y_train, n_real, rare, target, cfg["oversample"]["rare_factor"])
        else:
            weights = oversampling_weights(y_train, rare, target)
    splits = {s: load_split(data_cfg, s) for s in ("val", "test")}
    # epoch de taille fixe ; en debug (--subset), une epoch = la taille du sous-ensemble
    samples_per_epoch = len(y_train) if cfg.get("subset") is not None else cfg["samples_per_epoch"]
    n_synthetic = len(y_train) if cfg.get("synthetic", {}).get("mode") == "replace" else len(y_train) - n_real
    return {"rare": rare, "n_synthetic": n_synthetic, "n_real": n_real, "x_train": x_train, "y_train": y_train, "weights": weights, "samples_per_epoch": samples_per_epoch,
            "val": (to_eval_tensor(splits["val"][0], cfg["normalize"]), splits["val"][1]),
            "test": (to_eval_tensor(splits["test"][0], cfg["normalize"]), splits["test"][1])}


def update_results_csv(path: Path, row: dict[str, Any]) -> None:
    """Ajoute la ligne du run en remplaçant un éventuel résultat de la même (expérience, graine)."""
    df = pd.read_csv(path) if path.exists() else pd.DataFrame()
    if not df.empty:
        df = df[~((df["experiment"] == row["experiment"]) & (df["seed"] == row["seed"]))]
    df = pd.concat([df, pd.DataFrame([row])], ignore_index=True).sort_values(["experiment", "seed"])
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def fit(cfg: dict[str, Any], data: dict[str, Any], run_dir: Path) -> int:
    """Budget fixe de `epochs` epochs (pas d'arrêt anticipé) ; garde `last.pt` (final) et `best.pt`
    (meilleur macro-F1 de validation, information secondaire) ; renvoie l'epoch du meilleur checkpoint."""
    hw = cfg["hardware"]
    device = get_device(hw["device"])
    dtype = resolve_amp_dtype(hw["amp_dtype"], device)
    model = build_classifier(cfg["model"]).to(device).to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["optim"]["lr"], weight_decay=cfg["optim"]["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["epochs"])
    scaler = make_grad_scaler(device, dtype)
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg["optim"]["label_smoothing"])
    loader = make_train_loader(data["x_train"], data["y_train"], build_transform(cfg["augment"], cfg["normalize"]),
                               hw["batch_size"], hw["num_workers"], data["weights"], data["samples_per_epoch"])
    start, best, best_epoch, log = 1, -1.0, 0, []
    if cfg.get("resume"):
        state = load_checkpoint(cfg["resume"], model, optimizer, scaler, map_location=device)
        start, best, best_epoch, log = state["epoch"] + 1, state["extra"]["best"], state["extra"]["best_epoch"], state["extra"]["log"]
        scheduler.last_epoch = state["epoch"]
    x_val, y_val = data["val"]
    for epoch in range(start, cfg["epochs"] + 1):
        t0 = time.time()
        loss = train_one_epoch(model, loader, optimizer, scaler, criterion, device, dtype, hw["grad_accum_steps"])
        scheduler.step()
        val = classification_metrics(y_val, predict(model, x_val, cfg["eval"]["eval_batch_size"], device, dtype), data["rare"])
        score = val[cfg["selection_metric"]]
        log.append({"epoch": epoch, "lr": scheduler.get_last_lr()[0], "train_loss": loss, "val_macro_f1": val["macro_f1"],
                    "val_balanced_accuracy": val["balanced_accuracy"], "val_rare_recall": val["rare_recall"],
                    "seconds": time.time() - t0, "peak_vram_gb": peak_memory_gb()})
        print(" | ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in log[-1].items()), flush=True)
        if score > best:
            best, best_epoch = score, epoch
            save_checkpoint(run_dir / "best.pt", model, optimizer, epoch, scaler)
        save_checkpoint(run_dir / "last.pt", model, optimizer, epoch, scaler,
                        extra={"best": best, "best_epoch": best_epoch, "log": log})
        pd.DataFrame(log).to_csv(run_dir / "log.csv", index=False)
    return best_epoch


def evaluate_test(cfg: dict[str, Any], data: dict[str, Any], ckpt: Path, with_ci: bool) -> dict[str, Any]:
    """Évalue un checkpoint sur le test (avec IC par bootstrap si `with_ci`)."""
    device = get_device(cfg["hardware"]["device"])
    dtype = resolve_amp_dtype(cfg["hardware"]["amp_dtype"], device)
    model = build_classifier(cfg["model"]).to(device)
    load_checkpoint(ckpt, model, map_location=device)
    x_test, y_test = data["test"]
    probs = predict(model, x_test, cfg["eval"]["eval_batch_size"], device, dtype)
    metrics = classification_metrics(y_test, probs, data["rare"])
    if with_ci:
        np.savez_compressed(ckpt.parent / "test_predictions.npz", probs=probs, labels=y_test)
        metrics.update(bootstrap_ci(y_test, probs, data["rare"], CI_KEYS, cfg["eval"]["bootstrap_samples"],
                                    cfg["eval"]["ci_level"], cfg["seed"]))
    return metrics


def main() -> None:
    cfg = parse_config()
    set_seed(cfg["seed"])
    run_dir = make_run_dir(cfg)
    with open(run_dir / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)
    data = prepare_data(cfg)
    print(f"Run : {run_dir.name} | train {len(data['y_train'])} images (dont {data['n_synthetic']} synthétiques, "
          f"effectifs {np.bincount(data['y_train']).tolist()}) | {data['samples_per_epoch']} images / epoch | "
          f"classes rares {data['rare']}")
    best_epoch = fit(cfg, data, run_dir)
    metrics = evaluate_test(cfg, data, run_dir / "last.pt", with_ci=True)  # évaluation principale : checkpoint final
    secondary = evaluate_test(cfg, data, run_dir / "best.pt", with_ci=False)
    metrics.update({"best_epoch": best_epoch, **{f"best_ckpt_{k}": secondary[k] for k in SECONDARY_KEYS}})
    (run_dir / "test_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Test (final) : macro-F1 {metrics['macro_f1']:.4f} | balanced acc {metrics['balanced_accuracy']:.4f} | "
          f"rappel rares {metrics['rare_recall']:.4f} [{metrics['rare_recall_ci_low']:.3f}, {metrics['rare_recall_ci_high']:.3f}] | "
          f"meilleur checkpoint (epoch {best_epoch}) : macro-F1 {secondary['macro_f1']:.4f}")
    if cfg.get("subset") is not None:
        print("Sous-ensemble de debug : résultat non écrit dans", cfg["results_csv"])
        return
    row = {"experiment": cfg["experiment"], "seed": cfg["seed"], "epochs": cfg["epochs"],
           "samples_per_epoch": data["samples_per_epoch"], "checkpoint": "final", "hardware": hardware_name(),
           "generator": cfg.get("generator", "none"), "n_synthetic": data["n_synthetic"],
           "run": run_dir.name,
           **{k: v for k, v in metrics.items() if k != "confusion_matrix"}}
    update_results_csv(ROOT / cfg["results_csv"], row)


if __name__ == "__main__":
    main()
