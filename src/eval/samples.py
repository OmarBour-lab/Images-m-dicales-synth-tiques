"""Grilles d'images (une ligne par classe) et courbes de perte des modèles génératifs."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.utils.watermark import SYNTHETIC_LABEL, mark_synthetic


def save_image_grid(
    rows: list[np.ndarray],
    row_labels: list[str],
    path: str | Path,
    title: str,
    col_titles: list[str] | None = None,
    synthetic_cols: list[bool] | None = None,
    title_note: bool = True,
) -> None:
    """Enregistre une grille : `rows[i]` = images uint8 (n, H, W, 3) de la ligne i.

    Chaque vignette générée porte la mention « SYNTHÉTIQUE » ; `synthetic_cols[j]` dit si la colonne j
    est générée (None = toutes générées). Les images réelles ne sont pas marquées.
    """
    n_rows, n_cols = len(rows), max(len(r) for r in rows)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(1.3 * n_cols + 2.2, 1.3 * n_rows + 0.8), squeeze=False)
    for i, (imgs, label) in enumerate(zip(rows, row_labels)):
        for j in range(n_cols):
            ax = axes[i, j]
            ax.set_xticks([]), ax.set_yticks([])
            if j < len(imgs):
                ax.imshow(imgs[j])
                if synthetic_cols is None or synthetic_cols[j]:
                    mark_synthetic(ax)
            else:
                ax.axis("off")
            if i == 0 and col_titles:
                ax.set_title(col_titles[j], fontsize=8)
        axes[i, 0].set_ylabel(label, rotation=0, ha="right", va="center", fontsize=8)
    fig.suptitle(f"{title} — images {SYNTHETIC_LABEL}S marquées" if title_note else title)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def save_loss_curves(log: pd.DataFrame, columns: list[str], path: str | Path, title: str) -> None:
    """Courbes `columns` du log d'entraînement en fonction de l'epoch (un panneau par colonne)."""
    fig, axes = plt.subplots(1, len(columns), figsize=(4 * len(columns), 3.2), squeeze=False)
    for ax, col in zip(axes[0], columns):
        ax.plot(log["epoch"], log[col])
        ax.set(title=col, xlabel="epoch")
    fig.suptitle(title)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
