"""Mention « SYNTHÉTIQUE » obligatoire sur toute image générée affichée (règle absolue n° 5)."""
from matplotlib.axes import Axes

SYNTHETIC_LABEL = "SYNTHÉTIQUE"


def mark_synthetic(ax: Axes) -> Axes:
    """Bandeau rouge « SYNTHÉTIQUE » en bas de la vignette (seulement sur les images générées)."""
    ax.text(0.5, 0.03, SYNTHETIC_LABEL, transform=ax.transAxes, ha="center", va="bottom", fontsize=5.5,
            color="white", fontweight="bold", bbox={"facecolor": "red", "alpha": 0.8, "pad": 1, "linewidth": 0})
    return ax
