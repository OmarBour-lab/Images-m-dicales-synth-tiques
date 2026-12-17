"""Phase 6 : train augmenté (synthétique ajouté au train seulement) et absence du bandeau dans les données."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from src.data.dermamnist import ROOT
from src.train.train_classifier import add_synthetic
from src.utils.watermark import mark_synthetic

SYN_DIR = ROOT / "data" / "synthetic"
RAW = ROOT / "data" / "raw" / "dermamnist_64.npz"


def has_banner(images: np.ndarray, rows: int = 16, min_frac: float = 0.15) -> np.ndarray:
    """Détecte le bandeau rouge « SYNTHÉTIQUE » (rouge saturé à 80 % d'opacité) dans le bas de chaque image."""
    bottom = images[:, -rows:].astype(int)
    red = (bottom[..., 0] > 190) & (bottom[..., 1] < 60) & (bottom[..., 2] < 60)
    return red.mean(axis=(1, 2)) > min_frac


def render_with_banner(image: np.ndarray) -> np.ndarray:
    """Témoin positif : image 64 × 64 affichée avec le bandeau, puis relue en tableau 64 × 64."""
    fig = plt.figure(figsize=(1, 1), dpi=64)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(image)
    ax.axis("off")
    mark_synthetic(ax)
    fig.canvas.draw()
    out = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return out


def _write_fake(tmp: Path, name: str, labels: np.ndarray) -> None:
    (tmp / "cvae").mkdir(parents=True, exist_ok=True)
    np.savez(tmp / "cvae" / name, images=np.full((len(labels), 64, 64, 3), 7, np.uint8), labels=labels)


def test_add_synthetic_adds_multiplier_times_real_count(tmp_path):
    _write_fake(tmp_path, "rare.npz", np.repeat([3, 6], [20, 30]))
    y = np.repeat([0, 3, 5, 6], [5, 4, 10, 6])
    x = np.zeros((len(y), 64, 64, 3), np.uint8)
    cfg = {"synthetic_dir": tmp_path, "generator": "cvae", "seed": 0,
           "synthetic": {"file": "rare.npz", "mode": "add", "multiplier": 2}}
    x2, y2 = add_synthetic(cfg, x, y)
    assert np.bincount(y2, minlength=7).tolist() == [5, 0, 0, 4 + 8, 0, 10, 6 + 12]
    assert (x2[: len(y)] == x).all()  # le réel est conservé tel quel, en tête


def test_add_synthetic_replace_mode_is_tstr(tmp_path):
    _write_fake(tmp_path, "tstr.npz", np.repeat(np.arange(7), 3))
    cfg = {"synthetic_dir": tmp_path, "generator": "cvae", "seed": 0, "synthetic": {"file": "tstr.npz", "mode": "replace"}}
    x2, y2 = add_synthetic(cfg, np.zeros((5, 64, 64, 3), np.uint8), np.zeros(5, int))
    assert len(y2) == 21 and (x2 == 7).all()


def test_banner_detector_positive_control():
    rng = np.random.default_rng(0)
    img = rng.integers(100, 200, (64, 64, 3), dtype=np.uint8)
    assert not has_banner(img[None])[0]
    assert has_banner(render_with_banner(img)[None])[0]


@pytest.mark.skipif(not RAW.exists(), reason="données réelles absentes")
def test_real_train_has_no_banner():
    assert not has_banner(np.load(RAW)["train_images"]).any()


@pytest.mark.skipif(not SYN_DIR.exists(), reason="data/synthetic absent (lancer src.generate)")
def test_synthetic_training_images_have_no_banner():
    files = sorted(SYN_DIR.glob("*/*.npz"))
    assert files
    for f in files:
        with np.load(f) as d:
            assert d["images"].dtype == np.uint8 and d["images"].shape[1:] == (64, 64, 3)
            assert not has_banner(d["images"]).any(), f"bandeau détecté dans {f}"


def test_anchored_weights_keep_real_rare_probability_of_b():
    from src.data.loaders import anchored_oversampling_weights, oversampling_weights

    y_real = np.repeat([0, 3, 5, 6], [20, 4, 60, 5])
    p_b = oversampling_weights(y_real, [3, 6], 20)
    p_b = p_b / p_b.sum()
    y_add = np.concatenate([y_real, [3] * 4, [6] * 5])
    w_add = anchored_oversampling_weights(y_add, len(y_real), [3, 6], 20, 1)
    assert np.isclose(w_add.sum(), 1)
    rare = np.isin(y_real, [3, 6])
    assert np.allclose(w_add[: len(y_real)][rare], p_b[rare])          # réelles rares : comme (b)
    assert np.allclose(w_add[len(y_real):], np.r_[[p_b[y_real == 3][0]] * 4, [p_b[y_real == 6][0]] * 5])
    w_2x = anchored_oversampling_weights(y_real, len(y_real), [3, 6], 20, 2)
    assert np.allclose(w_2x[rare], 2 * p_b[rare])                     # (b) rares × 2
    assert np.isclose(w_2x[~rare].sum(), w_add[: len(y_real)][~rare].sum())  # mêmes tirages pour les autres classes
    assert np.allclose(anchored_oversampling_weights(y_real, len(y_real), [3, 6], 20, 1), p_b)  # facteur 1 = (b)
