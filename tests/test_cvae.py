"""Tests du CVAE (phase 3) ; passent sans GPU et sans données."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.data.loaders import class_balancing_weights
from src.eval.samples import save_image_grid
from src.models.cvae import build_cvae, kl_divergence, kl_weight, reconstruction_loss, sample
from src.utils.watermark import SYNTHETIC_LABEL, mark_synthetic

CFG = {"num_classes": 7, "latent_dim": 16, "channels": [8, 16, 32, 64], "logvar_clamp": [-20.0, 5.0]}


def test_cvae_shapes_and_range():
    model = build_cvae(CFG)
    x, y = torch.rand(4, 3, 64, 64), torch.tensor([0, 3, 6, 5])
    x_hat, mu, logvar = model(x, y)
    assert x_hat.shape == x.shape and mu.shape == logvar.shape == (4, 16)
    assert 0 <= x_hat.min() and x_hat.max() <= 1


def test_mu_logvar_and_kl_are_fp32_under_autocast():
    model = build_cvae(CFG)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        x_hat, mu, logvar = model(torch.rand(2, 3, 64, 64), torch.tensor([1, 2]))
        kl = kl_divergence(mu, logvar)
    assert mu.dtype == logvar.dtype == kl.dtype == torch.float32
    assert torch.isfinite(kl) and torch.isfinite(reconstruction_loss(x_hat, torch.rand(2, 3, 64, 64)))


def test_kl_is_zero_for_standard_normal_posterior():
    assert kl_divergence(torch.zeros(3, 5), torch.zeros(3, 5)).item() == 0.0


def test_kl_annealing_schedule():
    assert [kl_weight(e, 1.0, 4) for e in (1, 2, 4, 10)] == [0.25, 0.5, 1.0, 1.0]
    assert kl_weight(1, 0.5, 0) == 0.5


def test_sample_is_reproducible_and_conditioned():
    model = build_cvae(CFG)
    a, b = sample(model, 3, 5, seed=7), sample(model, 3, 5, seed=7)
    assert a.shape == (5, 64, 64, 3) and a.dtype == np.uint8
    assert np.array_equal(a, b)
    assert not np.array_equal(a, sample(model, 4, 5, seed=7))  # autre classe, même bruit


def test_class_balancing_weights_inverse_sqrt():
    labels = np.array([0] * 100 + [1] * 25)
    w = class_balancing_weights(labels, 0.5)
    assert np.isclose(w[0], 1 / 10) and np.isclose(w[-1], 1 / 5)
    totals = [w[labels == c].sum() for c in (0, 1)]
    assert np.isclose(totals[0] / totals[1], 2.0)  # 100/25 = 4 devient 2 = sqrt(4)


def test_watermark_on_axes_and_grid(tmp_path):
    fig, ax = plt.subplots()
    mark_synthetic(ax)
    assert any(t.get_text() == SYNTHETIC_LABEL for t in ax.texts)
    plt.close(fig)
    rows = [np.zeros((2, 64, 64, 3), np.uint8)] * 3
    save_image_grid(rows, ["a", "b", "c"], tmp_path / "g.png", "test")
    assert (tmp_path / "g.png").stat().st_size > 0


def test_logvar_is_clamped():
    model = build_cvae(CFG)
    torch.nn.init.constant_(model.fc_logvar.bias, 100.0)
    _, logvar = model.encode(torch.rand(2, 3, 64, 64), torch.tensor([0, 1]))
    assert logvar.max().item() == 5.0
