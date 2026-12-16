"""Tests du cGAN (phase 4) et de la FID ; passent sans GPU, sans données et sans poids Inception."""
import numpy as np
import torch

from src.eval.fid import fid_from_features
from src.models.cgan import build_cgan, d_hinge_loss, g_hinge_loss, make_ema, sample, update_ema

CFG = {"num_classes": 7, "z_dim": 16, "embed_dim": 8, "g_channels": [32, 16, 16, 8, 8], "d_channels": [8, 16, 16, 32]}


def test_shapes_and_range():
    g, d = build_cgan(CFG)
    y = torch.tensor([0, 3, 6])
    x = g(torch.randn(3, 16), y)
    assert x.shape == (3, 3, 64, 64) and x.min() >= -1 and x.max() <= 1
    assert d(x, y).shape == (3,)


def test_projection_depends_on_class():
    _, d = build_cgan(CFG)
    x = torch.randn(2, 3, 64, 64)
    assert not torch.allclose(d(x, torch.tensor([0, 0])), d(x, torch.tensor([3, 3])))


def test_hinge_losses():
    assert d_hinge_loss(torch.tensor([2.0]), torch.tensor([-2.0])).item() == 0.0
    assert d_hinge_loss(torch.tensor([0.0]), torch.tensor([0.0])).item() == 2.0
    assert g_hinge_loss(torch.tensor([1.5, 0.5])).item() == -1.0


def test_ema_update():
    g, _ = build_cgan(CFG)
    ema = make_ema(g)
    with torch.no_grad():
        for p in g.parameters():
            p.add_(1.0)
    before = next(ema.parameters()).clone()
    update_ema(ema, g, decay=0.9)
    after, target = next(ema.parameters()), next(g.parameters())
    assert torch.allclose(after, 0.9 * before + 0.1 * target, atol=1e-6)


def test_sample_reproducible():
    g, _ = build_cgan(CFG)
    a, b = sample(g, 6, 5, seed=3), sample(g, 6, 5, seed=3)
    assert a.shape == (5, 64, 64, 3) and a.dtype == np.uint8 and np.array_equal(a, b)


def test_fid_from_features():
    rng = np.random.default_rng(0)
    f = rng.normal(size=(500, 8))
    assert abs(fid_from_features(f, f)) < 1e-6
    assert fid_from_features(f, f + 3.0) > 50  # décalage de moyenne de 3 sur 8 dimensions ≈ 72


def test_fid_matches_scipy_sqrtm():
    from scipy import linalg

    rng = np.random.default_rng(1)
    a, b = rng.normal(size=(300, 20)), rng.normal(size=(200, 20)) * 1.5 + 0.3
    s1, s2 = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    ref = ((a.mean(0) - b.mean(0)) ** 2).sum() + np.trace(s1 + s2) - 2 * np.trace(linalg.sqrtm(s1 @ s2).real)
    assert np.isclose(fid_from_features(a, b), ref, rtol=1e-6)
