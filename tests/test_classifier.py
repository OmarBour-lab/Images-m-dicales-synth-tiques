"""Tests du classifieur de référence (phase 2) ; passent sans GPU et sans données."""
import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.metrics import balanced_accuracy_score, f1_score

from src.data.loaders import build_transform, make_train_loader, oversampling_weights, subset_indices, to_eval_tensor
from src.eval.metrics import _scores_from_confusion, bootstrap_ci, classification_metrics
from src.eval.summarize import summarize
from src.models.classifier import build_classifier

NORM = {"mean": [0.5] * 3, "std": [0.5] * 3}
AUG = {"hflip_p": 0.5, "vflip_p": 0.5, "rotation_deg": 20, "brightness": 0.2, "contrast": 0.2,
       "saturation": 0.2, "hue": 0.02}


def test_classifier_output_shape():
    model = build_classifier({"name": "resnet18_64", "num_classes": 7})
    assert model(torch.zeros(2, 3, 64, 64)).shape == (2, 7)


@pytest.mark.parametrize("augment", [None, AUG])
def test_transform_shape_and_range(augment):
    img = np.random.default_rng(0).integers(0, 256, (64, 64, 3), dtype=np.uint8)
    x = build_transform(augment, NORM)(img)
    assert x.shape == (3, 64, 64) and x.dtype == torch.float32
    assert x.min() >= -1 and x.max() <= 1


def test_eval_tensor_matches_transform_without_augmentation():
    imgs = np.random.default_rng(0).integers(0, 256, (3, 64, 64, 3), dtype=np.uint8)
    expected = torch.stack([build_transform(None, NORM)(im) for im in imgs])
    assert torch.allclose(to_eval_tensor(imgs, NORM), expected, atol=1e-6)


def test_oversampling_targets_rare_classes_only():
    labels = np.array([0] * 50 + [1] * 200 + [2] * 10)
    w = oversampling_weights(labels, rare=[2], target_count=50)
    per_class = np.array([w[labels == c].sum() for c in range(3)])
    assert np.allclose(per_class, [50, 200, 50])


def test_weighted_loader_draws_rare_class_more_often():
    rng = np.random.default_rng(0)
    labels = np.array([0] * 900 + [1] * 100)
    imgs = rng.integers(0, 256, (1000, 8, 8, 3), dtype=np.uint8)
    w = oversampling_weights(labels, rare=[1], target_count=900)
    torch.manual_seed(0)
    loader = make_train_loader(imgs, labels, build_transform(None, NORM), 100, 0, w)
    drawn = torch.cat([y for _, y in loader])
    assert 0.4 < drawn.float().mean() < 0.6  # ~50 % au lieu de 10 %


def test_subset_is_reproducible_and_full_when_none():
    assert np.array_equal(subset_indices(100, 10, 1), subset_indices(100, 10, 1))
    assert len(subset_indices(100, None, 1)) == 100


def test_metrics_perfect_and_rare_scores():
    y = np.array([0, 1, 2, 2, 1, 0])
    probs = np.eye(3)[y]
    m = classification_metrics(y, probs, rare=[2])
    assert m["accuracy"] == m["macro_f1"] == m["rare_recall"] == m["auc_macro"] == 1.0
    assert np.trace(np.array(m["confusion_matrix"])) == len(y)


def test_scores_from_confusion_match_sklearn():
    rng = np.random.default_rng(0)
    yt, yp = rng.integers(0, 4, 300), rng.integers(0, 4, 300)
    cm = np.bincount(yt * 4 + yp, minlength=16).reshape(4, 4)
    s = _scores_from_confusion(cm, rare=[3])
    assert np.isclose(s["macro_f1"], f1_score(yt, yp, average="macro"))
    assert np.isclose(s["balanced_accuracy"], balanced_accuracy_score(yt, yp))


def test_bootstrap_ci_contains_point_estimate():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 500)
    probs = np.where(rng.random(500)[:, None] < 0.7, np.eye(3)[y], rng.dirichlet(np.ones(3), 500))
    point = classification_metrics(y, probs, rare=[2])
    ci = bootstrap_ci(y, probs, [2], ["macro_f1", "rare_recall"], 200, 0.95, seed=0)
    for k in ("macro_f1", "rare_recall"):
        assert ci[f"{k}_ci_low"] <= point[k] <= ci[f"{k}_ci_high"]


def test_summarize_mean_std_per_experiment():
    df = pd.DataFrame({"experiment": ["a", "a", "a", "b"], "seed": [0, 1, 2, 0], "macro_f1": [0.1, 0.2, 0.3, 0.5]})
    s = summarize(df, ["macro_f1"]).set_index("experiment")
    assert s.loc["a", "n_seeds"] == 3
    assert np.isclose(s.loc["a", "macro_f1_mean"], 0.2) and np.isclose(s.loc["a", "macro_f1_std"], 0.1)


@pytest.mark.parametrize("use_weights", [False, True])
def test_epoch_has_fixed_number_of_samples(use_weights):
    labels = np.array([0] * 80 + [1] * 20)
    imgs = np.zeros((100, 8, 8, 3), dtype=np.uint8)
    w = oversampling_weights(labels, rare=[1], target_count=80) if use_weights else None
    loader = make_train_loader(imgs, labels, build_transform(None, NORM), 50, 0, w, num_samples=250)
    sizes = [len(y) for _, y in loader]
    assert sum(sizes) == 250 and len(sizes) == 5  # même nombre de mises à jour quel que soit le jeu
