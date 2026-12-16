"""Tests des données (phase 1) ; ignorés si DermaMNIST n'a pas été téléchargé."""
import pandas as pd
import pytest

from src.data.dermamnist import DEFAULT_CONFIG, ROOT, class_counts, classes_in_group, load_split, npz_path
from src.utils.config import load_yaml

CFG = load_yaml(DEFAULT_CONFIG)
OFFICIAL_SIZES = {"train": 7007, "val": 1003, "test": 2005}  # découpage officiel MedMNIST

pytestmark = pytest.mark.skipif(not npz_path(CFG).exists(), reason="lancer data/download.py")


@pytest.mark.parametrize("split", CFG["splits"])
def test_official_split_sizes_and_shapes(split):
    images, labels = load_split(CFG, split)
    size = CFG["size"]
    assert images.shape == (OFFICIAL_SIZES[split], size, size, 3)
    assert labels.shape == (OFFICIAL_SIZES[split],)
    assert labels.min() >= 0 and labels.max() <= 6


def test_class_counts_csv_matches_data():
    saved = pd.read_csv(ROOT / CFG["class_counts_csv"])
    pd.testing.assert_frame_equal(saved, class_counts(CFG), check_dtype=False)
    for split, n in OFFICIAL_SIZES.items():
        assert saved[split].sum() == n


def test_class_groups():
    counts = class_counts(CFG)
    # seuils validés : rares = dermatofibroma (3) et vascular lesions (6), contrôle = actinic keratoses (0)
    assert classes_in_group(counts, "rare") == [3, 6]
    assert classes_in_group(counts, "intermediate") == [0]
