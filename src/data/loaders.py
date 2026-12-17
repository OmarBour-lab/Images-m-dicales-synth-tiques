"""Datasets et DataLoaders du classifieur : transforms, sous-échantillonnage du train, sur-échantillonnage des classes rares.

Seul le train est augmenté ou sur-échantillonné ; la validation et le test restent tels quels.
"""
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, RandomSampler, WeightedRandomSampler
from torchvision.transforms import v2


def build_transform(augment: dict[str, Any] | None, normalize: dict[str, list[float]]) -> v2.Compose:
    """Image uint8 HWC -> tenseur float normalisé ; augmentation classique si `augment` est donné."""
    steps: list[Any] = [v2.ToImage()]
    if augment:
        steps += [
            v2.RandomHorizontalFlip(augment["hflip_p"]),
            v2.RandomVerticalFlip(augment["vflip_p"]),
            v2.RandomRotation(augment["rotation_deg"]),
            v2.ColorJitter(augment["brightness"], augment["contrast"], augment["saturation"], augment["hue"]),
        ]
    steps += [v2.ToDtype(torch.float32, scale=True), v2.Normalize(normalize["mean"], normalize["std"])]
    return v2.Compose(steps)


class ImageArrayDataset(Dataset):
    """Images uint8 (N, H, W, 3) gardées en RAM, transformées à la volée."""

    def __init__(self, images: np.ndarray, labels: np.ndarray, transform: v2.Compose) -> None:
        self.images, self.labels, self.transform = images, labels, transform

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        return self.transform(self.images[idx]), int(self.labels[idx])


def subset_indices(n: int, size: int | None, seed: int) -> np.ndarray:
    """Indices d'un sous-ensemble aléatoire du train (debug) ; tous les indices si `size` est None."""
    if size is None or size >= n:
        return np.arange(n)
    return np.sort(np.random.default_rng(seed).choice(n, size=size, replace=False))


def oversampling_weights(labels: np.ndarray, rare: list[int], target_count: float) -> np.ndarray:
    """Poids par image : les classes rares sont tirées en moyenne `target_count` fois par epoch
    (avant renormalisation), les autres classes gardent leur fréquence naturelle."""
    counts = np.bincount(labels, minlength=max(rare) + 1)
    class_w = np.ones(len(counts))
    for c in rare:
        if counts[c] > 0:
            class_w[c] = target_count / counts[c]
    return class_w[labels]


def anchored_oversampling_weights(labels: np.ndarray, n_real: int, rare: list[int], target_count: float,
                                  rare_factor: float) -> np.ndarray:
    """Probabilités de tirage ancrées sur (b) (contrôle de la phase 6).

    Les `n_real` premières images sont réelles, les suivantes synthétiques (classes rares seulement). Chaque image
    d'une classe rare, réelle ou synthétique, reçoit `rare_factor` × la probabilité qu'a une image réelle de cette
    classe dans (b) ; les autres classes se partagent le reste, dans les proportions de (b).
    - additif (`rare_factor` 1, synthétique présent) : chaque image rare réelle est tirée aussi souvent que dans (b) ;
    - (b) rares × 2 (`rare_factor` 2, sans synthétique) : chaque image rare réelle est tirée 2 fois plus souvent.
    """
    real = labels[:n_real]
    if not np.isin(labels[n_real:], rare).all():
        raise ValueError("Images synthétiques hors des classes rares : non prévu par ce mode")
    p_b = oversampling_weights(real, rare, target_count)
    p_b = p_b / p_b.sum()
    w = np.empty(len(labels))
    is_rare = np.isin(labels, rare)
    for c in rare:
        w[labels == c] = rare_factor * p_b[real == c][0]
    others = ~is_rare[:n_real]
    w[:n_real][others] = p_b[others] * (1 - w[is_rare].sum()) / p_b[others].sum()
    if w.min() <= 0:
        raise ValueError("Probabilités négatives : facteur trop grand")
    return w


def make_train_loader(
    images: np.ndarray,
    labels: np.ndarray,
    transform: v2.Compose,
    batch_size: int,
    num_workers: int,
    weights: np.ndarray | None = None,
    num_samples: int | None = None,
) -> DataLoader:
    """DataLoader du train ; une epoch = `num_samples` images tirées (par défaut, la taille du jeu).

    Sans `weights` : mélange sans remise (permutations successives si `num_samples` dépasse la taille du jeu).
    Avec `weights` : tirage pondéré avec remise.
    """
    dataset = ImageArrayDataset(images, labels, transform)
    n = num_samples or len(labels)
    if weights is not None:
        sampler = WeightedRandomSampler(torch.as_tensor(weights, dtype=torch.double), n, replacement=True)
    else:
        sampler = RandomSampler(dataset, replacement=False, num_samples=n)
    return DataLoader(
        dataset, batch_size=batch_size, sampler=sampler,
        num_workers=num_workers, persistent_workers=num_workers > 0, pin_memory=torch.cuda.is_available(),
        drop_last=n > batch_size,
    )


def to_eval_tensor(images: np.ndarray, normalize: dict[str, list[float]]) -> torch.Tensor:
    """Split entier (val ou test) en un tenseur normalisé (N, 3, H, W), sans augmentation."""
    x = torch.from_numpy(images).permute(0, 3, 1, 2).float().div_(255)
    mean = torch.tensor(normalize["mean"]).view(1, 3, 1, 1)
    std = torch.tensor(normalize["std"]).view(1, 3, 1, 1)
    return (x - mean) / std


def class_balancing_weights(labels: np.ndarray, power: float) -> np.ndarray:
    """Poids par image ∝ 1 / effectif(classe)^power (0 = distribution naturelle, 1 = classes équilibrées)."""
    counts = np.bincount(labels).astype(float)
    return counts[labels] ** -power
