"""cDCGAN 64 × 64 : générateur conditionné par embedding, discriminateur à projection avec spectral norm."""
import copy
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils import spectral_norm


class Generator(nn.Module):
    """[z, embedding(y)] -> 4 × 4 -> blocs (upsample nearest + conv 3 × 3 + BN + ReLU) -> 64 × 64, tanh."""

    def __init__(self, num_classes: int, z_dim: int, embed_dim: int, channels: list[int]) -> None:
        super().__init__()
        self.num_classes, self.z_dim = num_classes, z_dim
        self.embed = nn.Embedding(num_classes, embed_dim)
        self.fc = nn.Linear(z_dim + embed_dim, channels[0] * 16)
        self.c0 = channels[0]
        blocks = [nn.BatchNorm2d(channels[0]), nn.ReLU(inplace=True)]
        for c_in, c_out in zip(channels[:-1], channels[1:]):
            blocks += [nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(c_in, c_out, 3, 1, 1, bias=False),
                       nn.BatchNorm2d(c_out), nn.ReLU(inplace=True)]
        self.blocks = nn.Sequential(*blocks, nn.Conv2d(channels[-1], 3, 3, 1, 1), nn.Tanh())

    def forward(self, z: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        h = self.fc(torch.cat([z, self.embed(y)], dim=1)).view(-1, self.c0, 4, 4)
        return self.blocks(h)


class Discriminator(nn.Module):
    """Convolutions stride 2 avec spectral norm, somme spatiale, puis sortie linéaire + projection ⟨embed(y), h⟩."""

    def __init__(self, num_classes: int, channels: list[int]) -> None:
        super().__init__()
        layers, c_in = [], 3
        for c_out in channels:
            layers += [spectral_norm(nn.Conv2d(c_in, c_out, 4, 2, 1)), nn.LeakyReLU(0.1, inplace=True)]
            c_in = c_out
        self.features = nn.Sequential(*layers)
        self.linear = spectral_norm(nn.Linear(c_in, 1))
        self.embed = spectral_norm(nn.Embedding(num_classes, c_in))

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        h = self.features(x).sum(dim=(2, 3))
        return self.linear(h).squeeze(1) + (self.embed(y) * h).sum(dim=1)


def build_cgan(cfg: dict[str, Any]) -> tuple[Generator, Discriminator]:
    g = Generator(cfg["num_classes"], cfg["z_dim"], cfg["embed_dim"], cfg["g_channels"])
    return g, Discriminator(cfg["num_classes"], cfg["d_channels"])


def d_hinge_loss(real_logits: torch.Tensor, fake_logits: torch.Tensor) -> torch.Tensor:
    """Perte hinge du discriminateur, en fp32."""
    return F.relu(1 - real_logits.float()).mean() + F.relu(1 + fake_logits.float()).mean()


def g_hinge_loss(fake_logits: torch.Tensor) -> torch.Tensor:
    """Perte hinge du générateur, en fp32."""
    return -fake_logits.float().mean()


def make_ema(g: Generator) -> Generator:
    ema = copy.deepcopy(g).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    return ema


@torch.no_grad()
def update_ema(ema: Generator, g: Generator, decay: float) -> None:
    """Moyenne mobile exponentielle des poids ; les buffers (statistiques BN) sont recopiés."""
    for pe, p in zip(ema.parameters(), g.parameters()):
        pe.lerp_(p, 1 - decay)
    for be, b in zip(ema.buffers(), g.buffers()):
        be.copy_(b)


def to_uint8(x: torch.Tensor) -> np.ndarray:
    """Tenseur (N, 3, H, W) en [-1, 1] -> images uint8 (N, H, W, 3)."""
    return ((x.float().clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()


@torch.no_grad()
def sample(g: Generator, class_id: int, n: int, seed: int, device: torch.device | str = "cpu",
           batch_size: int = 256) -> np.ndarray:
    """Génère `n` images uint8 (n, 64, 64, 3) de la classe `class_id`, de façon reproductible via `seed`."""
    g.eval()
    gen = torch.Generator(device="cpu").manual_seed(seed)
    z = torch.randn(n, g.z_dim, generator=gen)
    out = []
    for i in range(0, n, batch_size):
        zb = z[i:i + batch_size].to(device)
        out.append(to_uint8(g(zb, torch.full((len(zb),), class_id, dtype=torch.long, device=device))))
    return np.concatenate(out)


def intra_class_diversity(images_per_class: list[np.ndarray]) -> np.ndarray:
    """Diversité par classe : écart-type des pixels (0-255) entre les images d'une classe, moyenné sur les pixels.

    ≈ 0 si toutes les images d'une classe sont identiques (effondrement de mode).
    """
    return np.array([imgs.astype(np.float32).std(axis=0).mean() for imgs in images_per_class])
