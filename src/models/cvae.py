"""CVAE conditionné par la classe (one-hot) pour des images 64 × 64 en [0, 1]."""
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


class CVAE(nn.Module):
    """Encodeur : image + 7 canaux one-hot constants -> (μ, log σ²). Décodeur : [z, one-hot] -> image.

    μ, log σ², la reparamétrisation et le KL sont calculés en fp32, même sous autocast.
    """

    def __init__(self, num_classes: int, latent_dim: int, channels: list[int], logvar_clamp: tuple[float, float]) -> None:
        super().__init__()
        self.num_classes, self.latent_dim = num_classes, latent_dim
        self.logvar_clamp = logvar_clamp
        enc, c_in = [], 3 + num_classes
        for c_out in channels:
            enc += [nn.Conv2d(c_in, c_out, 4, 2, 1, bias=False), nn.BatchNorm2d(c_out), nn.LeakyReLU(0.2, inplace=True)]
            c_in = c_out
        self.encoder = nn.Sequential(*enc, nn.Flatten())
        self.feat_shape = (channels[-1], 4, 4)  # 64 / 2^4
        feat = channels[-1] * 16
        self.fc_mu, self.fc_logvar = nn.Linear(feat, latent_dim), nn.Linear(feat, latent_dim)
        self.fc_dec = nn.Linear(latent_dim + num_classes, feat)
        dec, rev = [], channels[::-1]
        for c_in, c_out in zip(rev[:-1], rev[1:]):
            dec += [nn.ConvTranspose2d(c_in, c_out, 4, 2, 1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True)]
        self.decoder = nn.Sequential(*dec, nn.ConvTranspose2d(rev[-1], 3, 4, 2, 1), nn.Sigmoid())

    def one_hot(self, y: torch.Tensor) -> torch.Tensor:
        return F.one_hot(y, self.num_classes).float()

    def encode(self, x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(μ, log σ²) en fp32 ; log σ² borné par `logvar_clamp` pour éviter un débordement de exp."""
        cond = self.one_hot(y)[:, :, None, None].expand(-1, -1, x.shape[2], x.shape[3])
        h = self.encoder(torch.cat([x, cond.to(x.dtype)], dim=1))
        with torch.autocast(device_type=x.device.type, enabled=False):
            h = h.float()
            return self.fc_mu(h), self.fc_logvar(h).clamp(*self.logvar_clamp)

    def decode(self, z: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        h = self.fc_dec(torch.cat([z, self.one_hot(y)], dim=1)).view(-1, *self.feat_shape)
        return self.decoder(h)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x, y)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        return self.decode(z, y), mu, logvar


def build_cvae(cfg: dict[str, Any]) -> CVAE:
    return CVAE(cfg["num_classes"], cfg["latent_dim"], cfg["channels"], tuple(cfg["logvar_clamp"]))


def kl_divergence(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """KL(q(z|x,y) || N(0, I)) sommé sur le latent, moyenné sur le batch, en fp32."""
    mu, logvar = mu.float(), logvar.float()
    return (-0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(dim=1)).mean()


def reconstruction_loss(x_hat: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Erreur quadratique sommée sur les pixels, moyennée sur le batch, en fp32."""
    return F.mse_loss(x_hat.float(), x.float(), reduction="sum") / x.shape[0]


def kl_weight(epoch: int, beta: float, warmup_epochs: int) -> float:
    """Annealing linéaire du KL : β·epoch/warmup pendant le warm-up (epochs comptées à partir de 1), puis β."""
    if warmup_epochs <= 0:
        return beta
    return beta * min(1.0, epoch / warmup_epochs)


def to_uint8(x: torch.Tensor) -> np.ndarray:
    """Tenseur (N, 3, H, W) en [0, 1] -> images uint8 (N, H, W, 3)."""
    return (x.float().clamp(0, 1) * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy()


@torch.no_grad()
def sample(model: CVAE, class_id: int, n: int, seed: int, device: torch.device | str = "cpu") -> np.ndarray:
    """Génère `n` images uint8 (n, 64, 64, 3) de la classe `class_id`, de façon reproductible via `seed`."""
    model.eval()
    gen = torch.Generator(device="cpu").manual_seed(seed)
    z = torch.randn(n, model.latent_dim, generator=gen).to(device)
    y = torch.full((n,), class_id, dtype=torch.long, device=device)
    return to_uint8(model.decode(z, y))
