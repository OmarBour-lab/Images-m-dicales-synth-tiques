"""Classifieur commun à toutes les expériences : ResNet-18 adapté aux images 64 × 64."""
from typing import Any

import torch
from torch import nn
from torchvision.models import resnet18


def build_classifier(cfg: dict[str, Any]) -> nn.Module:
    """ResNet-18 sans poids pré-entraînés, premier conv 3 × 3 stride 1 et sans maxpool.

    Sur du 64 × 64, le ResNet-18 ImageNet réduirait l'image à 2 × 2 dès la sortie ; ici la
    dernière carte de features fait 8 × 8.
    """
    if cfg["name"] != "resnet18_64":
        raise ValueError(f"Modèle inconnu : {cfg['name']!r}")
    model = resnet18(weights=None, num_classes=cfg["num_classes"])
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    return model


def count_parameters(model: nn.Module) -> int:
    """Nombre de paramètres entraînables."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    net = build_classifier({"name": "resnet18_64", "num_classes": 7})
    print(net(torch.zeros(2, 3, 64, 64)).shape, f"{count_parameters(net) / 1e6:.2f} M paramètres")
