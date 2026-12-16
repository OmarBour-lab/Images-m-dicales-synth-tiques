"""Fixation des graines aléatoires pour la reproductibilité."""
import os
import random

import numpy as np
import torch


def set_seed(seed: int, deterministic: bool = False) -> None:
    """Fixe les graines de Python, NumPy et PyTorch (CPU et CUDA).

    `deterministic=True` force les algorithmes cuDNN déterministes (plus lent).
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic
