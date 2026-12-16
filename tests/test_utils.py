"""Tests des utilitaires de la phase 0 ; passent avec ou sans GPU (calculs sur CPU)."""
import argparse

import pytest
import torch

from src.utils.checkpoint import load_checkpoint, save_checkpoint
from src.utils.config import add_common_args, config_from_args, load_config
from src.utils.env import get_device, make_grad_scaler, resolve_amp_dtype
from src.utils.seed import set_seed


def test_seed_is_reproducible():
    set_seed(123)
    a = torch.randn(5)
    set_seed(123)
    assert torch.equal(a, torch.randn(5))


def test_config_merges_hardware_and_overrides(tmp_path):
    path = tmp_path / "exp.yaml"
    path.write_text("epochs: 10\nlr: 0.001\n", encoding="utf-8")
    cfg = load_config(path, "local", {"epochs": 1, "seed": None})
    assert cfg["epochs"] == 1  # surchargé
    assert cfg["lr"] == 0.001
    assert "seed" not in cfg  # None ignoré
    assert cfg["hardware"]["amp_dtype"] in {"bf16", "fp16", "fp32"}


def test_cli_args_override_config(tmp_path):
    path = tmp_path / "exp.yaml"
    path.write_text("epochs: 10\n", encoding="utf-8")
    parser = add_common_args(argparse.ArgumentParser())
    args = parser.parse_args(["--config", str(path), "--subset", "500", "--epochs", "1"])
    cfg = config_from_args(args)
    assert cfg["subset"] == 500 and cfg["epochs"] == 1


def test_amp_dtype_on_cpu_is_fp32():
    cpu = torch.device("cpu")
    for name in ("bf16", "fp16", "fp32"):
        assert resolve_amp_dtype(name, cpu) == torch.float32
    assert not make_grad_scaler(cpu, torch.float32).is_enabled()


def test_amp_dtype_rejects_unknown():
    with pytest.raises(ValueError):
        resolve_amp_dtype("fp8", torch.device("cpu"))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="nécessite un GPU")
def test_amp_dtype_on_gpu():
    cuda = get_device("cuda")
    assert resolve_amp_dtype("fp16", cuda) == torch.float16
    assert make_grad_scaler(cuda, torch.float16).is_enabled()


def test_checkpoint_roundtrip(tmp_path):
    set_seed(0)
    model = torch.nn.Linear(4, 2)
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    model(torch.randn(3, 4)).sum().backward()
    opt.step()
    path = tmp_path / "ckpt" / "last.pt"
    save_checkpoint(path, model, opt, epoch=3, extra={"best_fid": 42.0})

    model2 = torch.nn.Linear(4, 2)
    opt2 = torch.optim.Adam(model2.parameters(), lr=0.01)
    info = load_checkpoint(path, model2, opt2)
    assert info == {"epoch": 3, "extra": {"best_fid": 42.0}}
    for p1, p2 in zip(model.parameters(), model2.parameters()):
        assert torch.equal(p1, p2)
    assert opt2.state_dict()["state"]  # état d'Adam restauré
    assert not path.with_suffix(".pt.tmp").exists()
