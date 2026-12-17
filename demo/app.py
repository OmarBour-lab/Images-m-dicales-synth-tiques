"""Démo Gradio (phase 8) : génère des images de dermoscopie SYNTHÉTIQUES avec le CVAE ou le cGAN.

Usage : .venv\\Scripts\\python demo/app.py [--share] [--device cpu]
Checkpoints lus dans configs/generate.yaml (runs/…/best.pt, hors Git). Usage pédagogique uniquement.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gradio as gr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.data.dermamnist import ROOT, class_names
from src.generate import load_generator
from src.utils.config import load_yaml
from src.utils.env import get_device
from src.utils.watermark import SYNTHETIC_LABEL, mark_synthetic

WARNING = ("⚠️ **Images SYNTHÉTIQUES, usage pédagogique uniquement — aucun usage clinique.** "
           "Générées par des modèles entraînés sur DermaMNIST (64 × 64, licence CC BY-NC 4.0) ; "
           "elles ne représentent aucun patient réel et ne doivent pas servir au diagnostic.")


def render(images: np.ndarray, title: str) -> np.ndarray:
    """Planche d'images, chacune avec le bandeau « SYNTHÉTIQUE », renvoyée en tableau RGB."""
    n = len(images)
    cols = min(n, 4)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(2.2 * cols, 2.2 * rows + 0.4), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, im in zip(axes.flat, images):
        ax.imshow(im, interpolation="nearest")
        mark_synthetic(ax)
    fig.suptitle(f"{title} — {SYNTHETIC_LABEL}", fontsize=10)
    fig.tight_layout()
    fig.canvas.draw()
    out = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return out


def build_app(device_name: str) -> gr.Blocks:
    gen_cfg = load_yaml(ROOT / "configs" / "generate.yaml")
    names = class_names(load_yaml(ROOT / gen_cfg["data_config"]))
    device = get_device(device_name)
    samplers = {"CVAE": load_generator("cvae", gen_cfg, device), "cGAN": load_generator("cgan", gen_cfg, device)}

    def generate(model: str, class_name: str, n: int, seed: float) -> np.ndarray:
        c = names.index(class_name)
        images = samplers[model](c, int(n), int(seed))
        return render(images, f"{model} · {class_name} · graine {int(seed)}")

    with gr.Blocks(title="Images de dermoscopie synthétiques") as app:
        gr.Markdown("# Images de dermoscopie synthétiques (CVAE / cGAN)\n" + WARNING)
        with gr.Row():
            model = gr.Radio(list(samplers), value="cGAN", label="Modèle")
            cls = gr.Dropdown(names, value=names[3], label="Classe")
        with gr.Row():
            n = gr.Slider(1, 16, value=8, step=1, label="Nombre d'images")
            seed = gr.Number(value=0, precision=0, label="Graine")
        btn = gr.Button("Générer")
        out = gr.Image(label="Images générées (SYNTHÉTIQUES)", type="numpy")
        btn.click(generate, [model, cls, n, seed], out)
    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--share", action="store_true", help="Lien public temporaire (Colab)")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    build_app(args.device).launch(share=args.share, server_port=args.port)
