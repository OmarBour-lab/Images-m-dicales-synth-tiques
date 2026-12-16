# Projet 2 — Images médicales synthétiques contrôlées

Génération d'images de dermoscopie (DermaMNIST, 64 × 64) conditionnées par la classe, avec un CVAE et un GAN conditionnel. On évalue ensuite leur utilité pour détecter les classes rares et on vérifie que les modèles ne recopient pas les images d'entraînement.

> Toute image générée est **SYNTHÉTIQUE**. Usage pédagogique uniquement, pas d'usage clinique.

## Installation (Windows, en local)

Prérequis : [uv](https://docs.astral.sh/uv/) et un pilote NVIDIA récent.

```powershell
uv venv --python 3.11.18 .venv
uv pip install --python .venv torch torchvision --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv -r requirements.txt
```

Pour retrouver exactement les versions testées : `requirements-lock.txt` (généré par `uv pip freeze`). Il contient `torch==...+cu128`, donc l'installer avec `--extra-index-url https://download.pytorch.org/whl/cu128`.

Sur Colab/Kaggle, PyTorch est déjà fourni : `pip install -r requirements.txt` suffit, et les scripts prennent `--hardware colab`.

## Vérifications

```powershell
.venv\Scripts\python -m src.utils.check_env      # versions, GPU, VRAM, test CUDA
.venv\Scripts\python -m pytest -q                # tests rapides (passent aussi sans GPU)
```

## Configuration matérielle

Seul le fichier `configs/hardware/<local|colab>.yaml` change d'une machine à l'autre : device, précision AMP (`bf16` / `fp16` / `fp32`), batch size, accumulation de gradients, workers.

## Données (phase 1)

```powershell
.venv\Scripts\python data/download.py                  # DermaMNIST 64 × 64 -> data/raw/
.venv\Scripts\python -m src.data.dermamnist            # effectifs -> results/tables/class_counts.csv
.venv\Scripts\python -m jupyter nbconvert --to notebook --execute --inplace notebooks/01_donnees.ipynb
```

Détails (source, licence, effectifs, classes rares) : `data/DATASHEET.md`.
