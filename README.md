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

## Classifieur de référence (phase 2)

ResNet-18 adapté au 64 × 64 (premier conv 3 × 3 stride 1, sans maxpool, poids aléatoires), le même pour toutes les expériences. Deux variantes entraînées sur les images réelles uniquement :
- (a) sans augmentation ;
- (b) flips, rotations, jitter de couleur + sur-échantillonnage des classes rares (chaque classe rare tirée en moyenne autant que la classe intermédiaire).

Règle commune à toutes les expériences du classifieur (phase 6 comprise) : au plus 50 epochs, **arrêt anticipé** si le macro-F1 de validation ne s'améliore plus pendant 10 epochs, et meilleur checkpoint choisi sur ce même macro-F1 de validation. Le test n'est évalué qu'une fois, sur ce checkpoint, avec des IC 95 % par bootstrap.

```powershell
# essai rapide (non écrit dans baseline.csv)
.venv\Scripts\python -m src.train.train_classifier --config configs/classifier.yaml --variant b --subset 500 --epochs 1
# série complète : 2 variantes × 3 graines (≈ 7 à 13 min par run sur la RTX A500)
foreach ($v in "a", "b") { foreach ($s in 0, 1, 2) { .venv\Scripts\python -m src.train.train_classifier --config configs/classifier.yaml --variant $v --seed $s } }
.venv\Scripts\python -m src.eval.summarize results/tables/baseline.csv     # moyenne ± écart-type
.venv\Scripts\python -m jupyter nbconvert --to notebook --execute --inplace notebooks/02_baseline.ipynb
```

Chaque run écrit dans `runs/<date>_<expérience>_s<graine>/` (config, `log.csv`, `best.pt`, `last.pt`, `test_metrics.json`) ; reprise avec `--resume runs/<run>/last.pt`.

Résultats sur le test (moyenne ± écart-type, 3 graines ; détail dans `results/tables/baseline.csv` et `notebooks/02_baseline.ipynb`) :

| Variante | Macro-F1 | Balanced acc. | AUC macro | Rappel classes rares | Rappel dermatofibroma | Rappel vascular lesions | Meilleure epoch |
|---|---|---|---|---|---|---|---|
| (a) sans augmentation | 0,545 ± 0,010 | 0,549 ± 0,030 | 0,922 ± 0,014 | 0,514 ± 0,189 | 0,304 ± 0,226 | 0,724 ± 0,158 | 17-29 |
| (b) augmentation + sur-échantillonnage | 0,642 ± 0,027 | 0,636 ± 0,028 | 0,955 ± 0,002 | 0,715 ± 0,059 | 0,580 ± 0,109 | 0,851 ± 0,087 | 40-46 |

La variante (b) est la référence que les images synthétiques devront battre (phase 6).
