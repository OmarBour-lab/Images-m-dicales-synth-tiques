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

Résultats sur le test, protocole figé v4 (80 epochs de 7 007 images, checkpoint final ; moyenne ± écart-type, 3 graines ; détail dans `results/tables/baseline.csv` et `notebooks/02_baseline.ipynb`) :

| Variante | Macro-F1 | Balanced acc. | AUC macro | Rappel classes rares | Rappel dermatofibroma | Rappel vascular lesions | Meilleur ckpt de val. (epoch) |
|---|---|---|---|---|---|---|---|
| (a) sans augmentation | 0,556 ± 0,021 | 0,542 ± 0,011 | 0,918 ± 0,002 | 0,520 ± 0,021 | 0,246 ± 0,025 | 0,793 ± 0,034 | 33-63 |
| (b) augmentation + sur-échantillonnage | 0,692 ± 0,023 | 0,678 ± 0,027 | 0,960 ± 0,001 | 0,731 ± 0,085 | 0,623 ± 0,133 | 0,839 ± 0,040 | 68-77 |

La variante (b) est la référence que les images synthétiques devront battre (phase 6).

## CVAE conditionnel (phase 3)

CVAE 64 × 64 conditionné par la classe (one-hot), latent 128, perte = reconstruction (erreur quadratique sommée) + β·KL, β montant de 0 à 1 sur 20 epochs. μ, log σ² et le KL sont calculés en fp32 sous AMP ; log σ² est borné et le gradient écrêté (une divergence avait eu lieu sans ces garde-fous). Classes échantillonnées avec des poids ∝ 1/√(effectif), flips seulement. Meilleur checkpoint choisi sur la perte de validation ; une seule graine (limite).

```powershell
.venv\Scripts\python -m src.train.train_cvae --config configs/cvae.yaml --subset 500 --epochs 1   # essai rapide
.venv\Scripts\python -m src.train.train_cvae --config configs/cvae.yaml                           # ≈ 15 min sur la RTX A500
.venv\Scripts\python -m jupyter nbconvert --to notebook --execute --inplace notebooks/03_cvae.ipynb
```

Sorties : `results/samples/cvae/` (échantillons par classe, reconstructions, interpolation latente ; chaque image générée porte la mention **SYNTHÉTIQUE**) et `results/figures/cvae_losses.png`. Les images sont floues (typique d'un VAE) ; la classe est surtout portée par la couleur et la forme globale.
