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

## Tout relancer (ordre)

1. Installation et vérifications (ci-dessus).
2. Données : `data/download.py`, puis `src.data.dermamnist` (phase 1).
3. Références (a) et (b) en local : `src.train.train_classifier --variant a|b`, puis `src.eval.summarize` (phase 2).
4. Générateurs : `src.train.train_cvae`, `src.train.train_cgan` (phases 3 et 4). **Reporter les dossiers `runs/<date>_cvae_s0` et `runs/<date>_cgan_s0` obtenus dans `configs/generate.yaml`**, ainsi que le checkpoint du classifieur (b) graine 0 dans `configs/eval.yaml`.
5. Images synthétiques : `src.generate` ; qualité : `src.eval.gen_quality` (phase 5).
6. Utilité sur Kaggle : `scripts/kaggle_run.py <bloc>` puis `scripts/kaggle_fetch.py <bloc>` pour `phase6_core`, `phase6_extra`, `aug200` et `control_additive`, puis `src.eval.utility` (phase 6).
7. Mémorisation : `src.eval.memorization`, puis `src.eval.near_duplicates` (phase 7).
8. Démo : `demo/app.py` (phase 8). Notebooks : `jupyter nbconvert --execute` sur `notebooks/0*.ipynb`.

Les commandes exactes sont données dans chaque section ci-dessous. Les données (`data/raw/`, `data/synthetic/`), les runs et les checkpoints ne sont pas dans Git : ils sont recréés par ces étapes.

## Configuration matérielle

Seul le fichier `configs/hardware/<local|colab|kaggle>.yaml` change d'une machine à l'autre : device, précision AMP (`bf16` / `fp16` / `fp32`), batch size, accumulation de gradients, workers.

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

**Protocole figé**, commun à toutes les expériences du classifieur (phase 6 comprise) : budget fixe de 80 epochs de 7 007 images tirées par le sampler, cosinus sur 80 epochs, pas d'arrêt anticipé, évaluation principale sur le **checkpoint final** (le meilleur checkpoint de validation est gardé comme information secondaire). Test avec IC 95 % par bootstrap. Historique des versions v1 à v3 : `docs/JOURNAL_EXPERIENCES.md`.

```powershell
# essai rapide (non écrit dans baseline.csv)
.venv\Scripts\python -m src.train.train_classifier --config configs/classifier.yaml --variant b --subset 500 --epochs 1
# série complète : 2 variantes × 3 graines (≈ 20 min par run sur la RTX A500)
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

La variante (b) est la référence que les images synthétiques devront battre. En phase 6, elle est relancée sur T4 (5 graines) et c'est cette version qui sert de référence ; les chiffres locaux ci-dessus ne servent qu'à vérifier la reproductibilité entre GPU.

## CVAE conditionnel (phase 3)

CVAE 64 × 64 conditionné par la classe (one-hot), latent 128, perte = reconstruction (erreur quadratique sommée) + β·KL, β montant de 0 à 1 sur 20 epochs. μ, log σ² et le KL sont calculés en fp32 sous AMP ; log σ² est borné et le gradient écrêté (une divergence avait eu lieu sans ces garde-fous). Classes échantillonnées avec des poids ∝ 1/√(effectif), flips seulement. Meilleur checkpoint choisi sur la perte de validation ; une seule graine (limite).

```powershell
.venv\Scripts\python -m src.train.train_cvae --config configs/cvae.yaml --subset 500 --epochs 1   # essai rapide
.venv\Scripts\python -m src.train.train_cvae --config configs/cvae.yaml                           # ≈ 15 min sur la RTX A500
.venv\Scripts\python -m jupyter nbconvert --to notebook --execute --inplace notebooks/03_cvae.ipynb
```

Sorties : `results/samples/cvae/` (échantillons par classe, reconstructions, interpolation latente ; chaque image générée porte la mention **SYNTHÉTIQUE**) et `results/figures/cvae_losses.png`. Les images sont floues (typique d'un VAE) ; la classe est surtout portée par la couleur et la forme globale.

## GAN conditionnel (phase 4)

cDCGAN : générateur à upsampling + convolution 3 × 3 et embedding de classe, discriminateur à spectral norm et projection, perte hinge, EMA du générateur, 2 pas de D par pas de G, TTUR (lr 1e-4 / 4e-4). FID toutes les 10 epochs sur la validation, meilleur checkpoint sur la FID. Un premier run s'est effondré (une image par classe, FID 251, archivé dans `runs/old_cgan_collapse/`). Le second atteint une FID de **90,8** (epoch 130).

```powershell
.venv\Scripts\python -m src.train.train_cgan --config configs/cgan.yaml          # ≈ 45 min sur la RTX A500
```

Sorties : `results/samples/cgan/`, `results/tables/cgan_fid_curve.csv`, `results/figures/cgan_*.png`.

## Images synthétiques

```powershell
.venv\Scripts\python -m src.generate --config configs/generate.yaml   # data/synthetic/<cvae|cgan>/{rare,tstr}.npz
```

Générées une seule fois, à graine fixe, **sans bandeau** (ce sont des données d'entraînement, vérifiées par `tests/test_phase6.py`). `rare.npz` contient 2 × l'effectif réel de chaque classe rare, `tstr.npz` les effectifs du train réel pour toutes les classes.

## Qualité des images générées (phase 5)

```powershell
.venv\Scripts\python -m src.eval.gen_quality --config configs/eval.yaml     # ≈ 6 min
```

Référence : test réel. Détails : `notebooks/04_generation.ipynb`, `results/tables/generation_quality.csv`.

| | FID | KID | Précision | Rappel |
|---|---|---|---|---|
| Réel (train, témoin) | 13,2 | 0,000 | 0,78 | 0,78 |
| cGAN | 89,4 | 0,036 | 0,81 | 0,02 |
| CVAE | 235,5 | 0,247 | 0,08 | 0,00 |

Le cGAN est fidèle mais peu divers ; le CVAE est flou, et ses images sont presque toutes classées en nævus par le classifieur (b).

![Réel / CVAE / cGAN](results/samples/real_cvae_cgan.png)

## Utilité pour le classifieur (phase 6, Kaggle T4)

Toutes les expériences de la phase 6 tournent sur Kaggle (2 × Tesla T4, `configs/hardware/kaggle.yaml`), (b) compris, pour comparer sur le même matériel. Les blocs sont définis dans `configs/kaggle.yaml`.

```powershell
.venv\Scripts\python scripts/kaggle_run.py phase6_core          # publie le code + images synthétiques, lance le notebook
.venv\Scripts\python scripts/kaggle_fetch.py phase6_core        # récupère et importe les résultats (utility.csv, runs/)
.venv\Scripts\python -m src.eval.utility                        # résumés, bootstrap apparié, figure principale
.venv\Scripts\python -m src.eval.sampling_check                 # vérifie les tirages par epoch (dilution, additif)
# en local, une variante : --variant aug100|aug200|aug100add|b_rare2x|tstr --generator cvae|cgan
.venv\Scripts\python -m src.train.train_classifier --config configs/classifier.yaml --variant aug100 --generator cgan --seed 0 --results-csv results/tables/utility.csv
```

Résultats (rappel moyen des deux classes rares sur le test ; écart et IC 95 % par bootstrap apparié ; `results/tables/utility_summary.csv`, `utility_vs_b.csv`, `notebooks/05_utilite.ipynb`) :

| Expérience | Graines | Rappel rares | Écart (IC 95 %) |
|---|---|---|---|
| **(b) T4** réel + augmentation classique | 5 | 0,749 ± 0,053 | **référence de la phase 6** |
| AUG-100 CVAE / cGAN (avec dilution du réel) | 5 | 0,638 / 0,643 | −0,111 / −0,106 (IC excluant 0) |
| AUG-200 CVAE / cGAN (avec dilution) | 3 | 0,672 / 0,654 | −0,078 / −0,095 |
| (b) rares × 2 | 3 | 0,727 ± 0,015 | −0,023 [−0,084 ; +0,039] vs (b) ; graines communes 0-2 : −0,045 [−0,115 ; +0,028] |
| AUG-100 additif CVAE / cGAN | 3 | 0,678 / 0,696 | −0,049 / −0,030 vs (b) rares × 2 (non significatif) |
| TSTR CVAE / cGAN (synthétique seul) | 1 | 0,367 / 0,544 | macro-F1 0,157 / 0,263 (contre 0,693) |

**Conclusion** : les images synthétiques n'apportent aucun gain sur les classes rares. Quand elles remplacent une partie des tirages réels, elles font baisser le rappel ; ajoutées sans réduire l'exposition au réel, elles sont neutres ou légèrement négatives. Doubler le sur-échantillonnage du réel n'apporte pas de gain mesurable non plus.

**Référence** : toutes les comparaisons se font contre (b) T4 (5 graines, 0,749 ± 0,053). (b) local de la phase 2 (RTX A500, 3 graines, 0,731 ± 0,085) sert uniquement à vérifier la reproductibilité entre GPU : +0,040 [−0,021 ; +0,107].

![Rappel des classes rares](results/figures/utility_rare_recall.png)

## Mémorisation (phase 7)

```powershell
.venv\Scripts\python -m src.eval.memorization --config configs/memorization.yaml
.venv\Scripts\python -m src.eval.near_duplicates --config configs/memorization.yaml   # quasi-doublons test → train
```

Plus proche voisin dans le train en pixels puis en LPIPS, comparé aux distances test réel → train. **Pas de copie quasi exacte**, mais le cGAN concentre ses images des classes rares autour de quelques voisins du train, et environ un quart de ses images sont aussi proches du train que deux photos d'une même lésion. Conclusion : `results/figures/memorization/CONCLUSION.md`.

**Limite importante — quasi-doublons test → train.** HAM10000 contient plusieurs photos d'une même lésion, et MedMNIST découpe au niveau de l'image : 1,4 % du test est presque la même photo qu'une image du train, et 11 à 46 % du test a sa lésion dans le train (annotation visuelle). Les scores absolus sont donc optimistes ((b) : rappel des rares 0,749 → 0,695 sans ces images), mais les comparaisons restent valables (même découpage pour toutes les conditions). Détails : `data/DATASHEET.md`, `results/figures/memorization/near_duplicates_examples.png`.

## Démo (phase 8)

```powershell
.venv\Scripts\python demo/app.py                 # http://127.0.0.1:7860 ; --share sur Colab ; --device cpu
```

Choix du modèle, de la classe, du nombre d'images et de la graine. Chaque image générée porte le bandeau « SYNTHÉTIQUE », avec un avertissement non clinique. À côté, autant de vraies images du test de la même classe (titrées « RÉEL », sans bandeau) servent de comparaison. Les checkpoints (`runs/…/best.pt`, voir `configs/generate.yaml`) ne sont pas dans Git.

![Démo](demo/screenshot_cgan.jpg)

## Documentation

- Rapport : `report/rapport.md`
- Fiche des modèles : `docs/MODEL_CARD.md` ; éthique : `docs/ETHIQUE.md` ; données : `data/DATASHEET.md`
- Journal des expériences (séries abandonnées comprises) : `docs/JOURNAL_EXPERIENCES.md`
