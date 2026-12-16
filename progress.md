# Avancement du projet 2 — Images médicales synthétiques

_Dernière mise à jour : 2026-12-16 20:00 — phase en cours : 3 (CVAE) ; relance (b) max 80 epochs_

## Vue d'ensemble
| Phase | Statut | Preuve |
|---|---|---|
| 0 — Mise en place | ✅ terminée | commit `4b7d34e`, `python -m src.utils.check_env` → « CUDA utilisable » |
| 1 — Données | ✅ terminée | commit `ca59ac4`, `results/tables/class_counts.csv`, `pytest` 12 passés |
| 2 — Baseline | ✅ terminée | commits `382c36c` + `96a43df` (early stopping), `results/tables/baseline.csv` 6 lignes, `pytest` 23 passés | `results/tables/baseline.csv` 6 lignes, `pytest` 23 passés, notebook 02 exécuté |
| 3 — CVAE | ⏳ | |
| 4 — cGAN | ⏳ | |
| 5 — Qualité de génération | ⏳ | |
| 6 — Utilité pour le classifieur | ⏳ | |
| 7 — Mémorisation | ⏳ | |
| 8 — Démo | ⏳ | |
| 9 — Documentation et rapport | ⏳ | |

## ✅ Fait
- [x] Venv Python 3.11.18 (`.venv/`), torch 2.11.0+cu128, torchvision 0.26.0+cu128 — `requirements-lock.txt`
- [x] `requirements.txt` (sans torch) et `requirements-lock.txt` (`uv pip freeze`, 84 paquets) — commit `4b7d34e`
- [x] `.gitignore`, README minimal, `projet.md` copié à la racine — commit `4b7d34e` (ce fichier et progress.md sont ensuite sortis de Git, voir Décisions)
- [x] Utilitaires `src/utils/` : `seed.py`, `env.py` (device, AMP bf16/fp16/fp32, GradScaler, pic VRAM), `config.py` (YAML + hardware + `--seed/--epochs/--subset/--resume`), `checkpoint.py` (écriture atomique, reprise) — commit `4b7d34e`
- [x] `configs/hardware/local.yaml` (bf16, batch 128) et `colab.yaml` (fp16, batch 256) — commit `4b7d34e`
- [x] `check_env` : RTX A500 Laptop, 4.00 Go de VRAM (3.23 Go libres), cuDNN 91900, bf16 oui, test de calcul OK en bfloat16 (pic 0.047 Go)
- [x] Tests `tests/test_utils.py` : 7 passés avec GPU ; 6 passés + 1 ignoré (test GPU) avec `CUDA_VISIBLE_DEVICES=-1`
- [x] Phase 1 — `configs/data.yaml` (dataset, size 64, root, `rare_threshold: 0.02`, `intermediate_threshold: 0.05`, chemin du CSV) — commit `ca59ac4`
- [x] Phase 1 — `data/download.py` lancé : `data/raw/dermamnist_64.npz` (100 Mo) ; train 7007, val 1003, test 2005, images (N, 64, 64, 3)
- [x] Phase 1 — `src/data/dermamnist.py` (chargement en RAM, effectifs, colonne `group` rare / intermediate / common) ; `python -m src.data.dermamnist` → `results/tables/class_counts.csv` (rares : 3, 6 ; intermédiaire : 0)
- [x] Phase 1 — `tests/test_data.py` (tailles officielles des splits, formes, CSV cohérent, groupes attendus) : suite complète 12 passés
- [x] Phase 1 — `notebooks/01_donnees.ipynb` exécuté sans erreur (nbconvert) → `results/figures/class_counts_train.png`, `results/samples/real_examples_per_class.png`
- [x] Phase 1 — `data/DATASHEET.md` (source, licence, citations, effectifs, déséquilibre, limites) ; README : commandes de la phase 1
- [x] `nbconvert` et `ipykernel` ajoutés à `requirements.txt` ; `requirements-lock.txt` régénéré (122 lignes)
- [x] Phase 2 — `configs/classifier.yaml` (variantes `a` / `b` via `--variant`), `src/models/classifier.py` (ResNet-18 64 × 64 : conv1 3 × 3 stride 1, sans maxpool, 11,2 M paramètres, poids aléatoires), `src/data/loaders.py` (transforms v2, sous-ensemble, `WeightedRandomSampler`), `src/eval/metrics.py` (métriques par classe, score rares, IC bootstrap), `src/eval/summarize.py` (moyenne ± écart-type), `src/train/train_classifier.py` (runs/, last.pt / best.pt, reprise, pic VRAM)
- [x] Phase 2 — `tests/test_classifier.py` : suite complète 23 passés
- [x] Phase 2 — essais rapides `--subset 500 --epochs 1` (a) et (b) OK ; train complet : ≈ 14 s / epoch après la 1re (≈ 95 s : démarrage des workers Windows + autotuning cuDNN), ≈ 9 min 20 par run de 30 epochs, pic VRAM 1,49 Go, GPU ≈ 70 °C
- [x] Phase 2 — première série (a) et (b) × 3 graines, 30 epochs fixes (16:50 → 17:48), remplacée par la relance avec early stopping
- [x] Phase 2 — commit version 30 epochs fixes `382c36c`
- [x] Phase 2 — early stopping : `epochs: 50` (maximum) + `early_stopping.patience: 10` sur le macro-F1 de validation ; testé sur `--subset 500` (meilleure epoch 28, arrêt à 38) et en reprise d'un run arrêté (aucune epoch relancée)
- [x] Phase 2 — relance (a) et (b) × 3 graines avec early stopping (18:00 → 19:25, log `runs/baseline_series.log`) ; anciens runs 30 epochs dans `runs/old_30epochs/` ; `baseline.csv` régénéré (colonnes `max_epochs`, `patience`, `last_epoch`)
- [x] Phase 2 — `notebooks/02_baseline.ipynb` exécuté → `results/figures/baseline_recall_per_class.png`, `baseline_confusion.png` ; README : section phase 2 et résultats

## 🔄 En cours
- [ ] Relance (b) × 3 graines avec `epochs: 80` (patience 10 inchangée), lancée vers 19:55, log `runs/baseline_b80_series.log` ; anciens runs (b) à 50 epochs dans `runs/old_b_50epochs/` ; les lignes `baseline_b` de `baseline.csv` seront remplacées → puis README, notebook 02, commit `exp(classifier): baseline (b) max 80 epochs`
- [ ] Phase 3 (plan validé) : `configs/cvae.yaml`, `src/models/cvae.py` (avec fonction d'échantillonnage), `src/utils/watermark.py`, `src/train/train_cvae.py`, tests, notebook 03

## ⏳ À faire (phase en cours puis suivante)
- [ ] Ajouter le remote GitHub et pousser, dès que l'URL du dépôt est fournie

## ⛔ Blocages et questions pour moi
- Pas de dépôt GitHub pour l'instant : commits locaux sans numéro d'issue (décision du 2026-12-16).

## 📊 Résultats clés
Données (`results/tables/class_counts.csv`) : train 7007 / val 1003 / test 2005 ; melanocytic nevi = 66,98 % du train ; rapport majoritaire / minoritaire = 58,7 (4693 / 80).

| Expérience | Graines | Rappel classe rare | Macro-F1 | Balanced acc. | Fichier |
|---|---|---|---|---|---|
| Baseline (a) sans augmentation | 0, 1, 2 | 0,514 ± 0,189 (dermatofibroma 0,304 ± 0,226, vascular 0,724 ± 0,158) | 0,545 ± 0,010 | 0,549 ± 0,030 | `results/tables/baseline.csv` |
| **Baseline (b)** aug. + sur-échantillonnage | 0, 1, 2 | **0,715 ± 0,059** (dermatofibroma 0,580 ± 0,109, vascular 0,851 ± 0,087) | 0,642 ± 0,027 | 0,636 ± 0,028 | `results/tables/baseline.csv` |

AUC macro : (a) 0,922 ± 0,014, (b) 0,955 ± 0,002. Règle : max 50 epochs + early stopping patience 10 sur le macro-F1 de val.

Points d'attention phase 2 : (a) très instable sur les rares (rappel 0,30 à 0,65 selon la graine ; dermatofibroma 0,04 pour la graine 2) ; (b) atteint toujours le maximum de 50 epochs (meilleures epochs 40-46) : c'est le cosinus (lr ≈ 0 à la fin) et non l'early stopping qui termine (b) ; classe de contrôle `actinic keratoses` : 0,460 (a) → 0,490 (b), plus de dégradation (elle venait de l'arrêt à 30 epochs). Première série à 30 epochs fixes (commit `382c36c`) : (b) rappel rares 0,683 ± 0,019, macro-F1 0,605.

## 🧭 Décisions prises
- 2026-12-16 — **progress.md versionné** (projet.md §9) : retiré du `.gitignore`, commit `docs(progress): session du AAAA-MM-JJ` à chaque fin de session. `projet.md` reste local. Remplace la décision antérieure qui l'excluait de Git.
- 2026-12-16 — **Classifieur : maximum porté à 80 epochs** (patience 10 et sélection sur le macro-F1 de val inchangées), car (b) atteignait toujours le plafond de 50. Seule (b) est relancée (demande de l'utilisateur) ; (a) reste à 50 epochs max (elle s'arrête à 27-39 de toute façon). Attention : le cosinus est calé sur le maximum, donc (a) et (b) n'ont plus exactement le même calendrier de learning rate.
- 2026-12-16 — Classifieur **sans pré-entraînement ImageNet** (choix d'implémentation de la phase 2, expliqué à l'utilisateur : reproductibilité, et l'apport du synthétique n'est pas masqué par le pré-entraînement) ; adaptation 64 × 64 = conv1 3 × 3 stride 1, sans maxpool (dernière carte 8 × 8).
- 2026-12-16 — **Phase 3 (plan validé)** : CVAE conditionné en one-hot (7 canaux constants en entrée de l'encodeur, concaténé à z dans le décodeur), latent 128, perte = reconstruction + β·KL avec β et annealing du KL dans la config ; KL et log-variance calculés en **fp32** même sous AMP ; meilleur checkpoint sur la perte de **validation (ELBO)**, jamais sur le test ; grilles avec une ligne par classe (rares incluses), reconstructions et interpolation latente, filigrane « SYNTHÉTIQUE ».
- 2026-12-16 — **Échantillonnage des classes pour les modèles génératifs (CVAE et cGAN)** : poids par classe ∝ 1/√(effectif), réglé dans la config (sur-échantillonnage modéré des rares).
- 2026-12-16 — **Une seule graine pour le CVAE et le cGAN** (les 3 graines s'appliquent aux classifieurs) : à mentionner dans les limites du rapport.
- 2026-12-16 — `src/generate.py` reporté à la phase 5 ; la fonction d'échantillonnage (classe, nombre d'images, graine) est dans `src/models/cvae.py` dès la phase 3 et sert aux grilles.
- 2026-12-16 — **Règle d'entraînement du classifieur, pour toutes ses expériences (phases 2 et 6)** : au plus 50 epochs, arrêt anticipé si le macro-F1 de **validation** ne s'améliore pas pendant 10 epochs (patience 10), meilleur checkpoint choisi sur ce même macro-F1 de validation ; le test n'est jamais utilisé pour la sélection. Remplace les 30 epochs fixes. Raison (utilisateur) : (b) n'avait pas convergé (meilleure epoch 27-30) et les jeux augmentés de la phase 6 auront des epochs plus longues, donc un nombre d'epochs fixe rendrait la comparaison inéquitable. Le cosinus reste calé sur le maximum (50 epochs).
- 2026-12-16 — Phase 2 (plan validé) : meilleur checkpoint choisi sur le **macro-F1 de validation** (test évalué une seule fois, sur ce checkpoint) ; variante (b) = flips H/V, rotation ±20°, jitter couleur (0,2 / 0,2 / 0,2 / 0,02) + `WeightedRandomSampler` qui tire chaque classe rare en moyenne autant que la classe intermédiaire (228), autres classes inchangées. AdamW lr 1e-3, wd 5e-4, cosinus, 30 epochs, sans label smoothing, ResNet-18 sans pré-entraînement. Les runs `--subset` ne sont pas écrits dans `baseline.csv`.
- 2026-12-16 — Seuils validés par l'utilisateur : `rare_threshold = 0.02` → classes rares ciblées `dermatofibroma` (3) et `vascular lesions` (6) ; `intermediate_threshold = 0.05` → `actinic keratoses` (0), classe intermédiaire de contrôle non ciblée (vérifier que le synthétique ne la dégrade pas). Groupes calculés automatiquement depuis les effectifs du train.
- 2026-12-16 — Licence DermaMNIST = CC BY-NC 4.0 (métadonnées `medmnist`) ; projet.md corrigé (il indiquait CC BY 4.0).
- 2026-12-16 — Évaluation (phases 2 et 6) : rappel et F1 par classe, score agrégé « classes rares » = moyenne des deux classes rares, IC 95 % par bootstrap sur le test (23 et 29 images), en plus de moyenne ± écart-type sur 3 graines ; la classe intermédiaire est rapportée à part. Noté dans `data/DATASHEET.md`.
- 2026-12-16 — Notebooks exécutés avec `jupyter nbconvert --execute --inplace` et commités avec leurs sorties ; `nbconvert` et `ipykernel` ajoutés au venv (accord de l'utilisateur).
- 2026-12-16 — Racine du dépôt : `ProjetImageMed/` (au lieu de `projet-2-images-medicales/`) — dossier déjà existant.
- 2026-12-16 — Python 3.11.18 dans un venv `.venv` géré par uv (3.14.11 aussi présent mais écarté) — même version que Colab/Kaggle, meilleure compatibilité lpips/medmnist/gradio.
- 2026-12-16 — torch/torchvision hors de `requirements.txt` (index CUDA cu128 en local, préinstallés sur Colab) ; versions exactes dans `requirements-lock.txt`.
- 2026-12-16 — Arborescence minimale : chaque dossier/config est créé dans la phase qui l'utilise.
- 2026-12-16 — Docs et commentaires en français, identifiants de code en anglais.
- 2026-12-16 — Précision AMP configurable (`amp_dtype: bf16|fp16|fp32`) dans `configs/hardware/*.yaml`, bf16 par défaut en local ; fp16 dans `colab.yaml` car le T4 ne gère pas bf16 nativement (repli automatique bf16 → fp16 si non supporté).
- 2026-12-16 — Tests exécutables sans GPU (calculs sur CPU, test GPU marqué `skipif`).
- 2026-12-16 — Git local (`main`), commits sans numéro d'issue ; remote ajouté et push quand l'utilisateur fournit l'URL GitHub.
- 2026-12-16 — ~~progress.md non versionné~~ (remplacé, voir plus haut) — `projet.md` et `progress.md` ignorés par Git et retirés du suivi (restent en local) — décision de l'utilisateur. Historique réécrit (filter-branch) pour qu'ils n'apparaissent dans aucun commit : phase 0 = `4b7d34e`, gitignore = `d0dd96c` ; le commit `docs(progress)` vide a disparu. Conséquence : le commit `docs(progress)` de fin de session (projet.md §9) ne contient plus progress.md ; les preuves restent les commits de code et les fichiers de résultats.

## ➡️ Prochaine étape
Faire valider le plan de la phase 3 (CVAE) proposé en fin de session 3, puis commencer par `configs/cvae.yaml` et `src/models/cvae.py`. Vérifier d'abord l'environnement : `.venv\Scripts\python -m pytest -q` (23 passés attendus).

## 📓 Journal des sessions
- 2026-12-16 (3) — Phase 2 : classifieur ResNet-18 64 × 64, métriques par classe + IC bootstrap, série (a)/(b) × 3 graines, commit `382c36c` ; puis règle max 50 epochs + early stopping (patience 10, val macro-F1) et relance. (b) : rappel rares 0,715 ± 0,059 contre 0,514 ± 0,189 pour (a).
- 2026-12-16 (2) — Phase 1 : DermaMNIST 64 × 64 téléchargé, effectifs et groupes (seuils 2 % / 5 %), tests données, notebook 01, DATASHEET (licence CC BY-NC, IC bootstrap prévus). Commit `ca59ac4`.
- 2026-12-16 — Phase 0 : venv 3.11 + PyTorch cu128, utilitaires (graines, AMP, configs, checkpoints), configs matérielles, tests (avec et sans GPU), check_env OK sur la RTX A500. Commit `4b7d34e`.
