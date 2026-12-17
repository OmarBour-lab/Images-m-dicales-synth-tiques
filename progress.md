# Avancement du projet 2 — Images médicales synthétiques

_Dernière mise à jour : 2026-12-17 11:15 — phase 6 : core + extra récupérés, aug200 et control_additive en cours sur Kaggle ; phase 9 en cours_

## Vue d'ensemble
| Phase | Statut | Preuve |
|---|---|---|
| 0 — Mise en place | ✅ terminée | commit `4b7d34e`, `python -m src.utils.check_env` → « CUDA utilisable » |
| 1 — Données | ✅ terminée | commit `ca59ac4`, `results/tables/class_counts.csv`, `pytest` 12 passés |
| 2 — Baseline | ✅ terminée (v4, protocole figé) | `results/tables/baseline.csv`, `baseline_summary.csv`, `notebooks/02_baseline.ipynb` ; v1-v3 dans `results/tables/archive/` |
| 3 — CVAE | ✅ terminée | commit `b5da17d`, `runs/20261216-195650_cvae_s0`, `results/samples/cvae/` |
| 4 — cGAN | ✅ terminée (run 2) | `runs/20261217-011158_cgan_s0` (best.pt epoch 130, FID 90,8), `results/tables/cgan_fid_curve.csv`, `results/samples/cgan/` ; run 1 effondré dans `runs/old_cgan_collapse/` |
| 5 — Qualité de génération | ✅ terminée | commit `b995e55`, `results/tables/generation_quality.csv`, `notebooks/04_generation.ipynb` |
| 6 — Utilité pour le classifieur | 🔄 core + extra faits ; aug200 et control_additive en cours | commit `d133fdb`, `data/synthetic/`, blocs `phase6_core`, `phase6_extra`, `aug200` |
| 7 — Mémorisation | ✅ terminée | commit `76804e3`, `results/tables/memorization*.csv`, `results/figures/memorization/CONCLUSION.md` |
| 8 — Démo | ✅ terminée | commit `faefab3`, `demo/app.py`, `demo/screenshot_*.jpg` |
| 9 — Documentation et rapport | 🔄 MODEL_CARD et ETHIQUE faits | `docs/MODEL_CARD.md`, `docs/ETHIQUE.md` |

## 📍 État actuel (2026-12-17 11:15)
- **Phase 6** : `phase6_core` et `phase6_extra` récupérés (17 runs T4, commits `1d2090a`, `07326d8`). AUG-100 < (b) sur le rappel des rares (−0,11, IC excluant 0). **Biais de dilution** détecté (le synthétique remplace la moitié des tirages réels des rares) → bloc **`control_additive`** lancé à 11:10 (fin ≈ 12:55) ; **`aug200`** en cours depuis ≈ 10:40 (fin ≈ 11:50).
- Phases 5, 7, 8 terminées ; phase 9 : MODEL_CARD, ETHIQUE, brouillon du rapport (section 5 et conclusion à écrire après les contrôles).
- Durée mesurée d'un run de classifieur sur T4 : ≈ 20 min.

## ☁️ Kaggle
- **Compte vérifié** (2026-12-17 matin) ; **authentification OK** (`kaggle kernels list --mine`, jeton dans `~/.kaggle/access_token` — ne jamais lire ce fichier).
- **« T4 x2 »** sélectionné par la CLI : `kaggle kernels push --accelerator NvidiaTeslaT4` (valeur `accelerator` de `configs/kaggle.yaml`) ; rien à choisir sur le site.
- **Arrêt automatique** : le notebook est un run non interactif d'une seule cellule, la session s'arrête à la fin (pas de quota consommé ensuite).
- Correction d'encodage UTF-8 de la sortie de la CLI dans les scripts : commit `ed88b21`.
- **Bloc `test` réussi de bout en bout** (08:45 → 08:51) : 2 × Tesla T4, un job par GPU, sans erreur ; https://www.kaggle.com/code/omarbourezgui/projetimagemed-test. Sorties récupérées (`kaggle_out/test/`) et importées : `runs/20261217-084946_baseline_b_s0`, `runs/20261217-084946_cgan_s0` (essais `--subset`, à ne pas exploiter).
  - Commandes : statut `.venv\Scripts\kaggle kernels status omarbourezgui/projetimagemed-<bloc>` ; récupération `.venv\Scripts\python scripts/kaggle_fetch.py <bloc>`.
  - Après chaque import, vérifier `git diff` : l'import réécrit les CSV de `results/` déjà présents (mêmes valeurs, fins de ligne changées) → `git checkout --` sur les fichiers qui n'ont pas changé.
- **Bloc `aug200` demandé, non lancé** (voir Blocages) : (b) × 3, AUG-200 CVAE × 3, AUG-200 cGAN × 3 sur T4 x2, protocole figé, images synthétiques = 2 × l'effectif réel des classes rares, même graine fixe que AUG-100, sans bandeau, colonne `hardware` ; analyse séparée « effet de la quantité de synthétique (T4) » contre son propre (b) T4, plus (b) local contre (b) T4 (reproductibilité).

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
- [x] **cGAN, run 1** terminé à 23:00, archivé dans `runs/old_cgan_collapse/` : meilleure FID **251,3** (epoch 130 ; contrôle : réel 19,5, bruit 490) ; effondrement de mode jusqu'au bout, sans divergence
- [x] Diagnostic du run 1 (journal) : échantillonnage correct (z distincts), pas un effet de BatchNorm (diversité 0,6 à 1,6 en eval comme en train avec un batch réaliste, contre 26,8 pour le réel), sensibilité à z ≈ 1 niveau de gris contre 19 à 123 pour un changement de classe → **vrai effondrement de mode**
- [x] **cGAN, run 2** (n_dis 2 + TTUR, 01:11 → 01:55) : **meilleure FID 90,8** (epoch 130, contre 251 au run 1) ; diversité intra-classe 12 à 28 (réel 18 à 40), règle d'arrêt non déclenchée ; images variées et reconnaissables par classe, quelques quasi-doublons → cGAN **conservé** pour la phase 6
- [x] **Baseline v4** terminée à 01:11 (deux reprises en `--resume`, sans perte) : (b) macro-F1 **0,692 ± 0,023**, rappel rares **0,731 ± 0,085** ; (a) 0,556 ± 0,021 / 0,520 ± 0,021 ; `baseline_summary.csv`, notebook 02 (colonne `best_ckpt_macro_f1` à la place de `last_epoch`), README, journal
- [x] Protocole figé du classifieur (80 epochs, 7 007 images tirées / epoch, checkpoint final, meilleur de validation en secondaire, colonne `hardware`) : `configs/classifier.yaml`, `src/data/loaders.py`, `src/train/train_classifier.py`, `src/utils/env.py::hardware_name`, test `test_epoch_has_fixed_number_of_samples`
- [x] v1, v2, v3 archivées dans `results/tables/archive/` (vérifiées run par run contre `test_metrics.json`) ; runs v3 dans `runs/old_80epochs_earlystop/`
- [x] Phase 4 — `configs/cgan.yaml`, `src/models/cgan.py`, `src/eval/fid.py` (Inception torchmetrics, cache des features réelles, FID par valeurs propres symétriques : 5,8 s au lieu de 62 s, test contre `scipy.linalg.sqrtm`), `src/train/train_cgan.py`, `tests/test_cgan.py` ; suite complète **40 passés**
- [x] Kaggle préparé, **non lancé** (compte non vérifié par téléphone) : `configs/kaggle.yaml`, `configs/hardware/kaggle.yaml`, `scripts/kaggle_push_code.py` / `kaggle_run.py` / `kaggle_fetch.py` / `import_kaggle_results.py`, blocs `kaggle/test`, `kaggle/cgan` (+ `phase6_cvae`, `phase6_cgan` à compléter) ; authentification par jeton vérifiée (`kaggle datasets list --mine`) ; liste des fichiers du zip et import testés à blanc
- [x] `docs/JOURNAL_EXPERIENCES.md` (v1 à v4, CVAE, organisation, plan réduit, Kaggle, cGAN) ; `projet.md` : plan réduit, protocole figé, règle du journal (§9)
- [x] Phase 3 — `configs/cvae.yaml`, `src/models/cvae.py` (CVAE one-hot, μ / log σ² / KL en fp32, `sample(model, classe, n, graine)`), `src/utils/watermark.py` (bandeau « SYNTHÉTIQUE » sur chaque vignette générée, pas sur les réelles), `src/eval/samples.py` (grilles une ligne par classe, courbes), `src/data/loaders.py::class_balancing_weights` (∝ 1/effectif^0,5), `src/train/train_cvae.py` (sélection sur la perte de val, early stopping patience 15 après warm-up)
- [x] Phase 3 — `tests/test_cvae.py` : suite complète 30 passés
- [x] Phase 3 — essais `--subset 500 --epochs 1` puis train complet 4 epochs : perte val 413 → 138, ≈ 7-10 s / epoch (en parallèle de (b)), pic VRAM 0,40 Go
- [x] Phase 3 — 1er entraînement complet (19:45) : propre jusqu'à l'epoch 34 (meilleure perte val 57,2 : reconstruction 37,3 + KL 19,9), puis **divergence à l'epoch 36** (perte val ≈ 1e17, KL train ≈ 1000), arrêt anticipé à 49 ; archivé dans `runs/old_cvae_diverged/`. Mesure sur le checkpoint : norme du gradient ≈ 180 (max 206), log σ² entre -12 et 1,8
- [x] Phase 3 — stabilisation : `model.logvar_clamp: [-20, 5]` et `optim.grad_clip_norm: 500` (config), test `test_logvar_is_clamped` ; suite complète 31 passés
- [x] Phase 3 — 2e entraînement complet (`runs/20261216-195650_cvae_s0`, log `runs/cvae_train.log`) : **stable**, perte val après warm-up entre 51,9 et 60,9 (saut max 3,4 entre epochs), atteint le maximum de 100 epochs (meilleure : 99, perte val 51,9 = reconstruction 32,3 + KL 19,5 ; encore en lente amélioration), pic VRAM 0,40 Go → `results/samples/cvae/` (samples_per_class, reconstructions, interpolation), `results/figures/cvae_losses.png`
- [x] Phase 3 — `notebooks/03_cvae.ipynb` exécuté (figures en liens vers `results/`) ; README : section phase 3
- [x] Phase 3 — damier : léger, visible seulement à l'agrandissement ; énergie au pic (π, π) ≈ 75 × celle des images réelles (1,5e-5 contre 2,0e-7) → remplacement des ConvTranspose par upsample + conv 3 × 3 **proposé, non appliqué** (attend l'accord)
- [x] Phase 3 — contrôle rapide du conditionnement (hors `results/`) : 200 images CVAE / classe classées par (b) graine 0 (`runs/old_b_50epochs/20261216-183402_baseline_b_s0`) → bonne classe : vascular 56,5 %, dermatofibroma 19 %, nevi 98,5 %, autres 0-0,5 % (tout part en nevi). Témoins avec le même classifieur : réel val 39-94 % selon la classe ; reconstructions CVAE de val 0 / 0 / 0,9 / 16,7 / 0 / 99,9 / 71,4 % ; réel val flouté σ = 3 : 0 / 1,9 / 0,9 / 25 / 0 / 99 / 50 % → l'échec vient surtout du **flou** (perte de texture), pas du conditionnement ; la classe passe par la couleur et la forme (vascular)
- [x] Phase 3 — commit `b5da17d` `feat(cvae)`

## ⏳ À faire (phase en cours puis suivante)
- [ ] Phase 5 (FID/KID globaux et par classe, précision/rappel génératifs, taux de bonne classe par (b), grilles réel / CVAE / cGAN)
- [ ] Phase 6 sur Kaggle après vérification du compte : AUG-100 × 3 graines + TSTR × 1 graine, pour CVAE et cGAN (compléter `blocks.phase6_*` de `configs/kaggle.yaml`, puis bloc `test` de bout en bout)
- [ ] Phases 7 (mémorisation), 8 (démo Gradio), 9 (README, MODEL_CARD, ETHIQUE, rapport)
- [ ] Ajouter le remote GitHub et pousser, dès que l'URL du dépôt est fournie

## ⛔ Blocages et questions pour moi
- **Phase 6 et `aug200`** : le dernier message de l'utilisateur supposait la phase 6 en cours en local, « puis graines 3 et 4 » ; en réalité rien ne tourne, le code de la phase 6 n'existe pas et le plan réduit ne prévoit que les graines 0, 1, 2. Question posée : coder la phase 6 (code commun AUG-100 local / AUG-200 Kaggle, images générées une fois en local et envoyées dans le dataset Kaggle) ou faire la phase 5 d'abord ? Graines 3 et 4 : seulement sur confirmation.
- Pas de dépôt GitHub pour l'instant : commits locaux sans numéro d'issue (décision du 2026-12-16).

## 📊 Résultats clés
Données (`results/tables/class_counts.csv`) : train 7007 / val 1003 / test 2005 ; melanocytic nevi = 66,98 % du train ; rapport majoritaire / minoritaire = 58,7 (4693 / 80).

| Expérience | Graines | Rappel classe rare | Macro-F1 | Balanced acc. | Fichier |
|---|---|---|---|---|---|
| Baseline (a) sans augmentation | 0, 1, 2 | 0,520 ± 0,021 (dermatofibroma 0,246 ± 0,025, vascular 0,793 ± 0,034) | 0,556 ± 0,021 | 0,542 ± 0,011 | `results/tables/baseline.csv` |
| **Baseline (b)** aug. + sur-échantillonnage | 0, 1, 2 | **0,731 ± 0,085** (dermatofibroma 0,623 ± 0,133, vascular 0,839 ± 0,040) | 0,692 ± 0,023 | 0,678 ± 0,027 | `results/tables/baseline.csv` |
| cGAN run 2 (génération) | 0 | — | — | — | FID 90,8 (epoch 130) ; réel 19,5, bruit 490 — `results/tables/cgan_fid_curve.csv` |

AUC macro : (a) 0,918 ± 0,002, (b) 0,960 ± 0,001. Protocole figé v4 : 80 epochs de 7 007 images, checkpoint final ; historique v1-v3 dans `docs/JOURNAL_EXPERIENCES.md`.

Points d'attention phase 2 : (a) très instable sur les rares (rappel 0,30 à 0,65 selon la graine ; dermatofibroma 0,04 pour la graine 2) ; (b) atteint toujours le maximum de 50 epochs (meilleures epochs 40-46) : c'est le cosinus (lr ≈ 0 à la fin) et non l'early stopping qui termine (b) ; classe de contrôle `actinic keratoses` : 0,460 (a) → 0,490 (b), plus de dégradation (elle venait de l'arrêt à 30 epochs). Première série à 30 epochs fixes (commit `382c36c`) : (b) rappel rares 0,683 ± 0,019, macro-F1 0,605.

## 🧭 Décisions prises
- 2026-12-17 — **Contrôle additif** (utilisateur) : AUG-100 additif (images rares réelles tirées comme dans (b), synthétique en plus) CVAE et cGAN × 3 graines contre (b) rares × 2 × 3 graines = comparaison principale de l'effet du synthétique ; AUG-100 contre (b) = effet en pratique avec dilution ; AUG-200 = variante avec dilution (1/3 de tirages réels pour les rares). Fréquences vérifiées (`results/tables/sampling_check.csv`).
- 2026-12-17 — Phase 5 : précision / rappel génératifs par classe sur des échantillons de même taille (réel / généré) ; témoins « réel train » et « réel test ».
- 2026-12-17 — Phase 7 : la concentration des voisins du cGAN sur les rares est jugée non bloquante (aucune image sous le 1er centile test → train ; voisins surtout d'autres classes) ; présentée comme résultat dans le rapport.
- 2026-12-17 — **Phase 6 entièrement sur Kaggle T4** (utilisateur), (b) compris ; (b) v4 locale = contrôle de reproductibilité ; GPU local pour les phases 5 et 7 (et repli). Graines 0-4 pour (b) et AUG-100, 0-2 pour AUG-200, TSTR × 1. Remplace la décision « phase 6 principale sur la RTX A500 ».
- 2026-12-17 — AUG-x : sur-échantillonnage de (b) appliqué à la classe entière (réel + synthétique), même fréquence des rares que (b) ; TSTR avec la même recette que (b). Résultats T4 dans `results/tables/utility.csv`. Images synthétiques sans bandeau dans `data/synthetic/` (graines 100000 / 200000 + classe).
- 2026-12-17 — Sorties Kaggle de la phase 6 sans checkpoints du classifieur (`test_predictions.npz` gardé) ; dans un bloc, un run en échec n'arrête plus les suivants.
- 2026-12-17 — **Pas de correction du damier du CVAE** (utilisateur) : les ConvTranspose restent ; le léger damier est mentionné dans les limites du rapport.
- 2026-12-17 — **Kaggle pour des expériences autonomes sur T4** (utilisateur) : la phase 6 principale et ses graines restent sur la RTX A500 (même matériel) ; Kaggle sert à l'expérience complémentaire AUG-200, comparée à son propre (b) sur T4.
- 2026-12-16 — **cGAN, relance unique** (utilisateur) après le diagnostic de vrai effondrement de mode : n_dis 2 + TTUR (1e-4 / 4e-4) combinés, diversité intra-classe suivie, arrêt si < 5 à l'epoch 40, lancement après la baseline v4. Si ce run échoue : abandon du cGAN, CVAE modèle principal de la phase 6, pas de troisième essai.
- 2026-12-16 — **Repli local cette nuit** (utilisateur) : Kaggle indisponible (compte non vérifié) → baseline v4 et cGAN en local, en parallèle si VRAM cumulée < 3,5 Go, sinon cGAN d'abord ; infrastructure Kaggle préparée sans lancement. Appliqué à 22:29 (pic 3,8 Go) : baseline en pause, reprise après le cGAN.
- 2026-12-16 — **Plan réduit** (échéance vendredi), détaillé dans `projet.md` §1 bis : un seul run de cGAN sans réglage ; phase 6 = AUG-100 × 3 + TSTR × 1 par modèle (AUG-200 si le temps le permet) ; phase 6 bis et masque de lésion supprimés ; démo simple ; rapport à partir du journal et des CSV ; Kaggle pour les blocs lourds.
- 2026-12-16 — **Protocole du classifieur figé** (remplace les règles « early stopping » ci-dessous) : 80 epochs fixes, cosinus sur 80, une epoch = 7 007 images tirées par le sampler pour toutes les expériences, évaluation sur le checkpoint final (meilleur de validation en information secondaire), graines 0, 1, 2, colonne `hardware`. Raison : validation trop bruitée (12 et 14 images rares ; (b) graine 1 arrêtée à 32 en v3) et même nombre de mises à jour en phase 6.
- 2026-12-16 — **Journal des expériences** `docs/JOURNAL_EXPERIENCES.md` : une entrée par série ou incident, au moment où il arrive (règle ajoutée à `projet.md` §9).
- 2026-12-16 — **Parallélisme GPU** (règle de l'utilisateur) : plusieurs entraînements en même temps autorisés tant que le pic de VRAM cumulé reste < 3,5 Go (vérifier avec `nvidia-smi`), sinon file d'attente. Signaler tout ralentissement anormal (GPU déjà à 83-86 °C). Constat du 2026-12-16 vers 20:00 : (b) + CVAE en parallèle = 2,73 Go, mais bridage thermique logiciel (raison 0x20, horloge SM 1095 / 2100 MHz) et epochs de (b) à 26-38 s au lieu de 14 s.
- 2026-12-16 — CVAE : ajout de deux garde-fous numériques après une divergence à l'epoch 36 (bornes de log σ² [-20, 5], écrêtage du gradient à 500 ≈ 2,5 × la norme typique) ; les autres hyperparamètres sont inchangés.
- 2026-12-16 — Mention « SYNTHÉTIQUE » : bandeau rouge sur **chaque vignette générée** (et pas un filigrane global, qui recouvrait aussi les images réelles de la grille des reconstructions). Augmentation du CVAE limitée aux flips (pas de jitter de couleur).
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
Reprise après une coupure éventuelle du PC (12:15-13:00) ; Kaggle continue seul.
1. Statut : `.venv\Scripts\kaggle kernels status omarbourezgui/projetimagemed-aug200` et `…-control-additive` (fins estimées ≈ 11:50 et ≈ 12:55).
2. Récupération (dès COMPLETE) : `.venv\Scripts\python scripts/kaggle_fetch.py aug200` puis `… control_additive` ; vérifier `git status` (seul `results/tables/utility.csv` doit changer ; `git checkout --` sur les autres CSV si leurs fins de ligne changent) et l'absence de `Traceback` dans `kaggle_out/<bloc>/out/logs/gpu*.log` (aug200 : 3 runs par GPU ; contrôle : 5 et 4).
3. Analyse : `.venv\Scripts\python -m src.eval.utility` puis `cd notebooks; ..\.venv\Scripts\jupyter nbconvert --to notebook --execute --inplace 05_utilite.ipynb` ; lecture finale dans le builder du notebook 05 (comparaison principale : AUG-100 additif contre (b) rares × 2 ; AUG-100 / AUG-200 contre (b) = effet en pratique avec dilution ; AUG-200 = 1/3 de tirages réels pour les rares ; lien avec les phases 5 et 7).
4. Rapport : remplacer `<<PHASE6>>` et `<<CONCLUSION>>` dans `report/rapport.md` ; README final (phases 5-9, commandes, résultats) ; progress.md + commit `docs(progress): session du 2026-12-17`.

## 📓 Journal des sessions
- 2026-12-17 (matin) — Bilan (baseline v4, cGAN run 2) ; Kaggle vérifié, « T4 x2 » par la CLI, correction UTF-8, bloc `test` lancé ; damier du CVAE non corrigé (décision).
- 2026-12-17 (nuit) — Baseline v4 terminée (b : macro-F1 0,692, rappel rares 0,731) ; cGAN run 2 (n_dis 2 + TTUR) réussi : FID 90,8, plus d'effondrement.
- 2026-12-16 (5) — Plan réduit (vendredi) ; protocole figé du classifieur et relance v4 ; journal des expériences ; cGAN (FID accélérée) lancé en local, effondrement de mode ; infrastructure Kaggle prête, non lancée (compte non vérifié).
- 2026-12-16 (3) — Phase 2 : classifieur ResNet-18 64 × 64, métriques par classe + IC bootstrap, série (a)/(b) × 3 graines, commit `382c36c` ; puis règle max 50 epochs + early stopping (patience 10, val macro-F1) et relance. (b) : rappel rares 0,715 ± 0,059 contre 0,514 ± 0,189 pour (a).
- 2026-12-16 (2) — Phase 1 : DermaMNIST 64 × 64 téléchargé, effectifs et groupes (seuils 2 % / 5 %), tests données, notebook 01, DATASHEET (licence CC BY-NC, IC bootstrap prévus). Commit `ca59ac4`.
- 2026-12-16 — Phase 0 : venv 3.11 + PyTorch cu128, utilitaires (graines, AMP, configs, checkpoints), configs matérielles, tests (avec et sans GPU), check_env OK sur la RTX A500. Commit `4b7d34e`.
