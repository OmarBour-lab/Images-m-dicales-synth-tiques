# Journal des expériences

Toutes les séries, y compris abandonnées, avec leurs incidents. Ce journal sert de base au rapport et à la soutenance.
Règle : une entrée est ajoutée **au moment où** une série démarre ou un incident survient, puis complétée à la fin de la série.

Notations : (a) = classifieur sans augmentation ; (b) = augmentation classique (flips, rotation ±20°, jitter de couleur) + sur-échantillonnage des deux classes rares (`dermatofibroma` = classe 3, `vascular lesions` = classe 6) jusqu'à l'effectif de la classe intermédiaire. « Rappel rares » = moyenne des rappels des classes 3 et 6 sur le test (23 et 29 images). Classe de contrôle = `actinic keratoses` (classe 0). Toutes les métriques sont sur le **test** ; moyenne ± écart-type sur les graines.

Modèle (toutes les versions) : ResNet-18 adapté au 64 × 64 (conv1 3 × 3 stride 1, sans maxpool, sans pré-entraînement), AdamW lr 1e-3, wd 5e-4, cosinus, batch 128, bf16, RTX A500 Laptop (4 Go).

---

## 2026-12-16 — Baseline v1 : 30 epochs fixes

- **Objectif** : première référence (a) / (b) sur des images réelles uniquement (phase 2).
- **Protocole** : `configs/classifier.yaml` avec `epochs: 30`, cosinus sur 30 epochs ; graines 0, 1, 2 ; pas d'arrêt anticipé ; **checkpoint évalué = meilleur macro-F1 de validation**.
- **Résultats** (`results/tables/archive/baseline_v1_30epochs.csv`) :

| | Macro-F1 | Balanced acc. | AUC macro | Rappel rares | Rappel classe 3 | Rappel classe 6 | Classe 0 |
|---|---|---|---|---|---|---|---|
| (a) | 0,549 ± 0,006 | 0,532 ± 0,031 | 0,933 ± 0,002 | 0,426 ± 0,033 | 0,174 ± 0,043 | 0,678 ± 0,100 | 0,505 ± 0,116 |
| (b) | 0,605 ± 0,009 | 0,598 ± 0,008 | 0,947 ± 0,001 | 0,683 ± 0,019 | 0,493 ± 0,091 | 0,874 ± 0,053 | 0,399 ± 0,078 |

  Meilleures epochs : (a) 16-18 (perte d'entraînement 0,01 à la fin : sur-apprentissage) ; (b) 27-30.
- **Problème** : (b) n'avait pas convergé (meilleur checkpoint aux dernières epochs) ; en phase 6, les jeux augmentés auront des epochs plus longues, donc un nombre d'epochs fixe ne donnerait pas le même entraînement à toutes les expériences.
- **Décision (utilisateur)** : passer à un maximum d'epochs + arrêt anticipé (v2).
- **Archives** : runs `runs/old_30epochs/` ; commit `382c36c`.

## 2026-12-16 — Baseline v2 : max 50 epochs + early stopping (patience 10)

- **Objectif** : laisser chaque variante converger.
- **Protocole** : `epochs: 50` (maximum), arrêt si le macro-F1 de validation ne progresse pas pendant 10 epochs ; cosinus calé sur 50 epochs ; graines 0, 1, 2 ; checkpoint évalué = meilleur macro-F1 de validation.
- **Résultats** (`results/tables/archive/baseline_v2_max50.csv`) :

| | Macro-F1 | Balanced acc. | AUC macro | Rappel rares | Classe 3 | Classe 6 | Classe 0 |
|---|---|---|---|---|---|---|---|
| (a) | 0,545 ± 0,010 | 0,549 ± 0,030 | 0,922 ± 0,014 | 0,514 ± **0,189** | 0,304 ± 0,226 | 0,724 ± 0,158 | 0,460 ± 0,038 |
| (b) | 0,642 ± 0,027 | 0,636 ± 0,028 | 0,955 ± 0,002 | 0,715 ± 0,059 | 0,580 ± 0,109 | 0,851 ± 0,087 | 0,490 ± 0,044 |

  Par graine, rappel rares de (a) : 0,597 / 0,648 / **0,298** (graine 2 : classe 3 à 0,043). (b) : arrêts tous à 50 (meilleures epochs 40-46).
- **Problème** : (b) atteint toujours le plafond de 50 epochs (c'est le cosinus, et non l'arrêt anticipé, qui termine l'entraînement) ; (a) très instable sur les classes rares.
- **Décision (utilisateur)** : plafond porté à 80 epochs (v3).
- **Archives** : runs `runs/old_a_50epochs/`, `runs/old_b_50epochs/` ; commit `96a43df`.

## 2026-12-16 — Baseline v3 : max 80 epochs + early stopping

- **Objectif** : lever le plafond qui limitait (b).
- **Protocole** : `epochs: 80` (maximum), patience 10 sur le macro-F1 de validation, cosinus calé sur 80 ; graines 0, 1, 2 ; checkpoint évalué = meilleur macro-F1 de validation. **(b) relancée d'abord seule** ; pendant ce temps, (a) restait celle de v2 (cosinus sur 50) : **écart temporaire de calendrier de learning rate** entre (a) et (b), corrigé ensuite en relançant (a) à 80 (demande de l'utilisateur).
- **Résultats** (`results/tables/archive/baseline_v3_max80_earlystop.csv`) :

| | Macro-F1 | Balanced acc. | AUC macro | Rappel rares | Classe 3 | Classe 6 | Classe 0 |
|---|---|---|---|---|---|---|---|
| (a) | 0,546 ± 0,024 | 0,527 ± 0,014 | 0,916 ± 0,002 | 0,508 ± 0,007 | 0,246 ± 0,066 | 0,770 ± 0,053 | 0,444 ± 0,009 |
| (b) | 0,631 ± **0,074** | 0,616 ± 0,080 | 0,948 ± 0,012 | 0,670 ± **0,098** | 0,478 ± 0,190 | 0,862 ± 0,034 | 0,409 ± **0,175** |

  Par graine pour (b) :

| Graine | Meilleure / arrêt | Macro-F1 | Rappel rares | Classe 0 |
|---|---|---|---|---|
| 0 | 43 / 53 | 0,637 | 0,696 | 0,470 |
| 1 | 22 / **32** | 0,555 | 0,561 | **0,212** |
| 2 | 79 / 80 | 0,701 | 0,753 | 0,545 |

- **Problème** : la graine 1 de (b) est arrêtée dès l'epoch 32, alors que le learning rate (cosinus sur 80) est encore élevé ; l'écart-type de (b) est multiplié par 2 à 3.
- **Cause** : la validation ne contient que 12 (`dermatofibroma`) et 14 (`vascular lesions`) images rares, donc le macro-F1 de validation est trop bruité pour décider de l'arrêt et du checkpoint ; avec un plafond plus haut, l'arrêt tombe plus souvent pendant la phase où le learning rate est encore fort.
- **Décision (utilisateur)** : abandon de l'arrêt anticipé et de la sélection sur la validation ; protocole figé v4.
- **Archives** : runs `runs/old_80epochs_earlystop/` (logs `baseline_b80_series.log`, `baseline_a80_series.log`) ; pas de commit dédié (série remplacée avant commit), CSV archivé dans le commit de v4.

## 2026-12-16 — Baseline v4 : protocole figé (budget fixe 80 epochs, checkpoint final, 3 graines)

- **Objectif** : un protocole unique et figé pour toutes les expériences du classifieur (phases 2 et 6).
- **Protocole** :
  - budget fixe de **80 epochs**, cosinus sur 80, **pas d'arrêt anticipé** ;
  - une epoch = **7 007 images tirées par le sampler** (taille d'une epoch de (b)), identique pour toutes les expériences, phase 6 comprise (jeux augmentés) : **même nombre de mises à jour** (54 pas de 128 par epoch) ;
  - **évaluation principale sur le checkpoint final** ; le meilleur checkpoint selon le macro-F1 de validation est enregistré comme information secondaire (colonnes `best_ckpt_*` du CSV) ;
  - graines 0, 1, 2 (plan réduit) ; colonne `hardware` (nom du GPU) dans le CSV.
- **Lancement** : 2026-12-16 21:56, en local (RTX A500), (b) puis (a), en file d'attente ; à partir de 22:19, en parallèle du cGAN (VRAM cumulée 2,9 Go pendant l'entraînement).
- **Incident (22:28)** : pendant la première FID du cGAN, la VRAM cumulée a atteint **3,8 Go** (> 3,5 Go, règle de l'utilisateur). Application de la règle de repli : série de la baseline arrêtée pendant (b) graine 1 (epoch 8), cGAN seul, puis reprise de la baseline à la fin du cGAN : (b) graine 1 **reprise** depuis `runs/20261216-222437_baseline_b_s1/last.pt` (`--resume`, même run, aucune epoch rejouée ni perdue), puis (b) graine 2, (a) graines 0, 1, 2. Toutes les graines tournent sur le même GPU.
- **Premier résultat** : (b) graine 0 (`runs/20261216-215452_baseline_b_s0`) : checkpoint final macro-F1 0,666, balanced acc. 0,647, rappel rares 0,636 [IC 95 % 0,509 ; 0,759] ; meilleur checkpoint de validation (epoch 69) : macro-F1 0,671.
- **Deuxième reprise (2026-12-17)** : la boucle de la série a été arrêtée pendant (a) graine 1 (epoch ≈ 28) ; reprise en `--resume` depuis `runs/20261217-000350_baseline_a_s1/last.pt`, sans perte. Série terminée le 2026-12-17 à 01:11, toutes les graines sur la RTX A500.
- **Résultats** (test, checkpoint final ; `results/tables/baseline.csv`, `baseline_summary.csv`) :

  | Variante | Macro-F1 | Balanced acc. | AUC macro | Rappel rares | Dermatofibroma | Vascular |
  |---|---|---|---|---|---|---|
  | (a) | 0,556 ± 0,021 | 0,542 ± 0,011 | 0,918 ± 0,002 | 0,520 ± 0,021 | 0,246 ± 0,025 | 0,793 ± 0,034 |
  | (b) | **0,692 ± 0,023** | **0,678 ± 0,027** | **0,960 ± 0,001** | **0,731 ± 0,085** | 0,623 ± 0,133 | 0,839 ± 0,040 |

  Par graine (macro-F1 / rappel rares [IC 95 %] ; meilleur checkpoint de validation) :
  - (b) : g0 0,666 / 0,636 [0,509 ; 0,759] (epoch 69) ; g1 0,705 / 0,757 [0,642 ; 0,871] (epoch 68) ; g2 0,706 / 0,801 [0,687 ; 0,899] (epoch 77).
  - (a) : g0 0,541 / 0,505 [0,403 ; 0,622] (epoch 34) ; g1 0,549 / 0,544 [0,445 ; 0,663] (epoch 33) ; g2 0,580 / 0,510 [0,390 ; 0,641] (epoch 63).
- **Lecture** : (b) bat (a) nettement sur toutes les métriques (+0,14 de macro-F1, +0,21 de rappel des rares). Par rapport à v2 (early stopping, 50 epochs max), (b) gagne +0,05 de macro-F1 ; la variance du rappel des rares de (b) reste forte (dermatofibroma 0,49 à 0,77 selon la graine), ce qui limitera la puissance des comparaisons de la phase 6 avec 3 graines. (a) sur-apprend tôt (train_loss ≈ 1e-4, meilleure epoch de validation 33-34 pour deux graines) mais le checkpoint final reste proche du meilleur. **La référence à battre en phase 6 est (b) v4.**

---

## 2026-12-16 — CVAE (phase 3)

### Run 1 : divergence à l'epoch 36

- **Objectif** : CVAE conditionnel (one-hot), latent 128, perte = reconstruction (erreur quadratique sommée) + β·KL, β de 0 à 1 sur 20 epochs ; poids d'échantillonnage ∝ 1/√(effectif), flips ; max 100 epochs, arrêt anticipé patience 15 sur la perte de validation (après le warm-up) ; meilleur checkpoint sur la perte de validation ; une graine. Config `configs/cvae.yaml`.
- **Résultat** : apprentissage propre jusqu'à l'epoch 34 (meilleure perte de validation 57,2 = reconstruction 37,3 + KL 19,9), puis **divergence à l'epoch 36** : perte de validation ≈ **10¹⁷**, KL d'entraînement ≈ **1 000** ; récupération partielle ; arrêt anticipé à l'epoch 49.
- **Diagnostic** (sur le checkpoint de l'epoch 34) : norme du gradient ≈ 180 (max 206 sur 20 batchs) ; log σ² entre −12 et 1,8 ; |μ| max 5,8. Cause probable : explosion de log σ² puis de exp(log σ²) après un pic de gradient.
- **Décision** : deux garde-fous, sans changer les autres hyperparamètres : log σ² borné à [−20, 5], écrêtage de la norme du gradient à 500 (≈ 2,5 × la norme typique).
- **Archives** : `runs/old_cvae_diverged/`.

### Run 2 : stable

- **Résultat** : stable jusqu'au bout ; perte de validation après warm-up entre 51,9 et 60,9 (saut maximal 3,4 entre deux epochs) ; maximum de 100 epochs atteint, meilleure epoch 99 (perte 51,9 = reconstruction 32,3 + KL 19,5), encore en lente amélioration ; pic VRAM 0,40 Go ; ≈ 7-10 s / epoch.
- **Qualité** : images floues (typique d'un VAE) ; la classe est portée par la couleur et la forme globale.
- **Artefact en damier** : faible, visible seulement à l'agrandissement ; énergie au pic de Nyquist (π, π) ≈ **75 ×** celle des images réelles (1,5e-5 contre 2,0e-7). Cause : convolutions transposées du décodeur. Remplacement par upsample + conv 3 × 3 proposé, non appliqué (en attente de décision) ; le cGAN utilise d'emblée upsample + conv.
- **Contrôle rapide du conditionnement** (hors `results/`) : 200 images par classe classées par (b) v2 graine 0 → bonne classe : vascular 56,5 %, dermatofibroma 19 %, nevi 98,5 %, autres 0-0,5 %. Témoins avec le même classifieur : reconstructions CVAE de validation 0 / 0 / 0,9 / 16,7 / 0 / 99,9 / 71,4 % ; images réelles floutées (σ = 3) 0 / 1,9 / 0,9 / 25 / 0 / 99 / 50 % → l'échec vient surtout du **flou** (perte de texture), pas du conditionnement.
- **Archives** : `runs/20261216-195650_cvae_s0/`, `results/samples/cvae/`, `results/figures/cvae_losses.png` ; commit `b5da17d`.

### Mention « SYNTHÉTIQUE »

- **Problème** : le premier filigrane (texte en diagonale sur toute la figure) recouvrait aussi les images **réelles** de la grille des reconstructions, ce qui était trompeur.
- **Décision** : bandeau rouge « SYNTHÉTIQUE » sur **chaque vignette générée** uniquement (`src/utils/watermark.py`). Commit `b5da17d`.

---

## 2026-12-16 — Organisation du calcul

- **Parallélisme GPU** (règle de l'utilisateur) : plusieurs entraînements en même temps si la VRAM cumulée (`nvidia-smi`) reste < 3,5 Go, sinon file d'attente.
- **Température** : GPU à 83-86 °C avec **bridage thermique logiciel** (raison 0x20, horloge SM ≈ 1 000 / 2 100 MHz). Effet mesuré : une epoch de (b) passe de 14 s (seul, GPU froid) à 26-38 s (en parallèle du CVAE) et à ≈ 45 s (en parallèle du cGAN). Le parallélisme rapporte peu sur ce portable.

## 2026-12-16 — Passage en plan réduit (échéance : vendredi)

- **Raison** : projet complet (code, résultats, démo, rapport, soutenance) à rendre vendredi.
- **Coupé** : réglage d'hyperparamètres du cGAN (un seul run) ; 5 graines (→ 3) ; phase 6 limitée à AUG-100 × 3 graines et TSTR × 1 graine par modèle (AUG-200 seulement s'il reste du temps ; AUG-50 et AUG-bal supprimés) ; phase 6 bis et extension masque de lésion supprimées (perspectives du rapport).

## 2026-12-16 — Passage à Kaggle (GPU T4 x2) : reporté

- **Objectif** : exécuter les blocs lourds (cGAN, phase 6) sur 2 × T4 en parallèle.
- **Fait** : CLI `kaggle` 2.2.5 installée (+ `six`, dépendance manquante) ; authentification par jeton vérifiée (`kaggle datasets list --mine`) ; T4 x2 sélectionnable en ligne de commande (`--accelerator NvidiaTeslaT4`) ; scripts `scripts/kaggle_push_code.py`, `kaggle_run.py`, `kaggle_fetch.py`, `import_kaggle_results.py`, config `configs/kaggle.yaml`, `configs/hardware/kaggle.yaml`, blocs `kaggle/test`, `kaggle/cgan` (+ dossiers `phase6_cvae`, `phase6_cgan` à compléter).
- **Incident** : compte Kaggle **non vérifié par téléphone** (SMS non reçu) → pas de GPU Kaggle le 2026-12-16 au soir.
- **Décision (utilisateur)** : repli en local pour la nuit (baseline v4 + cGAN en parallèle) ; infrastructure Kaggle préparée mais **non lancée** ; nouvel essai de vérification le 2026-12-17 au matin pour la phase 6.

---

## 2026-12-16 — cGAN (phase 4), run 1

- **Protocole** : cDCGAN (`configs/cgan.yaml`) : générateur [z (128), embedding de classe (128)] → 4 × 4 → 4 blocs upsample (nearest) + conv 3 × 3 + BN + ReLU → 64 × 64 tanh ; discriminateur à convolutions stride 2 avec spectral norm, somme spatiale, sortie linéaire + projection de classe ; perte hinge ; Adam lr 2e-4 (G et D), betas (0 ; 0,9), 1 pas de D par pas de G, batch 64 ; EMA du générateur (0,999) ; poids d'échantillonnage ∝ 1/√(effectif), flips ; budget fixe 150 epochs de 7 007 images ; **FID du générateur EMA toutes les 10 epochs** (2 000 images réparties comme les classes de la validation, référence = 1 003 images réelles de validation, jamais le test), **meilleur checkpoint = FID minimale** ; une graine ; bf16 en local.
- **Mise au point avant le run** : FID trop lente (`scipy.linalg.sqrtm` en dimension 2048 : 62 s) → calcul par valeurs propres symétriques (5,8 s, même valeur, test unitaire contre `sqrtm`) ; pic de VRAM de la FID 2,5 Go → lots de 32 et libération du cache après chaque FID. Poids Inception de référence : `pt_inception-2015-12-05` (torch-fidelity, ≈ 92 Mo).
- **Lancement** : 2026-12-16 22:19, en local (`runs/20261216-221903_cgan_s0`, log `runs/cgan_train.log`), en parallèle de la baseline v4 jusqu'à 22:29 (≈ 36 s / epoch), puis seul (≈ 11 s / epoch, FID ≈ 15 s).
- **Contrôle de la FID** (script hors dépôt) : 2 000 images réelles du train contre la référence de validation → FID **19,5** ; 2 000 images de bruit uniforme → FID **490**. La mesure est saine.
- **Incident : effondrement de mode (mode collapse)**. FID 436 à l'epoch 10, 462 à l'epoch 20 (≈ niveau du bruit). Sur le checkpoint de l'epoch 34 : **les 8 images d'une même classe sont identiques** (le générateur ignore z), pour G comme pour G-EMA ; FID sur 1 050 images : G 337, G-EMA 373. Les classes restent distinctes (couleur, forme). Discriminateur faible : `d_loss` ≈ 1,77-1,92 (2 = hasard pour la hinge), `d_real` ≈ 0, `d_fake` ≈ −0,3.
- **Cause probable** : discriminateur trop faible face au générateur (1 seul pas de D par pas de G, même learning rate ; la projection SNGAN d'origine utilise 5 pas de D, BigGAN un lr de D 4 × plus grand), ce qui laisse G converger vers une image par classe. Le code d'entraînement a été relu (z retiré à chaque pas, perte hinge, EMA) : pas de bug trouvé.
- **Décision** : conformément au plan réduit (pas de réglage d'hyperparamètres, pas de relance sans accord), le run va au bout des 150 epochs ; meilleur checkpoint gardé (FID minimale). Options à proposer à l'utilisateur : (1) `n_dis: 2` ou `lr_d: 4e-4, lr_g: 1e-4` (TTUR) ; (2) en plus, `ema` démarré après quelques epochs ; (3) relance sur Kaggle (≈ 30 min) si le compte est vérifié.
- **Résultats** (fin à 23:00, `results/tables/cgan_fid_curve.csv`) : FID aux epochs 10 → 150 : 436, 462, 445, 367, 389, 294, 305, 277, 254, 277, 273, 313, **251** (epoch 130, meilleur checkpoint `best.pt`), 290, 316. La FID baisse lentement mais reste très loin du réel (19,5). Les pertes restent plates (`d_loss` 1,71-1,81) : pas de divergence.
- **Grilles** (`results/samples/cgan/samples_per_class.png`, `interpolation.png` ; `results/figures/cgan_fid.png`, `cgan_losses.png`) : l'**effondrement persiste jusqu'au bout**. Une seule image par classe, plus texturée que le CVAE (motifs de peau, pigment), mais aucune diversité. En l'état, le cGAN est inutilisable pour l'augmentation de la phase 6 (100 copies d'une même image par classe rare).
- **Archives** : `runs/old_cgan_collapse/` (run `20261216-221903_cgan_s0` avec `best.pt` et `last.pt`, log `cgan_train.log`, copies des grilles, courbes et CSV dans `results_run1/`) ; sorties aussi dans le commit `a277740`.

### Diagnostic : bug d'échantillonnage ou vrai effondrement ? (2026-12-16, 23:05)

Demande de l'utilisateur : éliminer une cause plus simple avant de relancer. Script `runs/old_cgan_collapse/diagnostic_cgan_diag.py`, sur CPU, checkpoint `best.pt` (epoch 130), classe 3 (dermatofibroma), 8 vecteurs z différents.
- **Code d'échantillonnage** (grilles, FID, interpolation) : un seul `torch.Generator` initialisé par appel, puis `randn(n, z_dim)` → n vecteurs z distincts (distance moyenne entre z : 16,5) ; pas de graine refixée par image, pas de z répété. Grilles : graine `sample_seed + c` ; FID : graine `10000 + c`. **Pas de bug.**
- **Écart-type des pixels (0-255) entre les 8 images** (réel, 8 images de la classe 3 : **26,8**) :

| | eval() | train(), batch des 8 images | train(), batch de 64 mélangé (comme à l'entraînement) |
|---|---|---|---|
| G brut | 0,68 | 6,87 | 0,63 |
| G EMA | 0,99 | 6,52 | 1,55 |

  En mode train avec un batch de 8 images de la même classe, la BatchNorm renormalise des différences minuscules et les amplifie (6,9, toujours 4 fois moins que le réel) ; avec un batch réaliste, la diversité est quasi nulle dans les deux modes. **Ce n'est pas un problème de BatchNorm.** Remarque secondaire : G brut en eval() a une luminosité décalée (moyenne 221 contre 162 pour le réel, statistiques courantes de la BN) ; sans effet sur les résultats, car la FID et les grilles utilisent G EMA (moyenne 170).
- **Sensibilité à z** (Jacobien de G(z), mode eval) : ‖∂G/∂z‖_F = 85 (G brut) et 149 (G EMA) sur 12 288 pixels et 128 dimensions, soit ≈ 1 niveau de gris par unité de z. Changer z modifie un pixel de **1,0** en moyenne ; changer la classe (3 → 6) le modifie de **123** (G brut) et **19** (G EMA). Les poids de la première couche sur z ne sont pas nuls (norme 31,6 contre 49,9 sur l'embedding) : c'est le réseau en aval qui écrase l'effet de z.
- **Conclusion : vrai effondrement de mode** ; G ignore z et produit une image par classe.

### Décision (utilisateur)

Relance **unique** avec deux correctifs combinés (pas le temps de les tester séparément) : `n_dis: 2` et TTUR (lr de D = 4e-4, lr de G = 1e-4 ; Adam β = (0 ; 0,9) inchangé) ; tout le reste identique (150 epochs, FID toutes les 10 epochs, meilleur checkpoint sur la FID). Suivi de la **diversité intra-classe** à chaque évaluation : écart-type des pixels entre 16 images EMA d'une même classe (moyenne et minimum sur les classes, colonnes `diversity` et `diversity_min` de `log.csv` et `cgan_fid_curve.csv`, figure `cgan_diversity.png`). **Règle d'arrêt** : si la diversité moyenne est < 5 à l'epoch 40 (réel, validation, 16 images par classe : 18,4 à 39,8 ; run 1 ≈ 1), le run s'arrête et on documente. Lancement en file d'attente **après** la baseline v4 (pas en parallèle : la VRAM dépasse 3,5 Go pendant la FID). **Si ce run échoue aussi, le cGAN est abandonné** : le CVAE devient le modèle principal de la phase 6 et l'échec du cGAN (deux runs, diagnostic, correctifs) devient un résultat du rapport ; pas de troisième essai.

Vérifications avant lancement : tests `test_different_z_give_different_images` et `test_intra_class_diversity_zero_for_identical_images` (suite cGAN : 9 passés) ; essai sur CPU (`--subset 200`, config temporaire avec l'arrêt à l'epoch 1) : colonnes de diversité écrites, arrêt déclenché, sorties produites.

## 2026-12-16 — cGAN (phase 4), run 2 : n_dis 2 + TTUR

- **Protocole** : `configs/cgan.yaml` (n_dis 2, lr_g 1e-4, lr_d 4e-4, le reste comme le run 1), suivi de la diversité et règle d'arrêt ci-dessus ; une graine (0) ; en local (RTX A500).
- **Lancement** : 2026-12-17 01:11, juste après la baseline v4 (`runs/20261217-011158_cgan_s0`, log `runs/cgan_train.log`) ; terminé à 01:55 (150 epochs, 15 s par epoch, 29 s avec la FID ; pic de VRAM 0,64 Go).
- **Résultats** (`results/tables/cgan_fid_curve.csv`, figures `cgan_fid.png`, `cgan_diversity.png`, `cgan_losses.png`) :

  | Epoch | 10 | 20 | 30 | 40 | 50 | 60 | 70 | 80 | 90 | 100 | 110 | 120 | **130** | 140 | 150 |
  |---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
  | FID | 380 | 347 | 292 | 177 | 144 | 121 | 112 | 142 | 132 | 101 | 104 | 119 | **90,8** | 105 | 102 |
  | Diversité moy. | 7,8 | 18,0 | 11,9 | 12,2 | 16,3 | 15,2 | 16,9 | 16,9 | 18,8 | 17,1 | 19,8 | 28,0 | 21,2 | 17,5 | 26,1 |
  | Diversité min. | 6,4 | 13,3 | 9,4 | 9,9 | 10,3 | 9,3 | 12,7 | 13,2 | 12,0 | 11,2 | 16,0 | 17,1 | 16,4 | 12,8 | 21,4 |

  - **Meilleure FID 90,8 (epoch 130)**, contre 251 au run 1 (contrôle : réel 19,5, bruit 490). Checkpoint retenu : `best.pt` (epoch 130, EMA).
  - **Pas d'effondrement de mode** : diversité intra-classe de 12 à 28 dès l'epoch 20 (réel : 18,4 à 39,8, run 1 ≈ 1) ; la règle d'arrêt (< 5 à l'epoch 40) ne s'est pas déclenchée (12,2).
  - Entraînement stable : `d_loss` ≈ 1,55-1,61 en fin de run, sans divergence ; la FID oscille de ±15 entre évaluations à partir de l'epoch 100 (une seule graine, échantillons de FID fixes).
  - **Inspection visuelle** (`results/samples/cgan/samples_per_class.png`, epoch 130) : images variées et plausibles, classe reconnaissable (nævus bruns/rouges, mélanomes bruns étendus, lésions vasculaires rouge-violet) ; quelques quasi-doublons (nævus colonnes 6-7, carcinome basocellulaire colonnes 2-3) ; les classes rares (dermatofibroma surtout) sont les moins nettes.
- **Conclusion** : relance réussie, le cGAN est conservé pour la phase 6 avec le CVAE. Les deux correctifs ayant été combinés, on ne sait pas lequel (n_dis 2 ou TTUR) a résolu l'effondrement : à écrire dans les limites du rapport.

---

## 2026-12-17 — Kaggle : vérification réussie, bloc `test`

- **Compte vérifié** par téléphone (matin du 2026-12-17) ; authentification par jeton OK (`kaggle kernels list --mine`).
- **« T4 x2 »** : sélectionnable par la CLI, `kaggle kernels push --accelerator NvidiaTeslaT4` (déjà la valeur de `configs/kaggle.yaml`) ; rien à choisir sur le site.
- **Arrêt automatique** : le notebook est un run non interactif d'une seule cellule ; la session s'arrête à la fin (pas de quota consommé ensuite).
- **Incident** : premier push en échec, la sortie de la CLI `kaggle` (UTF-8) était décodée en cp1252 par `subprocess` sous Windows (`UnicodeDecodeError`). Correction : `encoding="utf-8", errors="replace"` dans les trois scripts (commit `ed88b21`).
- **Bloc `test`** lancé à 08:45 (code publié : 73 fichiers, 7,4 Mo, dataset privé `omarbourezgui/projetimagemed-code`) : (b) `--subset 500 --epochs 1` sur GPU 0, cGAN `--subset 500 --epochs 1` sur GPU 1 ; https://www.kaggle.com/code/omarbourezgui/projetimagemed-test ; terminé (COMPLETE) à 08:51, environ 6 min avec l'installation.
- **Résultat du bloc `test` : réussi de bout en bout** (push, exécution, fetch, import). Deux Tesla T4 visibles (`nvidia-smi`), un job par GPU en parallèle, sans erreur. (b) sur GPU 0 : 7 s par epoch sur le sous-ensemble, pic VRAM 1,77 Go. cGAN sur GPU 1 : FID 372,6 et diversité 10,1 après 1 epoch, pic 1,04 Go, colonne `hardware` = Tesla T4. Runs importés : `runs/20261217-084946_baseline_b_s0`, `runs/20261217-084946_cgan_s0` (essais, à ne pas exploiter). Les essais `--subset` n'écrivent rien dans `results/tables/`.
- **Défaut de l'import** : `import_kaggle_results.py` recopie aussi les CSV de `results/` déjà présents dans le code publié. Contenu identique, mais fins de ligne changées : `git checkout -- results/tables/archive/` après l'import. À surveiller pour `aug200` (vérifier `git diff` après chaque import).
- **Expérience demandée ensuite (non lancée)** : bloc `aug200` sur T4 — (b) × 3, AUG-200 CVAE × 3, AUG-200 cGAN × 3, protocole figé, comparée à son propre (b) sur T4, et (b) local contre (b) T4 pour la reproductibilité. En attente : le code de la phase 6 (génération des images synthétiques sans bandeau, train augmenté) n'existe pas encore.

---

## 2026-12-17 — Phase 6 (utilité pour le classifieur) sur Kaggle T4

- **Décision (utilisateur)** : toute la phase 6 tourne sur Kaggle (T4 x2), **y compris la référence (b)**, pour que toutes les comparaisons se fassent sur le même matériel. La baseline v4 locale (RTX A500) sert de contrôle de reproductibilité (b) local contre (b) T4. Le GPU local est réservé aux phases 5 et 7.
- **Images synthétiques** (`src/generate.py`, `configs/generate.yaml`, générées une fois en local à 08:58) : CVAE `runs/20261216-195650_cvae_s0/best.pt`, cGAN `runs/20261217-011158_cgan_s0/best.pt` (G EMA). `data/synthetic/<modèle>/rare.npz` : 2 × l'effectif réel des classes rares (dermatofibroma 160, vascular 198), graine 100000 + classe ; `tstr.npz` : effectifs du train réel (7 007), graine 200000 + classe. **Pas de bandeau** dans ces fichiers (test `tests/test_phase6.py` avec témoin positif). Envoyées sur Kaggle dans `code.zip` (131 Mo).
- **Protocole** : recette exacte de (b) v4 (mêmes augmentations, 80 epochs de 7 007 images tirées, cosinus, checkpoint final). AUG-x = train réel + x × effectif réel de chaque classe rare en synthétique (AUG-100 : les premières images de `rare.npz`, AUG-200 : toutes). **Sur-échantillonnage** : appliqué à la classe entière (réel + synthétique), chaque classe rare reste tirée en moyenne 228 fois par epoch comme dans (b) ; le synthétique remplace donc une partie des répétitions d'images réelles (même nombre de mises à jour, même fréquence des rares ; seul le contenu change). TSTR : train = `tstr.npz` seul (même recette, y compris le sur-échantillonnage), test réel. Validation et test 100 % réels. Résultats dans `results/tables/utility.csv` (colonnes `hardware`, `generator`, `n_synthetic`), pas dans `baseline.csv`.
- **Blocs** (`configs/kaggle.yaml`) : `phase6_core` ((b), AUG-100 CVAE, AUG-100 cGAN × graines 0-2), `phase6_extra` (graines 3-4 des mêmes + TSTR CVAE et cGAN graine 0), `aug200` (AUG-200 CVAE et cGAN × graines 0-2). Kaggle limite à **2 sessions GPU batch simultanées** (« Maximum batch GPU session count of 2 reached ») : core et extra lancés vers 09:10, aug200 dès qu'une place se libère. Sorties : CSV, logs, `test_predictions.npz` (bootstrap apparié), sans checkpoints du classifieur.
- Commit du code : `d133fdb`.

## 2026-12-17 — Phase 5 : qualité des images générées (local, RTX A500)

- **Protocole** (`configs/eval.yaml`, `src/eval/gen_quality.py`) : référence = **test réel** (2 005 images, jamais vues par les générateurs). Global : images générées dans les proportions de classes du test, FID, KID (100 sous-ensembles), précision / rappel génératifs (k = 3, Inception 2048). Par classe : 1 000 images générées, KID (FID indicative, `fid_warning`), précision / rappel sur des échantillons de même taille que le réel. Taux de bonne classe : classifieur (b) v4 graine 0, checkpoint final (`runs/20261216-215452_baseline_b_s0/last.pt`), témoin = test réel. Témoin « réel train » : images du train à la place des générées. Graine 300000 + classe. Durée ≈ 6 min.
- **Incident corrigé** : la première version calculait précision / rappel par classe avec 1 000 images générées contre 23 à 1 341 réelles. Les rayons des k-NN n'étaient pas comparables, d'où un rappel toujours nul. Correction : même taille des deux côtés. Les métriques globales n'ont pas changé.
- **Résultats** (`results/tables/generation_quality.csv`, figure `results/figures/generation_quality_per_class.png`, grille `results/samples/real_cvae_cgan.png`, notebook `04_generation.ipynb`) :

  | | FID | KID | Précision | Rappel |
  |---|---|---|---|---|
  | Réel (train, témoin) | 13,2 | 0,000 | 0,777 | 0,783 |
  | cGAN | 89,4 | 0,036 | 0,806 | 0,018 |
  | CVAE | 235,5 | 0,247 | 0,079 | 0,000 |

  Taux de bonne classe (test réel / CVAE / cGAN) : actinic 0,53 / 0,00 / 0,77 ; basal 0,70 / 0,00 / 0,41 ; benign ker. 0,56 / 0,00 / 0,65 ; **dermatofibroma 0,48 / 0,23 / 0,55** ; melanoma 0,54 / 0,00 / 0,25 ; nevi 0,93 / 0,985 / 0,999 ; **vascular 0,79 / 0,40 / 0,87**.
- **Lecture** : le cGAN produit des images fidèles (précision au niveau du réel) mais peu variées dans l'espace Inception (rappel 0,02), soit un effondrement partiel des modes. Il est souvent plus « reconnaissable » que le réel, ce qui ne l'empêche pas de manquer le mélanome. Le CVAE est flou et hors variété ; sa classe n'est reconnue que pour les nævus et, en partie, pour les classes rouges et violettes (vascular).
- Commit : `b995e55`.

## 2026-12-17 — Phase 7 : mémorisation (local)

- **Protocole** : `configs/memorization.yaml`, `src/eval/memorization.py`. Plus proche voisin dans le train en RMSE pixel (tout le train), puis en LPIPS AlexNet parmi les 20 plus proches en L2. Requêtes : test réel (référence) ; par modèle, `rare.npz` en entier + 150 images par classe de `tstr.npz` (1 287). Seuil de « très proche » : 1er centile test réel → train.
- **Résultats** : LPIPS médiane test 0,099 / CVAE 0,237 / cGAN 0,094 ; minimum 0,0001 / 0,081 / 0,041 ; part sous le seuil 0,013 : 1 % / 0 % / 0 %. Il n'y a **pas de copie**. Les quasi-doublons test ↔ train viennent du jeu de données (HAM10000 : plusieurs photos d'une même lésion).
- **Point d'attention, examiné avant de continuer** : dans les 10 paires les plus proches du cGAN, une même image vascular du train revient plusieurs fois. La concentration a été mesurée (`memorization_concentration.csv`) : dermatofibroma 240 images → 28 voisins distincts (top 5 = 45 %), vascular 297 → 31 (54 %), contre 22 % et 21 % pour le test réel ; voisin de la même classe dans 10 % et 34 % des cas. Conclusion : concentration des modes (rappel génératif 0,02), pas une reproduction des images rares du train. Le critère « copie du train » n'est pas atteint ; décision : continuer et présenter ce point dans le rapport.
- Conclusion écrite : `results/figures/memorization/CONCLUSION.md`. Commit `76804e3`.

## 2026-12-17 — Phase 6 : résultats core + extra, biais de dilution et contrôle additif

- **Blocs récupérés** : `phase6_extra` (fin 10:38) et `phase6_core` (fin 10:50), 17 runs, aucune erreur ; ≈ 20 min par run sur T4 (14-15 s par epoch, pic de VRAM 1,77 Go). Commits `1d2090a` et `07326d8`.
- **Résultats** (`results/tables/utility_summary.csv`, `utility_vs_b.csv`, 5 graines, T4) : rappel des classes rares (b) **0,749 ± 0,053** ; AUG-100 CVAE 0,638 ± 0,065 ; AUG-100 cGAN 0,643 ± 0,020 ; TSTR (1 graine) cGAN 0,544, CVAE 0,367. Différences avec (b), bootstrap apparié 2 000 tirages : CVAE −0,111 [−0,176 ; −0,049], cGAN −0,106 [−0,178 ; −0,035]. La baisse vient surtout de dermatofibroma (0,643 → 0,435 / 0,487). Reproductibilité : (b) T4 − (b) local (graines 0-2) = +0,040 [−0,021 ; +0,107].
- **Biais détecté** : avec le sur-échantillonnage appliqué à la classe entière, chaque classe rare reste tirée ≈ 219 fois par epoch. En AUG-100, la moitié de ces tirages sont synthétiques, et chaque image rare **réelle** est donc vue 2 fois moins souvent que dans (b). La baisse peut venir de la qualité du synthétique, de la dilution du réel, ou des deux.
- **Décision (utilisateur)** : contrôle immédiat, bloc `control_additive` (lancé à 11:10, fin estimée ≈ 12:55) :
  - **AUG-100 additif** (`--variant aug100add`), CVAE et cGAN × graines 0, 1, 2 : chaque image rare réelle garde exactement sa probabilité de tirage de (b), et les images synthétiques (mêmes fichiers que AUG-100) reçoivent la même probabilité par image ; les autres classes se partagent le reste du budget, dans les proportions de (b) (`src/data/loaders.py::anchored_oversampling_weights`).
  - **(b) rares × 2** (`--variant b_rare2x`, expérience `baseline_b_rare2x`) × graines 0, 1, 2 : référence de l'additif, avec des images rares réelles tirées 2 fois plus souvent que dans (b).
  - Même protocole figé (80 epochs de 7 007 images, checkpoint final), colonne `hardware`, résultats dans `utility.csv`.
- **Vérification des fréquences avant le lancement** (`python -m src.eval.sampling_check`, 1 epoch de 7 007 tirages avec le vrai sampler, `results/tables/sampling_check.csv`). Tirages attendus par epoch :

  | Variante | Réelles classe 3 / 6 (par image 3 / 6) | Synthétiques classe 3 / 6 | Autres classes |
  |---|---|---|---|
  | (b) | 219,3 / 219,3 (2,74 / 2,22) | 0 / 0 | 6 568,3 |
  | AUG-100 (dilution) | 109,7 / 109,7 (1,37 / 1,11) | 109,7 / 109,7 | 6 568,3 |
  | **AUG-100 additif** | **219,3 / 219,3 (2,74 / 2,22)** = (b) | 219,3 / 219,3 | 6 129,7 |
  | **(b) rares × 2** | **438,7 / 438,7 (5,48 / 4,43)** = 2 × (b) | 0 / 0 | 6 129,7 |

  Les tirages observés sur une epoch concordent, aux fluctuations près (par exemple additif : 228 / 222 réelles, 214 / 239 synthétiques). Total des rares et des autres classes : identique entre l'additif et sa référence. Test `test_anchored_weights_keep_real_rare_probability_of_b`. Commit `5768c8d`.
- **Analyse prévue** : comparaison principale de l'effet du synthétique = AUG-100 additif contre (b) rares × 2 ; AUG-100 contre (b) = « effet en pratique, avec dilution du réel ». **AUG-200** (bloc en cours) utilise la variante avec dilution : 1/3 seulement des tirages des classes rares sont réels (≈ 73 par epoch, 0,91 par image dermatofibroma contre 2,74 dans (b)).

## 2026-12-17 — Phase 6 : bloc aug200 (T4)

- Lancé ≈ 10:40, terminé à 11:42, 6 runs sans erreur ; récupéré et analysé (commit `b84415e`). Variante **avec dilution** : 2 × l'effectif réel de chaque classe rare en synthétique, tirages des rares fixes (≈ 219 par classe et par epoch), dont seulement 1/3 sont réels (≈ 73, soit 0,91 par image dermatofibroma contre 2,74 dans (b)).
- **Résultats** (3 graines, comparés au (b) T4 à 5 graines) : rappel des rares AUG-200 CVAE **0,672 ± 0,018** (dermatofibroma 0,493, vascular 0,851), cGAN **0,654 ± 0,069** (0,493 / 0,816) ; différence avec (b) : CVAE −0,078 [−0,165 ; +0,011], cGAN −0,095 [−0,173 ; −0,011] ; macro-F1 −0,031 pour les deux.
- **Lecture provisoire** : AUG-200 reste sous (b), mais pas plus bas qu'AUG-100 (0,638 / 0,643), alors que la part de réel y est plus faible (1/3 contre 1/2). La dilution seule n'explique donc pas une baisse proportionnelle ; le contrôle additif tranchera. Par graine : cGAN 0,575 / 0,692 / 0,696, CVAE 0,657 / 0,666 / 0,692.

## 2026-12-17 — Phase 6 : résultats du contrôle additif (T4)

- Bloc `control_additive` : lancé à 11:10, terminé à 12:52, 9 runs sans erreur (≈ 20 min par run). Commit des résultats `b4699ff`.
- **Résultats** (3 graines, rappel moyen des rares ; dermatofibroma / vascular) : (b) rares × 2 **0,727 ± 0,015** (0,580 / 0,874) ; AUG-100 additif CVAE **0,678 ± 0,065** (0,551 / 0,805) ; AUG-100 additif cGAN **0,696 ± 0,065** (0,565 / 0,828). Par graine : (b) × 2 0,735 / 0,709 / 0,735 ; additif CVAE 0,606 / 0,731 / 0,696 ; additif cGAN 0,631 / 0,762 / 0,696.
- **Comparaison principale** (bootstrap apparié, 2 000 tirages) : additif CVAE − (b) × 2 = −0,049 [−0,121 ; +0,019] ; additif cGAN − (b) × 2 = −0,030 [−0,096 ; +0,037] ; dermatofibroma −0,029 et −0,014 ; macro-F1 −0,012 et −0,007. **Aucun gain, écarts non significatifs.** (b) × 2 − (b) = −0,023 [−0,084 ; +0,039] : sur-échantillonner davantage le réel n'aide pas.
- **Conclusion** : l'essentiel de la baisse d'AUG-100 (−0,11) vient de la dilution des images rares réelles (≈ 0,05-0,07 récupérés quand elles retrouvent leur fréquence de (b)) ; les images synthétiques sont au mieux neutres. Cohérent avec la phase 5 (rappel génératif 0,02, CVAE classé en nævus) et la phase 7 (peu de variantes du cGAN, voisins surtout d'autres classes). Limite : 3 graines, IC ≈ ± 0,07.
- Analyse finale : `src/eval/utility.py`, `notebooks/05_utilite.ipynb`, figure `results/figures/utility_rare_recall.png`, rapport section 5.

## 2026-12-17 — Corrections finales : référence, (b) rares × 2, quasi-doublons test → train

- **Référence de la phase 6** : (b) T4, 5 graines (rappel des rares 0,749 ± 0,053). (b) local (phase 2, RTX A500, 3 graines, 0,731 ± 0,085) sert uniquement de vérification de reproductibilité entre GPU (+0,040 [−0,021 ; +0,107]). Précisé dans le rapport, le README, la MODEL_CARD et le notebook 05.
- **(b) rares × 2 contre (b)** (bootstrap apparié, 2 000 tirages) : −0,023 [−0,084 ; +0,039] (3 graines contre 5) ; sur les graines communes 0-2 : −0,045 [−0,115 ; +0,028] (ligne ajoutée dans `utility_vs_b.csv`). Formulation retenue : « pas de gain mesurable » (un gain > +0,04 est exclu, une petite perte non), à la place de « les voir plus souvent n'aide pas ».
- **Quasi-doublons test → train, traités comme limite importante** (`src/eval/near_duplicates.py`, `configs/memorization.yaml` clé `near_duplicates`) :
  - Comptage (plus proche voisin LPIPS du train pour chaque image du test) : < 0,01 : 14 images ; **< 0,025 : 29 (1,4 %)**, dont 24 nævus et 0 rare ; < 0,05 : 134 (6,7 %) ; < 0,08 : 663 (33 %), dont 11 des 52 images rares.
  - **Annotation visuelle** (12 paires tirées au hasard par tranche, `results/tables/near_duplicates_visual_annotation.csv`) : même lésion certaine dans 100 % des paires sous 0,04, 5/12 (+ 6 probables) dans [0,04 ; 0,06[, 1/12 (+ 8) dans [0,06 ; 0,08[, puis rare au-delà. Extrapolation : **11 % (certain) à 46 % (certain ou probable) du test** a sa lésion dans le train. Ordre de grandeur cohérent avec HAM10000 (plusieurs images par lésion), avec une estimation grossière (12 paires par tranche). Seuils retenus : 0,025 (même photo ou presque) et 0,08 (même lésion probable).
  - **Effet sur les scores** (`near_duplicates_impact.csv`) : (b) sans les images du test sous 0,08 → exactitude 0,816 → 0,761, rappel des rares 0,749 → 0,695, macro-F1 0,693 → 0,665 ; sur ces 663 images seules, exactitude 0,929. **Scores absolus optimistes.** Sous 0,025, aucun changement notable (29 images, aucune rare).
  - **Effet sur les comparaisons** : faible. Sans les images sous 0,08 : AUG-100 contre (b) −0,097 / −0,091 (au lieu de −0,111 / −0,106), additif contre (b) × 2 −0,035 / −0,028 (au lieu de −0,049 / −0,030), (b) × 2 contre (b) −0,026. **Conclusions inchangées.**
  - **Phase 7 nuancée** : le seuil « 1er centile test → train » (LPIPS 0,013) se trouve dans la zone « même photo » ; il n'exclut qu'une copie quasi exacte. Distributions complètes : `results/figures/memorization/ecdf_distances.png`. Sous 0,08 (zone « autre photo de la même lésion » pour les paires réelles) : cGAN 24 % (rares 26 %), test réel 33 % (rares 21 %), CVAE 0 % (`near_duplicates_shares.csv`). Conclusion révisée : pas de copie quasi exacte, mais une reproduction partielle de lésions du train par le cGAN n'est pas exclue pour environ un quart de ses images.
  - Mis à jour : rapport (sections 2, 6, 8, 9), DATASHEET, MODEL_CARD, README, `CONCLUSION.md` de la phase 7, notebook 05.
