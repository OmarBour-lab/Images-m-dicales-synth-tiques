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
- **Résultats** : *à compléter à la fin des runs* (`results/tables/baseline.csv`, log `runs/baseline_v4_series.log`).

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
- **Lancement** : en file d'attente depuis 23:15 (log `runs/cgan_train.log`), démarre à la fin de la baseline v4 (≈ 01:05) ; durée estimée ≈ 1 h (≈ 15 min s'il est arrêté à l'epoch 40).
- **Résultats** : *à compléter*.
