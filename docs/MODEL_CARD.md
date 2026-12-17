# Fiche des modèles (model card)

Projet pédagogique : génération d'images de dermoscopie **SYNTHÉTIQUES** conditionnées par la classe, et mesure de leur utilité pour un classifieur. **Aucun usage clinique.**

## Modèles

| Modèle | Rôle | Architecture | Checkpoint retenu | Entraînement |
|---|---|---|---|---|
| CVAE | générateur | encodeur / décodeur convolutifs (ConvTranspose), one-hot de classe, latent 128, perte reconstruction + β·KL (β 0 → 1 sur 20 epochs) | `runs/20261216-195650_cvae_s0/best.pt` (epoch 99, perte val 51,9) | RTX A500, bf16, 100 epochs, 1 graine |
| cGAN | générateur | cDCGAN : G upsample + conv 3 × 3, BN, embedding de classe ; D spectral norm + projection ; hinge, n_dis 2, TTUR 1e-4 / 4e-4, EMA 0,999 | `runs/20261217-011158_cgan_s0/best.pt` (G EMA, epoch 130, FID val 90,8) | RTX A500, bf16, 150 epochs, 1 graine |
| Classifieur | évaluation | ResNet-18 64 × 64 (conv1 3 × 3 stride 1, sans maxpool), sans pré-entraînement | checkpoint final de chaque run | 80 epochs de 7 007 images, protocole figé |

Configs : `configs/cvae.yaml`, `configs/cgan.yaml`, `configs/classifier.yaml`. Génération reproductible : `src/generate.py` (graine par classe).

## Données

DermaMNIST (MedMNIST+, 64 × 64), dérivé de HAM10000, licence **CC BY-NC 4.0** ; découpage officiel train / val / test (7 007 / 1 003 / 2 005). Sept classes très déséquilibrées : nævus 67 % du train, dermatofibroma 80 images, lésions vasculaires 99. Détails : `data/DATASHEET.md`.

## Usage prévu

- Prévu : enseignement et recherche méthodologique sur la génération conditionnelle, l'augmentation de données et les risques de mémorisation ; démonstration (`demo/app.py`) avec bandeau « SYNTHÉTIQUE » et avertissement.
- **Hors périmètre** : diagnostic, dépistage, aide à la décision médicale, entraînement de systèmes cliniques, création d'images présentées comme réelles.

## Performances (chiffres des CSV du dépôt)

- Qualité (`results/tables/generation_quality.csv`, référence = test réel) : cGAN FID 89,4, KID 0,036, précision 0,81, rappel 0,02 ; CVAE FID 235,5, KID 0,247, précision 0,08, rappel 0 ; témoin réel FID 13,2.
- Classe reconnue par le classifieur (b) : cGAN dermatofibroma 0,55, vascular 0,87, mélanome 0,25 ; CVAE nævus 0,985, presque 0 ailleurs sauf vascular 0,40 et dermatofibroma 0,23.
- Mémorisation (`results/figures/memorization/CONCLUSION.md`) : pas de copie détectée, mais une forte concentration des modes du cGAN sur les classes rares.
- Utilité pour le classifieur (`results/tables/utility_summary.csv`, `utility_vs_b.csv`, `notebooks/05_utilite.ipynb`) : **aucun gain** sur les classes rares. AUG-100 avec dilution du réel : −0,11 de rappel des rares contre (b) ; AUG-100 additif contre (b) rares × 2 : −0,049 (CVAE) et −0,030 (cGAN), non significatifs. Référence : (b) T4, 5 graines (0,749 ± 0,053) ; (b) local (0,731 ± 0,085) ne sert qu'à vérifier la reproductibilité entre GPU.

## Limites et biais

- **Résolution 64 × 64** : textures et structures dermoscopiques fines perdues.
- **Une seule graine par générateur** ; deux correctifs du cGAN combinés (n_dis 2 + TTUR), effet de chacun inconnu ; pas de réglage d'hyperparamètres.
- **CVAE flou** et léger damier (ConvTranspose), non corrigé ; ses images sont hors de la variété réelle.
- **cGAN peu divers** (rappel génératif 0,02, quelques modes par classe rare) : il amplifie les motifs fréquents du train.
- **Biais des données** : HAM10000 vient surtout de patients à peau claire (Europe, Australie) ; les teints foncés sont très peu représentés, et les modèles ne doivent pas être considérés comme valides pour eux. Classes rares avec 80 et 99 images : tout ce qui est appris sur elles est fragile ; le test n'en contient que 23 et 29, d'où des IC larges.
- **Quasi-doublons test → train (limite importante)** : HAM10000 contient plusieurs photos d'une même lésion et MedMNIST découpe au niveau de l'image. 1,4 % du test est presque la même photo qu'une image du train, et 11 à 46 % du test (estimation par annotation visuelle) a sa lésion dans le train. **Les scores absolus sont optimistes** (classifieur (b) sans les images du test sous LPIPS 0,08 : rappel des rares 0,749 → 0,695, exactitude 0,816 → 0,761) ; **les comparaisons restent valables** (même découpage pour toutes les conditions, écarts peu changés). Détails : `data/DATASHEET.md`, `results/tables/near_duplicates_impact.csv`.
- **Mémorisation** : pas de copie quasi exacte, mais le seuil du 1er centile test → train est fixé par ces quasi-doublons et reste peu strict ; environ un quart des images du cGAN sont aussi proches du train que deux photos d'une même lésion. Une reproduction partielle de lésions du train n'est pas exclue.
- Évaluation par features Inception (ImageNet) : pas conçues pour la dermoscopie.
