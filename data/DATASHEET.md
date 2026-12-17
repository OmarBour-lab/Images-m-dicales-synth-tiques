# Fiche des données — DermaMNIST (MedMNIST+), 64 × 64

## Source
- **DermaMNIST**, issu de MedMNIST v2 / MedMNIST+ : images de dermoscopie de lésions cutanées pigmentées.
- Images d'origine : **HAM10000** (10 015 images, 600 × 450, multi-sources), redimensionnées par MedMNIST. La version MedMNIST+ propose 28, 64, 128 et 224 pixels ; ce projet utilise **64 × 64** (fichier `dermamnist_64.npz`, 100 Mo).
- Téléchargement : `.venv\Scripts\python data/download.py` (paquet `medmnist` 3.0.2), vers `data/raw/` (ignoré par Git).

## Licence
- **CC BY-NC 4.0** (attribution, pas d'usage commercial), d'après les métadonnées du paquet `medmnist` (`medmnist.INFO["dermamnist"]["license"]`). Les autres jeux MedMNIST sont sous CC BY 4.0 ; DermaMNIST fait exception.
- Usage dans ce projet : pédagogique et de recherche, non commercial, pas d'usage clinique.

## Citations
- Yang, J., Shi, R., Wei, D., Liu, Z., Zhao, L., Ke, B., Pfister, H., Ni, B. *MedMNIST v2 — A large-scale lightweight benchmark for 2D and 3D biomedical image classification.* Scientific Data, 2023.
- Yang, J., Shi, R., Ni, B. *MedMNIST Classification Decathlon: A Lightweight AutoML Benchmark for Medical Image Analysis.* IEEE ISBI, 2021.
- Tschandl, P., Rosendahl, C., Kittler, H. *The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions.* Scientific Data, 2018.

## Contenu
- Tâche : classification multi-classe, 7 classes, images RVB 64 × 64 (uint8).
- Découpage **officiel** MedMNIST (ratio 7:1:2), jamais modifié : train 7 007, val 1 003, test 2 005.

## Effectifs par classe
Source : `results/tables/class_counts.csv` (produit par `python -m src.data.dermamnist`).

| id | Classe | Train | Val | Test | Part du train | Groupe |
|---|---|---|---|---|---|---|
| 0 | actinic keratoses and intraepithelial carcinoma | 228 | 33 | 66 | 3,25 % | intermédiaire |
| 1 | basal cell carcinoma | 359 | 52 | 103 | 5,12 % | courante |
| 2 | benign keratosis-like lesions | 769 | 110 | 220 | 10,97 % | courante |
| 3 | dermatofibroma | 80 | 12 | 23 | 1,14 % | **rare** |
| 4 | melanoma | 779 | 111 | 223 | 11,12 % | courante |
| 5 | melanocytic nevi | 4 693 | 671 | 1 341 | 66,98 % | courante |
| 6 | vascular lesions | 99 | 14 | 29 | 1,41 % | **rare** |

## Déséquilibre
- Très fort : `melanocytic nevi` représente 67 % du train ; rapport classe majoritaire / minoritaire = **58,7** (4 693 / 80).
- Groupes calculés automatiquement à partir de la part du train (`configs/data.yaml`) :
  - **rares** (ciblées par les images synthétiques) : part < `rare_threshold` = 2 % → `dermatofibroma`, `vascular lesions` ;
  - **intermédiaire** (contrôle, non ciblée) : part < `intermediate_threshold` = 5 % → `actinic keratoses` ; on vérifiera que l'ajout de synthétique ne la dégrade pas ;
  - **courantes** : les autres. `basal cell carcinoma` est juste au-dessus du seuil intermédiaire (5,12 %).

## Limites connues
- Images très réduites (64 × 64) : détails fins des lésions perdus.
- HAM10000 : population majoritairement à peau claire.
- **Quasi-doublons test → train (limite importante)** : HAM10000 contient souvent plusieurs photos d'une même lésion, et MedMNIST découpe au niveau de l'image, pas de la lésion ni du patient. Mesure (`python -m src.eval.near_duplicates`, plus proche voisin LPIPS du train pour chaque image du test) : 29 images du test (1,4 %) sont presque la même photo qu'une image du train (LPIPS < 0,025), 134 (6,7 %) sont sous 0,05, 663 (33 %) sous 0,08. L'annotation visuelle de 12 paires par tranche de distance estime que **11 % (même lésion certaine) à 46 % (certaine ou probable) du test** ont leur lésion dans le train ; 11 des 52 images rares du test sont sous 0,08. Exemples : `results/figures/memorization/near_duplicates_examples.png` ; tables `results/tables/near_duplicates*.csv`.
  - Conséquence : les scores absolus mesurés sur le test sont **optimistes** (classifieur (b) : exactitude 0,816 → 0,761, rappel des rares 0,749 → 0,695 sans les images sous 0,08).
  - Les **comparaisons** entre conditions restent valables : même découpage pour toutes, et les écarts changent peu sans ces images (`near_duplicates_impact.csv`).
  - Le découpage officiel n'a pas été modifié, pour rester comparable à MedMNIST. Un découpage par lésion demanderait les identifiants de lésion de HAM10000, absents de DermaMNIST.
- Données de recherche, non validées pour un usage clinique.
- **Très faibles effectifs de test pour les classes rares** : 23 `dermatofibroma` et 29 `vascular lesions` (66 `actinic keratoses`). Une seule image mal classée fait varier le rappel de 3,4 à 4,3 points. Conséquences pour l'évaluation (phases 2 et 6) :
  - rappel et F1 rapportés **par classe** ;
  - score agrégé « classes rares » = moyenne des deux classes rares (rappel et F1) ;
  - **intervalles de confiance à 95 % par bootstrap** sur le jeu de test, en plus de la moyenne ± écart-type sur 3 graines.
