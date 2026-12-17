# Images de dermoscopie synthétiques conditionnées par la classe : utilité pour les classes rares et risque de mémorisation

_Projet 2 — Images médicales synthétiques contrôlées. Toute image générée reproduite ici porte la mention « SYNTHÉTIQUE ». Usage pédagogique uniquement._

## 1. Introduction

Dans les jeux d'images médicales, les classes les plus importantes sont souvent les plus rares. Générer des images synthétiques de ces classes est une piste séduisante pour améliorer leur détection. Encore faut-il que ces images apportent plus qu'une augmentation classique, et que le générateur ne recopie pas les patients du jeu d'entraînement.

**Question de recherche.** L'ajout d'images synthétiques générées par un CVAE ou un GAN conditionnel améliore-t-il la détection des classes rares, par rapport à un classifieur entraîné sur les seules images réelles avec une augmentation classique et un sur-échantillonnage ?

Contributions : (i) deux générateurs conditionnels 64 × 64 (CVAE, cGAN à projection) ; (ii) une évaluation de leur qualité (FID, KID, précision / rappel génératifs, taux de bonne classe) ; (iii) une comparaison à budget d'entraînement égal contre une référence forte (b), sur 5 graines et le même GPU ; (iv) une analyse de mémorisation (plus proches voisins L2 et LPIPS).

## 2. Données

DermaMNIST (MedMNIST+, 64 × 64), dérivé de HAM10000, licence CC BY-NC 4.0 ; découpage officiel, jamais modifié : 7 007 / 1 003 / 2 005 images (train / val / test). Le déséquilibre est fort : les nævus représentent 67 % du train, et le rapport majoritaire / minoritaire vaut 58,7. Les classes rares sont détectées automatiquement (part du train < 2 %) : **dermatofibroma** (80 images de train, 23 de test) et **lésions vasculaires** (99 / 29). La classe intermédiaire *actinic keratoses* (3,3 %) sert de contrôle non ciblé. Avec si peu d'images rares en test, chaque résultat est donné avec un IC 95 % par bootstrap. Fiche complète : `data/DATASHEET.md`.

## 3. Méthodes

**Classifieur.** ResNet-18 adapté au 64 × 64 (conv1 3 × 3 stride 1, sans maxpool), sans pré-entraînement, identique pour toutes les expériences. Deux références sur images réelles : (a) sans augmentation ; (b) flips, rotation ± 20°, jitter de couleur, et sur-échantillonnage qui tire chaque classe rare en moyenne autant que la classe intermédiaire (228 fois par epoch). **Protocole figé** après trois versions (journal, v1 à v3) : 80 epochs de 7 007 images tirées, cosinus, AdamW (lr 1e-3, wd 5e-4), évaluation sur le **checkpoint final**. La validation ne contient que 12 et 14 images rares, trop peu pour choisir un checkpoint ou arrêter l'entraînement. Toutes les expériences font ainsi le même nombre de mises à jour.

**CVAE.** Encodeur et décodeur convolutifs (64 → 4 × 4), classe en one-hot, latent 128, perte = reconstruction (erreur quadratique sommée) + β·KL, β montant de 0 à 1 sur 20 epochs ; classes tirées avec des poids ∝ 1/√effectif ; meilleur checkpoint sur la perte de validation (epoch 99 / 100). Un premier entraînement a divergé à l'epoch 36. log σ² a ensuite été borné à [−20, 5] et la norme du gradient écrêtée à 500.

**cGAN.** cDCGAN : générateur à upsampling + convolution 3 × 3, embedding de classe ; discriminateur à spectral norm et projection de classe ; perte hinge ; EMA du générateur ; FID toutes les 10 epochs (validation) et meilleur checkpoint sur la FID. Le premier run (1 pas de D par pas de G, lr égaux) s'est effondré : une seule image par classe, FID 251. Un diagnostic a écarté un bug d'échantillonnage ou de BatchNorm. Le second et dernier run (2 pas de D, TTUR 1e-4 / 4e-4) atteint une FID de 90,8 (epoch 130) sans effondrement visible.

**Utilité (phase 6).** AUG-x : train réel + x × l'effectif réel de chaque classe rare en images synthétiques (AUG-100 : +80 et +99 ; AUG-200 : +160 et +198), avec la recette exacte de (b). Le sur-échantillonnage s'applique à la classe entière, réel et synthétique confondus. Chaque classe rare est donc tirée aussi souvent que dans (b) : seul le *contenu* des tirages change, pas leur nombre. TSTR : même recette, sur 7 007 images synthétiques seulement (effectifs du train), testé sur le réel. Les images synthétiques sont générées une seule fois, à graine fixe, sans bandeau. Validation et test restent 100 % réels. Tous les runs de la phase 6 tournent sur Kaggle (Tesla T4, fp16), (b) compris : (b) et AUG-100 sur 5 graines, AUG-200 sur 3, TSTR sur 1. Comparaison à (b) : différence des moyennes sur les graines, IC 95 % par **bootstrap apparié** sur les images du test (2 000 tirages).

**Qualité (phase 5) et mémorisation (phase 7).** Référence : le test réel, jamais vu par les générateurs. Features Inception (2048) pour la FID, le KID et la précision / rappel génératifs (k = 3, échantillons de même taille). Le taux de bonne classe est mesuré avec le classifieur (b) ; le test réel sert de témoin. Pour la mémorisation : plus proche voisin dans le train en RMSE pixel, puis en LPIPS (AlexNet) parmi les 20 plus proches en L2 ; comparaison à la distribution test réel → train.

## 4. Qualité des images générées

| | FID ↓ | KID ↓ | Précision ↑ | Rappel ↑ |
|---|---|---|---|---|
| Réel (train, témoin) | 13,2 | 0,000 | 0,78 | 0,78 |
| cGAN | 89,4 | 0,036 | 0,81 | 0,02 |
| CVAE | 235,5 | 0,247 | 0,08 | 0,00 |

_Tableau 1 — Métriques globales, 2 005 images dans les proportions du test (`results/tables/generation_quality.csv`)._

Le **cGAN** produit des images fidèles : sa précision égale celle du réel, et les textures de peau et de pigment sont crédibles. En revanche, elles sont **peu variées** : le rappel génératif tombe à 0,02. C'est un effondrement partiel des modes, que la diversité en pixels mesurée pendant l'entraînement ne révélait pas. Le **CVAE** produit des images floues, hors de la variété réelle. Par classe, le KID place le cGAN devant le CVAE pour les sept classes (0,05-0,08 contre 0,19-0,31).

Le classifieur (b) reconnaît mieux la classe demandée sur les images du cGAN que sur les vraies images pour les classes rares : dermatofibroma 0,55 contre 0,48, vascular 0,87 contre 0,79. C'est l'inverse pour le mélanome (0,25 contre 0,54). Des images plus « typiques » que le réel sont plus faciles à classer, ce qui est cohérent avec leur faible diversité. Les images du CVAE sont presque toutes classées en nævus (0,985). Seules les lésions vasculaires (0,40) et, en partie, les dermatofibromes (0,23) gardent un signal de classe, porté par la couleur et la forme (figure 1, `results/samples/real_cvae_cgan.png`).

## 5. Utilité pour le classifieur

<<PHASE6>>

## 6. Mémorisation

| Plus proche voisin dans le train | LPIPS médiane | LPIPS min. | Part sous le 1er centile test → train |
|---|---|---|---|
| Test réel | 0,099 | 0,0001 | 1 % |
| CVAE | 0,237 | 0,081 | 0 % |
| cGAN | 0,094 | 0,041 | 0 % |

_Tableau 3 — `results/tables/memorization_summary.csv`, 1 287 images générées par modèle (dont les 358 images rares utilisées en AUG)._

Aucune image générée n'est aussi proche du train que les 1 % de paires test → train les plus proches. Ces dernières sont des quasi-doublons propres au jeu de données : HAM10000 contient plusieurs photos d'une même lésion. On ne détecte donc **pas de copie**. Le cGAN montre en revanche une forte **concentration** sur les classes rares : ses 240 dermatofibromes et 297 lésions vasculaires n'ont que 28 et 31 plus proches voisins distincts dans le train. Les 5 voisins les plus fréquents couvrent 45 % et 54 % des images, contre 22 % et 21 % pour le test réel. Plusieurs images générées ressemblent à une même lésion vasculaire du train, lissée (`results/figures/memorization/top10_pairs_cgan.png`). Ces voisins sont pourtant souvent d'une autre classe (10 % de dermatofibromes seulement). Le générateur répète quelques motifs génériques plutôt qu'il ne recopie les patients rares. Ce comportement reste à surveiller : avec 80 images par classe, la frontière entre « peu de modes » et « reproduction » est mince.

## 7. Démonstration

`demo/app.py` (Gradio) : choix du modèle, de la classe, du nombre d'images et de la graine. Chaque image porte le bandeau « SYNTHÉTIQUE » et un avertissement non clinique reste affiché. La démo tourne sur CPU (captures dans `demo/`).

## 8. Limites

- Résolution 64 × 64, une seule graine par générateur, aucun réglage d'hyperparamètres ; les deux correctifs du cGAN ont été combinés, l'effet de chacun est inconnu.
- Damier léger du CVAE (ConvTranspose), non corrigé ; CVAE flou.
- Test avec 23 et 29 images rares : IC larges ; quasi-doublons entre splits (HAM10000), qui rendent les scores optimistes.
- Features Inception et LPIPS issus d'ImageNet, non spécialisés en dermoscopie.
- Population : surtout des peaux claires ; résultats non transposables aux phototypes foncés.
- Phase 6 sur T4 (Kaggle) et références de la phase 2 sur RTX A500 : la comparaison principale se fait sur un seul matériel (T4), et l'écart (b) local / (b) T4 est mesuré.
- Supprimés faute de temps : AUG-50, AUG-bal, conditionnement par masque de lésion.

## 9. Conclusion

<<CONCLUSION>>

## Références

- Yang J. et al., *MedMNIST v2 — A large-scale lightweight benchmark for 2D and 3D biomedical image classification*, Scientific Data, 2023.
- Tschandl P., Rosendahl C., Kittler H., *The HAM10000 dataset*, Scientific Data, 2018.
- Kingma D., Welling M., *Auto-Encoding Variational Bayes*, ICLR 2014 ; Sohn K. et al., *Learning Structured Output Representation using Deep Conditional Generative Models*, NeurIPS 2015.
- Miyato T., Koyama M., *cGANs with Projection Discriminator*, ICLR 2018 ; Miyato T. et al., *Spectral Normalization for GANs*, ICLR 2018 ; Heusel M. et al., *GANs Trained by a Two Time-Scale Update Rule* (FID, TTUR), NeurIPS 2017.
- Bińkowski M. et al., *Demystifying MMD GANs* (KID), ICLR 2018 ; Kynkäänniemi T. et al., *Improved Precision and Recall Metric for Assessing Generative Models*, NeurIPS 2019 ; Zhang R. et al., *The Unreasonable Effectiveness of Deep Features as a Perceptual Metric* (LPIPS), CVPR 2018.
