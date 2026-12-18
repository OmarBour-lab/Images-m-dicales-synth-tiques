# Images de dermoscopie synthétiques conditionnées par la classe : utilité pour les classes rares et risque de mémorisation

Omar BOUREZGUI · Wassim RHAZZAL · Fatima Zahra KHAIR-DINE

_Projet 2 — Images médicales synthétiques contrôlées. Toute image générée reproduite ici porte la mention « SYNTHÉTIQUE ». Usage pédagogique uniquement._

## 1. Introduction

Dans les jeux d'images médicales, les classes les plus importantes sont souvent les plus rares. Générer des images synthétiques de ces classes est une piste séduisante pour améliorer leur détection. Encore faut-il que ces images apportent plus qu'une augmentation classique, et que le générateur ne recopie pas les patients du jeu d'entraînement.

Question de recherche. L'ajout d'images synthétiques générées par un CVAE ou un GAN conditionnel améliore-t-il la détection des classes rares, par rapport à un classifieur entraîné sur les seules images réelles avec une augmentation classique et un sur-échantillonnage ?

Contributions : (i) deux générateurs conditionnels 64 × 64 (CVAE, cGAN à projection) ; (ii) une évaluation de leur qualité (FID, KID, précision / rappel génératifs, taux de bonne classe) ; (iii) une comparaison à budget d'entraînement égal contre une référence forte (b), sur 5 graines et le même GPU, avec un contrôle qui sépare l'effet des images synthétiques de la dilution du réel ; (iv) une analyse de mémorisation (plus proches voisins L2 et LPIPS).

## 2. Données

DermaMNIST (MedMNIST+, 64 × 64), dérivé de HAM10000, licence CC BY-NC 4.0 ; découpage officiel, jamais modifié : 7 007 / 1 003 / 2 005 images (train / val / test). Le déséquilibre est fort : les nævus représentent 67 % du train, et le rapport majoritaire / minoritaire vaut 58,7. Les classes rares sont détectées automatiquement (part du train < 2 %) : dermatofibroma (80 images de train, 23 de test) et lésions vasculaires (99 / 29). La classe intermédiaire *actinic keratoses* (3,3 %) sert de contrôle non ciblé. Avec si peu d'images rares en test, chaque résultat est donné avec un IC 95 % par bootstrap. HAM10000 contient souvent plusieurs photos d'une même lésion, et MedMNIST découpe au niveau de l'image : le test contient donc des quasi-doublons du train (11 à 46 % du test, section 8). Fiche complète : `data/DATASHEET.md`.

## 3. Méthodes

Classifieur. ResNet-18 adapté au 64 × 64 (conv1 3 × 3 stride 1, sans maxpool), sans pré-entraînement, identique pour toutes les expériences. Deux références sur images réelles : (a) sans augmentation ; (b) flips, rotation ± 20°, jitter de couleur, et sur-échantillonnage qui tire chaque classe rare environ 220 fois par epoch, à peu près autant que la classe intermédiaire (228 images). Protocole figé après trois versions (journal, v1 à v3) : 80 epochs de 7 007 images tirées, cosinus, AdamW (lr 1e-3, wd 5e-4), évaluation sur le checkpoint final. La validation ne contient que 12 et 14 images rares, trop peu pour choisir un checkpoint ou arrêter l'entraînement. Toutes les expériences font ainsi le même nombre de mises à jour.

CVAE. Encodeur et décodeur convolutifs (64 → 4 × 4), classe en one-hot, latent 128, perte = reconstruction (erreur quadratique sommée) + β·KL, β montant de 0 à 1 sur 20 epochs ; classes tirées avec des poids ∝ 1/√effectif ; meilleur checkpoint sur la perte de validation (epoch 99 / 100). Un premier entraînement a divergé à l'epoch 36. Ensuite, log σ² a été borné à [−20, 5] et la norme du gradient écrêtée à 500.

cGAN. cDCGAN : générateur à upsampling + convolution 3 × 3, embedding de classe ; discriminateur à spectral norm et projection de classe ; perte hinge ; EMA du générateur ; FID toutes les 10 epochs (validation) et meilleur checkpoint sur la FID. Le premier run (1 pas de D par pas de G, lr égaux) s'est effondré : une seule image par classe, FID 251. Un diagnostic a écarté un bug d'échantillonnage ou de BatchNorm. Le second et dernier run (2 pas de D, TTUR 1e-4 / 4e-4) atteint une FID de 90,8 (epoch 130) sans effondrement visible.

Utilité (phase 6). AUG-x : train réel + x × l'effectif réel de chaque classe rare en images synthétiques (AUG-100 : +80 et +99 ; AUG-200 : +160 et +198), avec la recette exacte de (b). Le sur-échantillonnage s'applique à la classe entière, réel et synthétique confondus. Chaque classe rare est donc tirée aussi souvent que dans (b) : seul le *contenu* des tirages change, pas leur nombre. TSTR : même recette, sur 7 007 images synthétiques seulement (effectifs du train), testé sur le réel. Les images synthétiques sont générées une seule fois, à graine fixe, sans bandeau. Validation et test restent 100 % réels. Tous les runs de la phase 6 tournent sur Kaggle (Tesla T4, fp16), (b) compris : (b) et AUG-100 sur 5 graines, AUG-200 sur 3, TSTR sur 1. La référence de la phase 6 est (b) T4 (5 graines, rappel rares 0,749 ± 0,053). (b) local (phase 2, RTX A500, 3 graines, 0,731 ± 0,085) sert uniquement à vérifier la reproductibilité entre GPU ; il n'entre dans aucune comparaison. Comparaison à (b) : différence des moyennes sur les graines, IC 95 % par bootstrap apparié sur les images du test (2 000 tirages).

Qualité (phase 5) et mémorisation (phase 7). Référence : le test réel, jamais vu par les générateurs. Les caractéristiques Inception (2 048 dimensions) servent à la FID, au KID et à la précision / au rappel génératifs (k = 3, échantillons de même taille). Le taux de bonne classe est mesuré avec le classifieur (b) ; le test réel sert de témoin. Pour la mémorisation : plus proche voisin dans le train en RMSE pixel, puis en LPIPS (AlexNet) parmi les 20 plus proches en L2 ; comparaison à la distribution test réel → train.

## 4. Qualité des images générées

| | FID ↓ | KID ↓ | Précision ↑ | Rappel ↑ |
|---|---|---|---|---|
| Réel (train, témoin) | 13,2 | 0,000 | 0,78 | 0,78 |
| cGAN | 89,4 | 0,036 | 0,81 | 0,02 |
| CVAE | 235,5 | 0,247 | 0,08 | 0,00 |

_Tableau 1 — Métriques globales, 2 005 images dans les proportions du test (`results/tables/generation_quality.csv`)._

Le cGAN produit des images fidèles : sa précision égale celle du réel, et les textures de peau et de pigment sont crédibles. En revanche, elles sont peu variées : le rappel génératif tombe à 0,02. C'est un effondrement partiel des modes, que la diversité en pixels mesurée pendant l'entraînement ne révélait pas. Le CVAE produit des images floues, hors de la variété réelle. Par classe, le KID place le cGAN devant le CVAE pour les sept classes (0,05-0,08 contre 0,19-0,31).

Le classifieur (b) reconnaît mieux la classe demandée sur les images du cGAN que sur les vraies images pour les classes rares : dermatofibroma 0,55 contre 0,48, lésions vasculaires 0,87 contre 0,79. C'est l'inverse pour le mélanome (0,25 contre 0,54). Des images plus « typiques » que le réel sont plus faciles à classer, ce qui est cohérent avec leur faible diversité. Les images du CVAE sont presque toutes classées en nævus (0,985). Seules les lésions vasculaires (0,40) et, en partie, les dermatofibromes (0,23) gardent un signal de classe, porté par la couleur et la forme (figure 1, `results/samples/real_cvae_cgan.png`).

![Réel, CVAE, cGAN](../results/samples/real_cvae_cgan.png)

_Figure 1 — 4 images réelles du test, 4 CVAE et 4 cGAN par classe ; les images générées portent le bandeau « SYNTHÉTIQUE »._

## 5. Utilité pour le classifieur

Tous les chiffres viennent de `results/tables/utility_summary.csv` et `utility_vs_b.csv` (Tesla T4, protocole figé). La référence est (b) T4, 5 graines. Les différences sont des moyennes sur les graines, avec un IC 95 % par bootstrap apparié sur le test.

| Expérience | Graines | Rappel rares | Dermatofibroma | Vascular | Macro-F1 | Écart de rappel rares (IC 95 %) |
|---|---|---|---|---|---|---|
| (b) T4 réel + aug. classique | 5 | 0,749 ± 0,053 | 0,643 | 0,855 | 0,693 | référence |
| AUG-100 CVAE (dilution) | 5 | 0,638 ± 0,065 | 0,435 | 0,841 | 0,670 | −0,111 [−0,176 ; −0,049] |
| AUG-100 cGAN (dilution) | 5 | 0,643 ± 0,020 | 0,487 | 0,800 | 0,657 | −0,106 [−0,178 ; −0,035] |
| AUG-200 CVAE (dilution) | 3 | 0,672 ± 0,018 | 0,493 | 0,851 | 0,662 | −0,078 [−0,165 ; +0,011] |
| AUG-200 cGAN (dilution) | 3 | 0,654 ± 0,069 | 0,493 | 0,816 | 0,661 | −0,095 [−0,173 ; −0,011] |
| TSTR CVAE | 1 | 0,367 | 0,043 | 0,690 | 0,157 | −0,383 [−0,518 ; −0,254] |
| TSTR cGAN | 1 | 0,544 | 0,261 | 0,828 | 0,263 | −0,205 [−0,333 ; −0,075] |
| (b) rares × 2 (réf. de l'additif) | 3 | 0,727 ± 0,015 | 0,580 | 0,874 | 0,683 | −0,023 [−0,084 ; +0,039] vs (b) |
| AUG-100 additif CVAE | 3 | 0,678 ± 0,065 | 0,551 | 0,805 | 0,671 | −0,049 [−0,121 ; +0,019] vs (b) × 2 |
| AUG-100 additif cGAN | 3 | 0,696 ± 0,065 | 0,565 | 0,828 | 0,677 | −0,030 [−0,096 ; +0,037] vs (b) × 2 |

_Tableau 2 — Utilité des images synthétiques (rappel sur le test réel)._

Reproductibilité (vérification seulement). (b) T4 (5 graines, 0,749) et (b) local sur la RTX A500 (3 graines, 0,731 ± 0,085) donnent des résultats compatibles : sur les 3 graines communes, l'écart vaut +0,040 [−0,021 ; +0,107]. Le changement de matériel ne biaise pas les comparaisons, qui se font toutes contre (b) T4.

Effet en pratique (avec dilution). Ajouter les images synthétiques à la recette de (b) fait baisser le rappel des classes rares d'environ 0,1, pour les deux générateurs. AUG-100 cGAN est sous (b) pour chacune des 5 graines. La baisse porte presque entièrement sur dermatofibroma (0,64 → 0,44-0,49). Les lésions vasculaires, reconnaissables à leur couleur, varient peu. Le macro-F1 baisse de 0,02 à 0,04. La classe intermédiaire de contrôle (actinic keratoses, 0,515 dans (b)) n'est pas dégradée par AUG-100 (+0,03 et +0,01). Elle l'est un peu par AUG-200 CVAE (−0,061 [−0,124 ; −0,001], 3 graines), à la limite de la significativité. Dans les variantes avec dilution, le nombre de tirages des classes rares est fixé à celui de (b). Les images rares réelles sont donc vues 2 fois (AUG-100) ou 3 fois (AUG-200) moins souvent (`results/tables/sampling_check.csv`). Pourtant, AUG-200 n'est pas plus bas qu'AUG-100. Et le CVAE, beaucoup moins bon que le cGAN en phase 5, fait aussi bien que lui ici.

Effet du synthétique lui-même (contrôle additif). Pour séparer l'effet des images synthétiques de celui de la dilution, chaque image rare réelle a été tirée exactement comme dans (b), avec le synthétique en plus (AUG-100 additif). La référence à tirages égaux est (b) avec les classes rares tirées deux fois plus souvent. Résultat : aucun gain. Les écarts sont légèrement négatifs et non significatifs : −0,049 [−0,121 ; +0,019] pour le CVAE, −0,030 [−0,096 ; +0,037] pour le cGAN. Sur dermatofibroma, ils valent −0,029 et −0,014. Doubler le sur-échantillonnage du réel n'apporte pas non plus de gain mesurable. (b) rares × 2 contre (b), bootstrap apparié : −0,023 [−0,084 ; +0,039] (3 graines contre 5) ; sur les seules graines communes 0-2 : −0,045 [−0,115 ; +0,028]. Un gain de plus de +0,04 est exclu, une petite perte ne l'est pas. L'essentiel de la baisse observée en pratique vient donc de la dilution du réel : quand les images rares réelles retrouvent leur fréquence de (b), l'écart à la référence passe d'environ −0,11 à −0,05 et −0,03. Les images synthétiques elles-mêmes sont, au mieux, neutres. Les images réelles des classes rares ont une valeur que ces images synthétiques ne remplacent pas. Doubler leur fréquence n'apporte pas de gain mesurable, alors que la réduire de moitié coûte. Limite : 3 graines pour le contrôle, d'où des IC d'environ ± 0,07.

TSTR. Un classifieur entraîné uniquement sur des images synthétiques reste loin du réel (macro-F1 0,263 avec le cGAN, 0,157 avec le CVAE, contre 0,693). L'ordre des générateurs est le même qu'en phase 5. Le cGAN suffit à retrouver le rappel des lésions vasculaires de (b) (0,83), mais pas celui de dermatofibroma (0,26). Le CVAE ne transmet presque rien de dermatofibroma (0,04).

Lien avec les phases 5 et 7. Les images synthétiques n'apportent pas l'information qui manque aux classes rares. Le cGAN est fidèle mais très peu divers (rappel génératif 0,02). Ses dermatofibromes ne sont reconnus qu'à 55 %, et leurs plus proches voisins du train ne sont des dermatofibromes que dans 10 % des cas : ce sont des lésions génériques étiquetées « dermatofibroma ». Le CVAE produit des images floues, classées en nævus. Dans les deux cas, ajouter ces images revient à ajouter peu d'information, voire un bruit d'étiquette, sur la classe la plus difficile. Les lésions vasculaires, dont le signal de couleur est bien reproduit, ne sont ni aidées ni pénalisées.

![Rappel des classes rares](../results/figures/utility_rare_recall.png)

_Figure 2 — Rappel des classes rares par graine (points) et moyenne ± écart-type, avec la référence de chaque groupe en pointillés._

## 6. Mémorisation

| Plus proche voisin dans le train | LPIPS (médiane) | LPIPS (min.) | < 0,025 (même photo) | < 0,08 (même lésion probable) |
|---|---|---|---|---|
| Test réel | 0,099 | 0,0001 | 1,4 % | 33 % (rares : 21 %) |
| CVAE | 0,237 | 0,081 | 0 % | 0 % |
| cGAN | 0,094 | 0,041 | 0 % | 24 % (rares : 26 %) |

_Tableau 3 — `results/tables/memorization_summary.csv` et `near_duplicates_shares.csv`, 1 287 images générées par modèle (dont les 358 images rares utilisées en AUG). Seuils fixés par l'inspection visuelle des paires test → train (section 8)._

Aucune image générée n'est aussi proche du train que les 1 % de paires test → train les plus proches (LPIPS 0,013). Ce seuil est moins strict qu'il n'y paraît : il est fixé par les quasi-doublons du jeu de données, c'est-à-dire par des paires qui sont presque la même photo. Il exclut donc une copie quasi exacte, pas une reproduction plus libre. Les distributions complètes (`results/figures/memorization/ecdf_distances.png`) nuancent le constat. Le CVAE est loin du train partout. Le cGAN, lui, est aussi proche du train que le test réel (médiane 0,094 contre 0,099), et plus proche en L2. 24 % de ses images (26 % pour les classes rares) tombent sous 0,08, une zone où les paires réelles sont surtout deux photos de la même lésion.

Le cGAN montre aussi une forte concentration sur les classes rares : ses 240 dermatofibromes et 297 lésions vasculaires n'ont que 28 et 31 plus proches voisins distincts dans le train. Les 5 voisins les plus fréquents couvrent 45 % et 54 % des images, contre 22 % et 21 % pour le test réel. Plusieurs images générées ressemblent à une même lésion vasculaire du train, en version lissée (`results/figures/memorization/top10_pairs_cgan.png`). Pour les dermatofibromes générés, ces voisins sont pourtant rarement des dermatofibromes (10 %). Conclusion nuancée : pas de copie quasi exacte. En revanche, une reproduction partielle de lésions du train par le cGAN (au niveau d'« une autre photo de la même lésion ») n'est pas exclue pour environ un quart de ses images. Avec 80 images par classe, la frontière entre « peu de modes » et « reproduction » est mince, et ces images ne devraient pas être diffusées comme anonymes sans un contrôle plus strict.

## 7. Démonstration

`demo/app.py` (Gradio) : choix du modèle, de la classe, du nombre d'images et de la graine. Chaque image générée porte le bandeau « SYNTHÉTIQUE », et un avertissement non clinique reste affiché. À côté, de vraies images du test de la même classe servent de comparaison. La démo fonctionne aussi sur CPU (captures dans `demo/`).

## 8. Limites

- Résolution 64 × 64, une seule graine par générateur, aucun réglage d'hyperparamètres ; les deux correctifs du cGAN ont été combinés, l'effet de chacun est inconnu.
- Léger effet de damier du CVAE (convolutions transposées), non corrigé ; images du CVAE floues.
- Quasi-doublons test → train (limite importante). HAM10000 compte souvent plusieurs photos d'une même lésion, et le découpage MedMNIST se fait au niveau de l'image, pas de la lésion. 29 images du test (1,4 %) sont presque la même photo qu'une image du train (LPIPS < 0,025), 134 (6,7 %) sont sous 0,05. L'annotation visuelle de 12 paires tirées au hasard par tranche de distance (`results/tables/near_duplicates_visual_annotation.csv`, `results/figures/memorization/near_duplicates_examples.png`) permet d'estimer qu'entre 11 % (même lésion certaine) et 46 % (certaine ou probable) des images du test ont leur lésion aussi dans le train ; 21 % des images rares du test sont sous 0,08. Les scores absolus des classifieurs sont donc optimistes : sans les 663 images du test sous 0,08, (b) passe de 0,816 à 0,761 d'exactitude, de 0,749 à 0,695 de rappel des rares et de 0,693 à 0,665 de macro-F1 (`results/tables/near_duplicates_impact.csv`). Les comparaisons restent valables : toutes les conditions partagent le même découpage, et les écarts changent peu sans ces images (AUG-100 contre (b) : −0,097 et −0,091 au lieu de −0,111 et −0,106 ; additif contre (b) rares × 2 : −0,035 et −0,028 au lieu de −0,049 et −0,030). En phase 7, ces quasi-doublons fixent le seuil du 1er centile (section 6).
- Test avec 23 et 29 images rares : IC larges.
- Caractéristiques Inception et LPIPS apprises sur ImageNet, non spécialisées en dermoscopie.
- Population : surtout des peaux claires ; résultats non transposables aux phototypes foncés.
- Phase 6 sur T4 (Kaggle) et références de la phase 2 sur RTX A500 : toutes les comparaisons se font contre (b) T4 ; (b) local ne sert qu'à vérifier la reproductibilité.
- Supprimés faute de temps : AUG-50, AUG-bal, conditionnement par masque de lésion.

## 9. Conclusion

Sur DermaMNIST 64 × 64, des images synthétiques produites par un CVAE ou un cGAN conditionnels n'améliorent pas la détection des classes rares par rapport à une augmentation classique avec sur-échantillonnage (b). En pratique, quand elles remplacent une partie des tirages d'images réelles, elles la dégradent : environ −0,1 de rappel des classes rares, surtout pour dermatofibroma. Ajoutées sans réduire l'exposition au réel, elles sont neutres ou légèrement négatives (écarts non significatifs). La réponse à la question de recherche est donc négative dans ce cadre.

Les phases 5 et 7 expliquent ce résultat. Le cGAN est fidèle mais très peu divers (rappel génératif 0,02, quelques modes par classe rare), et ses dermatofibromes ressemblent à des lésions génériques. Le CVAE est flou et ses images sont classées en nævus. Aucun des deux n'apporte l'information qui manque aux classes rares, et la qualité mesurée en phase 5 prédit cette absence de gain. Les générateurs ne recopient pas le train à l'identique, mais avec 80 à 99 images par classe, ils n'en apprennent pas beaucoup plus que l'augmentation classique. Ces conclusions comparatives tiennent sans les quasi-doublons test → train, qui rendent en revanche les scores absolus optimistes.

Perspectives : générateurs plus divers (diffusion, pré-entraînement sur des données dermatologiques plus larges, résolution plus haute) ; filtrage des images générées (classe reconnue, distance au train) ; découpage par lésion (identifiants HAM10000) ; plusieurs graines pour les générateurs ; validation externe sur des phototypes variés ; conditionnement par masque de lésion.

## Références

- Yang J. et al., *MedMNIST v2 — A large-scale lightweight benchmark for 2D and 3D biomedical image classification*, Scientific Data, 2023.
- Tschandl P., Rosendahl C., Kittler H., *The HAM10000 dataset*, Scientific Data, 2018.
- Kingma D., Welling M., *Auto-Encoding Variational Bayes*, ICLR 2014 ; Sohn K. et al., *Learning Structured Output Representation using Deep Conditional Generative Models*, NeurIPS 2015.
- Miyato T., Koyama M., *cGANs with Projection Discriminator*, ICLR 2018 ; Miyato T. et al., *Spectral Normalization for GANs*, ICLR 2018 ; Heusel M. et al., *GANs Trained by a Two Time-Scale Update Rule* (FID, TTUR), NeurIPS 2017.
- Bińkowski M. et al., *Demystifying MMD GANs* (KID), ICLR 2018 ; Kynkäänniemi T. et al., *Improved Precision and Recall Metric for Assessing Generative Models*, NeurIPS 2019 ; Zhang R. et al., *The Unreasonable Effectiveness of Deep Features as a Perceptual Metric* (LPIPS), CVPR 2018.
