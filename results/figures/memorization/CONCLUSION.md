# Phase 7 — Mémorisation : conclusion

Calcul : `python -m src.eval.memorization --config configs/memorization.yaml` (`results/tables/memorization*.csv`).
Images interrogées : test réel (2 005, référence = de vraies images nouvelles), puis, pour chaque modèle, les 358 images rares ajoutées en AUG-x et 150 images par classe du jeu TSTR (1 287 au total). Plus proche voisin dans le train (7 007) en RMSE pixel, puis en LPIPS (AlexNet) parmi les 20 plus proches en L2.

| Source | LPIPS médiane | LPIPS 5e centile | LPIPS min. | Part sous le 1er centile du test (0,013) |
|---|---|---|---|---|
| Test réel → train | 0,099 | 0,046 | 0,0001 | 1 % (par définition) |
| CVAE → train | 0,237 | 0,136 | 0,081 | 0 % |
| cGAN → train | 0,094 | 0,063 | 0,041 | 0 % |

- **Pas de copie** : aucune image générée n'est aussi proche du train que les 1 % de paires test réel → train les plus proches. Ces dernières sont de vrais quasi-doublons du jeu de données : HAM10000 contient plusieurs photos d'une même lésion, réparties entre les splits par MedMNIST. Le CVAE est loin du train (flou). Les distances du cGAN ont la même médiane que celles du test réel, avec une distribution plus étroite.
- **Concentration des modes du cGAN** (`memorization_concentration.csv`) : les 240 images dermatofibroma n'ont que 28 plus proches voisins distincts dans le train, et les 297 vascular 31. Les 5 voisins les plus fréquents couvrent 45 % et 54 % des images (test réel : 22 % et 21 %). Les 10 paires les plus proches (`top10_pairs_cgan.png`) montrent plusieurs images générées proches d'une même image vascular du train, en version lissée. Le voisin n'est pourtant un dermatofibroma que dans 10 % des cas (test réel : 35 %). Le cGAN ne recopie donc pas les images rares du train : il produit peu de variantes, souvent génériques. C'est cohérent avec son rappel génératif de 0,02 (phase 5).
- **Limite** : la mesure porte sur 64 × 64 pixels et sur les features LPIPS ; une copie partielle (texture, fond) n'est pas exclue. Pour un usage réel, il faudrait filtrer les images générées sous un seuil de distance au train.
