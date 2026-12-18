# Questions probables du jury — réponses courtes

Chiffres : `results/tables/` (références entre parenthèses). Rappel des rares = moyenne des rappels de dermatofibroma et des lésions vasculaires sur le test.

**1. Pourquoi ResNet-18 ?**
C'est une architecture standard et bien connue, ce qui rend les résultats faciles à comparer, et assez petite pour 7 007 images en 64 × 64 sans apprendre par cœur. Elle est adaptée au 64 × 64 (première convolution 3 × 3 de pas 1, sans max-pooling) et entraînée sans pré-entraînement. Le but n'est pas le meilleur score absolu : c'est un classifieur identique pour toutes les conditions.

**2. Pourquoi une référence (b) aussi forte, et pas seulement le réel brut ?**
Une augmentation classique avec sur-échantillonnage ne coûte rien. Pour que le synthétique soit utile, il doit battre cette référence, pas un modèle naïf. (a) fait 0,520 de rappel des rares, (b) 0,749 sur T4 : battre (a) aurait été trompeur.

**3. Pourquoi avoir changé de protocole trois fois ?**
La validation ne contient que 12 et 14 images rares : choisir le meilleur checkpoint ou arrêter tôt sur ce critère donnait des résultats instables et non comparables. Le protocole final est figé : 80 epochs de 7 007 images tirées, puis le checkpoint final. Tous les modèles font le même nombre de mises à jour. Les versions v1 à v3 sont archivées et documentées dans le journal.

**4. Pourquoi deux références (b), 0,731 et 0,749 ?**
(b) local (RTX A500, 3 graines, 0,731 ± 0,085) date de la phase 2. Toute la phase 6 tourne sur T4, et la référence y est (b) T4 (5 graines, 0,749 ± 0,053). (b) local ne sert qu'à vérifier la reproductibilité entre GPU (+0,040 [−0,021 ; +0,107], compatible).

**5. Qu'est-ce qui s'est passé avec le cGAN ?**
Le premier run s'est effondré : une seule image par classe, FID 251. Le diagnostic a écarté un bug d'échantillonnage ou de BatchNorm. Le discriminateur ne suivait pas. Avec 2 pas du discriminateur par pas du générateur et des learning rates différents (TTUR 1e-4 / 4e-4), la FID tombe à 90,8. Les deux correctifs ont été appliqués ensemble, donc l'effet de chacun est inconnu.

**6. Le cGAN a une précision de 0,81, comme le réel. Pourquoi ne pas l'utiliser ?**
La précision mesure la fidélité, pas la diversité. Le rappel génératif est de 0,02 : les images couvrent une infime partie de la variété réelle. Ses 240 dermatofibromes n'ont que 28 plus proches voisins distincts dans le train. Des images fidèles mais répétitives n'apportent presque pas d'information nouvelle au classifieur.

**7. Qu'est-ce que le biais de dilution ?**
Le sur-échantillonnage fixe le nombre de tirages d'une classe rare (≈ 219 par epoch). En ajoutant autant d'images synthétiques que de réelles (AUG-100), la moitié de ces tirages deviennent synthétiques : chaque vraie image rare est vue 2 fois moins souvent. La baisse de −0,11 pouvait donc venir de la dilution du réel plutôt que des images synthétiques. Les fréquences ont été vérifiées sur une epoch avec le vrai sampler.

**8. Comment l'avez-vous contrôlé ?**
Variante « additive » : chaque vraie image rare garde exactement sa probabilité de tirage de (b), et le synthétique s'ajoute. La référence à tirages égaux est (b) avec les rares tirées 2 fois plus souvent. Écarts : −0,049 [−0,121 ; +0,019] pour le CVAE, −0,030 [−0,096 ; +0,037] pour le cGAN. Aucun gain, non significatif. L'essentiel de la baisse venait de la dilution.

**9. Doubler les tirages du réel aide-t-il ?**
Pas de manière mesurable. (b) rares × 2 contre (b) : −0,023 [−0,084 ; +0,039], et −0,045 [−0,115 ; +0,028] sur les graines communes. Un gain de plus de +0,04 est exclu. En revanche, réduire l'exposition au réel coûte.

**10. Les intervalles sont larges : peut-on conclure ?**
On conclut à l'absence de gain, pas à un effet nul. Le test ne contient que 23 et 29 images rares, et une image vaut 3 à 4 points de rappel. Le bootstrap apparié (mêmes images du test pour les deux conditions, 2 000 tirages) en tient compte. L'IC d'AUG-100 contre (b) exclut 0. Ceux du contrôle additif excluent un gain supérieur à environ +0,02 à +0,04.

**11. Les quasi-doublons test / train invalident-ils les résultats ?**
Ils rendent les scores absolus optimistes, pas les comparaisons fausses. HAM10000 contient plusieurs photos d'une même lésion, et MedMNIST découpe à l'image :
- 1,4 % du test est presque la même photo qu'une image du train ;
- 11 à 46 % du test a sa lésion dans le train (estimation par annotation visuelle).

Sans les images du test proches du train, le rappel des rares de (b) passe de 0,749 à 0,695. Toutes les conditions partagent le même découpage, et les écarts bougent peu : AUG-100 −0,097 / −0,091 au lieu de −0,111 / −0,106. La conclusion tient (`near_duplicates_impact.csv`).

**12. Pourquoi ne pas avoir refait un découpage par lésion ?**
DermaMNIST ne fournit pas les identifiants de lésion de HAM10000. Il faudrait réapparier les images aux métadonnées d'origine, et l'on perdrait la comparabilité avec MedMNIST. C'est la première amélioration à faire.

**13. Les générateurs recopient-ils des patients ?**
Il n'y a pas de copie quasi exacte : aucune image générée n'est sous LPIPS 0,025 (« même photo »). Mais le seuil du 1er centile test → train est fixé par les quasi-doublons et reste donc peu strict. Sur la distribution complète, 24 % des images du cGAN sont aussi proches du train que deux photos d'une même lésion. Une reproduction partielle n'est donc pas exclue, et ces images ne devraient pas être diffusées comme anonymes sans un filtrage.

**14. Quelles précautions éthiques ?**
- Bandeau « SYNTHÉTIQUE » sur toute image générée montrée.
- Avertissement non clinique dans la démo.
- Aucun bandeau sur les images d'entraînement (vérifié par un test).
- Licence CC BY-NC respectée (usage pédagogique).
- Biais de population documenté : surtout des peaux claires, donc non valide pour les phototypes foncés.

Détails : `docs/ETHIQUE.md`, `docs/MODEL_CARD.md`.

**15. Que feriez-vous avec plus de temps ?**
- Un découpage par lésion.
- Un générateur plus divers : diffusion pré-entraînée sur des données dermatologiques plus larges, résolution plus haute.
- Un filtrage des images générées (classe reconnue par le classifieur, distance minimale au train).
- Plusieurs graines par générateur et des réglages d'hyperparamètres.
- Plus de graines pour le contrôle additif.
- Une validation externe sur des phototypes variés.

**Bonus — Pourquoi le CVAE fait-il aussi bien que le cGAN en phase 6, alors qu'il est bien pire en phase 5 ?**
Aucun des deux n'apporte d'information utile, et l'effet mesuré est dominé par la dilution du réel, qui est la même pour les deux. La qualité mesurée en phase 5 prédit l'absence de gain, pas un classement entre générateurs.
