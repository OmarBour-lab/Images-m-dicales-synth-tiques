# Éthique et usage responsable

## Risques des fausses images médicales

- **Confusion avec des images réelles** : une image de lésion générée peut être prise pour un cas clinique, dans un cours, une publication ou un jeu de données. Diffusée sans mention, elle pollue les données d'autres projets (entraînement de modèles sur du synthétique non déclaré).
- **Fausse confiance** : des images plausibles ne sont pas des images correctes. En phase 5, le cGAN produit des images fidèles mais peu variées, et le classifieur reconnaît mal ses mélanomes (25 %). Utiliser ces images pour enseigner ou pour entraîner un outil clinique pourrait transmettre des représentations fausses ou appauvries des lésions.
- **Usage malveillant** : fabrication de faux dossiers ou de fausses preuves (assurance, fraude scientifique).

## Mesures prises dans ce projet

- **Mention « SYNTHÉTIQUE »** sur chaque image générée affichée : grilles, figures, rapport, démo (`src/utils/watermark.py`, règle absolue n° 5). Les images réelles ne la portent pas, pour qu'on ne les confonde pas avec les générées.
- **Fichiers d'entraînement sans bandeau** : les images de `data/synthetic/` servent seulement à l'entraînement du classifieur, ne sont pas publiées (ignorées par Git) et sont vérifiées par un test (`tests/test_phase6.py`). Un bandeau visible dans les données d'entraînement serait un raccourci (le classifieur apprendrait « bandeau = classe rare »).
- **Synthétique uniquement dans le train** : validation et test 100 % réels, pour que les résultats mesurent la performance sur de vraies images.
- **Démo** : avertissement « usage pédagogique uniquement, aucun usage clinique » affiché en permanence ; pas de téléversement d'images de patients.

## Mémorisation et vie privée

- Un générateur peut recopier des images d'entraînement, donc des données de patients. La phase 7 compare la distance de chaque image générée au train avec celle d'images réelles nouvelles (test → train), en pixels et en LPIPS.
- Résultat : **aucune copie détectée** (aucune image générée plus proche du train que le 1er centile test → train). Le cGAN concentre toutefois ses images des classes rares autour de quelques voisins du train. Avec 80 et 99 images réelles, le risque de reproduire un patient précis est plus élevé que pour les classes fréquentes.
- Les données (HAM10000 via MedMNIST) sont anonymisées et sous licence CC BY-NC 4.0 : usage non commercial, citation obligatoire. Ni les images générées ni les checkpoints ne sont publiés dans le dépôt.

## Biais et équité

HAM10000 représente surtout des peaux claires. Les modèles génératifs reproduisent et amplifient ce biais : le cGAN, peu divers, renforce les motifs majoritaires. Les conclusions du projet ne s'appliquent pas aux phototypes foncés.

## Recommandations pour une réutilisation

1. Ne jamais utiliser ces modèles ou ces images pour un diagnostic.
2. Déclarer toute image synthétique (mention visible et métadonnées).
3. Filtrer les images générées trop proches du train avant toute diffusion, et refaire l'analyse de mémorisation sur le nouveau modèle.
4. Valider sur des données réelles externes, représentatives de la population visée (phototypes, appareils).
