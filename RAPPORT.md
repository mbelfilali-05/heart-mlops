# Prédiction explicable du risque cardiaque

**Mohamed Belfilali Mimoun**  
ENSAM Rabat · Mini-projet MLOps et Cloud Computing · Année universitaire 2026–2027

## 1. Objectif

Le projet étudie la classification cardiaque sur le jeu de données public UCI Cleveland. Pour chaque prédiction, l’API fournit la probabilité de la classe positive, les trois contributions SHAP les plus fortes et l’identifiant du run MLflow. Le monitoring vérifie ensuite si une modification simulée des entrées change la distribution des explications.

## 2. Données et évaluation

Les 303 observations de Cleveland comportent 13 variables et une cible `num`. La classe positive correspond à `num > 0`. Les valeurs manquantes signalées par `?` sont lues comme valeurs manquantes par le pipeline et traitées par XGBoost. Une séparation stratifiée avec la graine 42 donne trois lots de rôles distincts.

| Lot | Taille | Utilisation |
|---|---:|---|
| Entraînement | 181 | Ajuster le modèle XGBoost |
| Référence SHAP | 61 | Résumer les contributions et établir la distribution de référence |
| Test | 61 | Mesurer la performance et former le lot courant pour le monitoring |

Les résultats ci-dessous proviennent du run Windows `e248064378b84505afb20193960c4d83`, sur le jeu de test intact.

| Métrique | Résultat |
|---|---:|
| ROC AUC | 0,909 |
| Accuracy au seuil de 0,50 | 80,33 % |
| F1 de la classe positive au seuil de 0,50 | 0,778 |

L’AUC évalue la capacité du modèle à classer les cas positifs devant les cas négatifs. Le F1 combine précision et rappel de la classe positive au seuil choisi. Ces mesures proviennent d’un test issu du même dataset que l’entraînement.

## 3. Explications SHAP

### Importance globale

Le graphique `global/summary.png`, visible dans les artefacts MLflow, classe les variables par moyenne de la valeur absolue des contributions SHAP sur le lot de référence. Lors de l’exécution de référence **sous Linux**, les trois premières étaient `cp` (0,847), `ca` (0,760) et `thal` (0,692). Ce classement mesure l’amplitude moyenne des contributions. Le sens d’une contribution se lit à l’échelle d’une observation.

### Prédiction expliquée

Avec [la requête de démonstration](examples/patient.json), l’API exécutée **sous Windows** a renvoyé une probabilité de classe positive de **18,77 %**, une décision **0** au seuil de 50 % et une valeur de base de **−0,176** en log-odds.

| Variable | Valeur d’entrée | Contribution SHAP | Effet sur le score |
|---|---:|---:|---|
| `thal` | 3 | −0,919 | Diminue le score |
| `ca` | 0 | −0,883 | Diminue le score |
| `cp` | 4 | +0,740 | Augmente le score |

L’API sélectionne ces facteurs par valeur absolue et conserve leur signe. Pour retrouver exactement la probabilité, il faut additionner la valeur de base et les **13 contributions**, puis appliquer la sigmoïde.

## 4. Expérience de dérive

Le scénario témoin compare les contributions du lot de référence à celles du lot de test intact. Pour le scénario simulé, le script diminue `thalach` de 35, avec un plancher de 60, et augmente `oldpeak` de 1,5, avec un plafond de 6,2, sur une copie du lot de test. Le modèle et l’explainer sont fixes pendant la comparaison.

Le PSI mesure l’écart entre les fréquences par intervalle, avec une alerte à partir de 0,25 dans ce projet. Le test de Kolmogorov–Smirnov (KS) compare les distributions cumulées. Son alerte utilise une p-valeur corrigée par Bonferroni inférieure à 0,05.

| Variable | PSI simulé | Statistique KS D | Alerte |
|---|---:|---:|---|
| `oldpeak` | 1,5170 | 0,5410 | PSI et KS |
| `thalach` | 0,7955 | 0,4098 | PSI et KS |
| `age` | 0,5085 | 0,1967 | PSI seul |
| `trestbps` | 0,3034 | 0,1639 | PSI seul |

Les deux méthodes détectent un changement dans les contributions des deux variables perturbées. Des interactions dans les arbres peuvent aussi modifier les contributions attribuées à des variables dont les valeurs d’entrée restent fixes. Les différences entre PSI et KS s’interprètent selon la mesure utilisée, le seuil et la taille des lots. Le script produit les deux CSV de comparaison et les rapports Evidently dans `reports/`.

## 5. Traçabilité, tests et limites

MLflow consigne les paramètres, les métriques, l’empreinte du dataset, le modèle et son explainer sous le même identifiant de run. Le modèle est également inscrit au registre MLflow. L’API renvoie cet identifiant pour permettre de retrouver les artefacts utilisés. Les trois tests ont réussi sous Windows. Ils couvrent la stabilité des valeurs SHAP et du top 3 après rechargement, la réponse de l’API et la détection d’une dérive simulée. Le workflow de la première version exécute la suite pytest sur Ubuntu.

Le test repose sur un petit dataset public. Une alerte de dérive SHAP signale une modification du comportement du modèle. Pour mesurer une baisse réelle de performance, il faudrait disposer de nouvelles observations étiquetées. Une utilisation clinique demanderait une validation externe, une étude de la calibration et des performances par sous-groupe, ainsi que des règles d’accès et de conservation des données adaptées.

Les étapes pour reproduire les résultats et consulter MLflow, l’API et les rapports figurent dans le [README](README.md).
