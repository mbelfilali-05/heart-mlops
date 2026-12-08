# Pipeline MLOps explicable pour le risque cardiaque

Mini-projet ENSAM Rabat · MLOps et Cloud computing. Le modèle estime la probabilité de la présence d'une maladie cardiaque dans le jeu Cleveland. Il s'agit d'un prototype pédagogique.

## Démarrage en trois commandes

Décompresser l'archive, ouvrir le dossier `heart-mlops` dans VS Code et ouvrir un terminal **PowerShell**. Avec Python 3.11 installé, créer l'environnement une fois avec `py -3.11 -m venv .venv`. Les commandes suivantes utilisent directement son interpréteur.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe train.py
.\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Sur Linux ou macOS, créer l'environnement avec `python3.11 -m venv .venv` puis utiliser `./.venv/bin/python` dans les commandes. Le dataset est inclus.

### Démonstration

Garder le serveur ouvert. Depuis un second terminal, à la racine du projet :

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/predict -ContentType "application/json" -InFile .\examples\patient.json | ConvertTo-Json -Depth 5
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m monitoring.drift_report
Start-Process .\reports\shap_drift.html
Start-Process .\reports\holdout_performance.html
```

Swagger permet aussi de coller le contenu de `examples/patient.json` et d'essayer `POST /predict`. [Ouvrir Swagger](http://127.0.0.1:8000/docs).

Dans un troisième terminal, lancer l'interface MLflow à la racine du projet puis ouvrir l'expérience `heart-xai`.

```powershell
.\.venv\Scripts\python.exe -m mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

[Ouvrir MLflow](http://127.0.0.1:5000).

## Déroulement du pipeline

1. **Données.** Le fichier Cleveland contient 303 observations, 13 entrées et une cible `num`. On transforme `num > 0` en classe positive. Les `?` deviennent des valeurs manquantes gérées nativement par XGBoost. Le split stratifié sépare entraînement, référence SHAP et test. Les codes catégoriels d'origine sont conservés pour garder une entrée numérique commune. Le modèle peut donc apprendre des coupures sur ces codes, une limite de cette représentation.
2. **Entraînement.** XGBoost apprend sur le premier lot. MLflow trace paramètres, empreinte du fichier de données, métriques du test, modèle et explainer. Le modèle reçoit une version dans le Registry. L'explainer est enregistré avec le modèle sous le même identifiant de run, qui permet de retrouver la paire exacte. Avec les versions épinglées, la sérialisation native SHAP échoue sur le `TreeEnsemble` de XGBoost. Le pipeline enregistre donc le `TreeExplainer` avec Cloudpickle comme artefact MLflow. Charger cet artefact uniquement depuis le stockage de confiance du projet. Le résumé global classe les variables selon leur moyenne de `|SHAP|` sur le lot de référence.
3. **Prédiction.** FastAPI charge la paire du dernier run terminé au démarrage. Pour fixer une version, définir `$env:HEART_RUN_ID = "<run_id>"` avant de lancer l'API ou le monitoring. Le rapport accepte aussi `--run-id <run_id>`. `/predict` fournit la probabilité de la classe positive, la classe au seuil 0,5, le run et les trois contributions les plus fortes en valeur absolue. Un SHAP positif pousse le score du modèle vers la classe 1. Les contributions et la valeur de base sont en log-odds. Avec toutes les contributions, on retrouve la probabilité en appliquant la sigmoïde à leur somme avec la valeur de base. `ca` et `thal` acceptent `null`.
4. **CI.** GitHub Actions entraîne le modèle sur un stockage MLflow temporaire. Le test vérifie les valeurs SHAP après rechargement, l'ordre du top 3 et la cohérence entre la somme des contributions et la probabilité. Deux autres tests couvrent l'API et le monitoring.
5. **Monitoring.** Le scénario témoin compare les SHAP de référence au lot de test intact. Le scénario perturbé modifie `thalach` et `oldpeak` dans une copie du lot, puis recalcule les SHAP. Les CSV donnent le PSI et le test KS par variable. Les rapports Evidently montrent la dérive des contributions et la performance sur le lot intact.

## Lire les résultats

| Fichier ou artefact | Contenu |
|---|---|
| MLflow · `global/summary.png` | Importance globale des variables |
| MLflow · `reference/local_example.json` | Contributions complètes pour un exemple |
| `reports/control_psi_ks.csv` | Comparaison avec le lot témoin |
| `reports/shifted_psi_ks.csv` | Comparaison après perturbation |
| `reports/shap_drift.html` | Visualisation Evidently des distributions SHAP |
| `reports/holdout_performance.html` | Métriques Evidently sur le test étiqueté |
| `reports/performance.json` | AUC, accuracy et F1 avec le run correspondant |

Le seuil PSI de 0,25 est une convention de démonstration. Le test KS utilise une correction de Bonferroni sur les 13 variables. Avec de petits lots et des valeurs SHAP pouvant se répéter, les alertes servent à examiner un changement. Evidently applique ses propres tests par défaut, ce qui peut produire des alertes différentes des CSV. L'expérience illustre la détection d'une dérive des explications. Établir qu'elle précède une baisse réelle de performance demanderait des données longitudinales étiquetées.

## Confidentialité, traçabilité et conformité

Le dataset pédagogique public suffit pour la démonstration. Pour un usage clinique, documenter les bases légales et exigences réglementaires applicables avec les responsables compétents. Restreindre l'accès au stockage et aux journaux, fixer une durée de conservation et limiter les données enregistrées aux informations nécessaires à l'audit. Le prototype stocke des entrées Cleveland publiques à des fins de reproductibilité. En exploitation, un identifiant d'événement et la version du modèle permettent de relier une prédiction à son modèle, son explainer et sa configuration. Évaluer la généralisation, la calibration et les écarts de performance entre sous-groupes avant tout usage clinique. Une contribution SHAP décrit le comportement du modèle sur une entrée. Elle ne permet pas d'établir une cause médicale.

## Source des données

Janosi, A., Steinbrunn, W., Pfisterer, M. et Detrano, R. (1989). *Heart Disease*. UCI Machine Learning Repository, DOI 10.24432/C52P4X, CC BY 4.0. Sous-ensemble Cleveland, fichier original inchangé. La conversion de la cible et la gestion des valeurs manquantes sont réalisées en mémoire. [Source UCI](https://doi.org/10.24432/C52P4X) · [Licence](https://creativecommons.org/licenses/by/4.0/).

## Dépôt GitHub

Créer un dépôt vide dans GitHub puis remplacer l'URL dans `git remote add origin`. Exécuter ces commandes depuis la racine du projet.

```powershell
git init
git add .
git commit -m "Add explainable heart disease MLOps pipeline"
git branch -M main
git remote add origin https://github.com/TON-COMPTE/heart-mlops.git
git push -u origin main
```

L'onglet **Actions** affiche la vérification après le push. Les résultats locaux sont reproductibles avec les commandes du README et les fichiers SQLite, artefacts MLflow et rapports générés sont ignorés par Git.
