# Heart MLOps · Prédiction cardiaque explicable

Mini-projet MLOps et Cloud Computing · ENSAM Rabat

Un pipeline local entraîne un modèle XGBoost sur le jeu UCI Cleveland, sert ses prédictions avec FastAPI et explique chaque résultat avec TreeSHAP. Le modèle et son explainer sont enregistrés dans le même run MLflow. Le monitoring compare les distributions des contributions SHAP entre un lot de référence et un lot soumis à une dérive simulée.

| Fonction | Ce que la démonstration permet de vérifier |
|---|---|
| Traçabilité | Le `run_id` renvoyé par l’API relie une prédiction au modèle, à l’explainer, aux paramètres et à l’empreinte du jeu de données. |
| Explicabilité | Le graphique global classe les variables par contribution absolue moyenne. L’API donne les trois contributions signées les plus fortes pour une observation. |
| Surveillance | Les rapports comparent un scénario témoin et un scénario perturbé à l’aide du PSI et du test de Kolmogorov–Smirnov (KS). |
| Reproductibilité | Le jeu de données est inclus, les dépendances principales sont épinglées et les étapes d’entraînement, de test et de monitoring peuvent être reproduites après clonage. |

## Démarrage rapide

Depuis la page GitHub du projet, copier l’URL HTTPS via **Code**, puis lancer les commandes ci-dessous en remplaçant l’exemple par l’URL du dépôt. Le nom après l’URL fixe le dossier de destination. Si le dépôt est privé, le compte GitHub utilisé doit y avoir accès.

```bash
git clone https://github.com/COMPTE/DEPOT.git heart-mlops
cd heart-mlops
```
 Utiliser **Python 3.12**. L’installation des dépendances nécessite une connexion Internet. Le pipeline s’exécute localement, sans compte MLflow ni clé API.

### Windows · PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe train.py
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m monitoring.drift_report
```

Si Python 3.12 est géré par `uv`, la première commande peut être remplacée par `uv venv --python 3.12 --seed .venv`.

### Linux et macOS

```bash
python3.12 -m venv .venv
./.venv/bin/python -m pip install -r requirements.txt
./.venv/bin/python train.py
./.venv/bin/python -m pytest -q
./.venv/bin/python -m monitoring.drift_report
```

L’entraînement crée un run dans `mlflow.db` et affiche son identifiant. Les tests doivent se terminer avec `3 passed`. La dernière commande génère les rapports dans `reports/`. Les fichiers générés sont ignorés par Git et recréés à partir du code et des données du dépôt.

## Parcours de démonstration

### 1. Examiner le run dans MLflow

Garder le terminal ouvert après avoir lancé la commande correspondant au système.

```powershell
.\.venv\Scripts\python.exe -m mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

```bash
./.venv/bin/python -m mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

Ouvrir [MLflow](http://127.0.0.1:5000), sélectionner **heart-xai**, puis ouvrir le run affiché par `train.py`. Vérifier les métriques et, dans **Artifacts**, ouvrir `global/summary.png`. Le fichier `explainer/tree_explainer.pkl` est l’explainer sauvegardé avec ce run. Le modèle `heart-xgboost` figure aussi dans **Models**.

### 2. Envoyer une prédiction à l’API

Ouvrir un deuxième terminal à la racine du projet et lancer la commande correspondant au système.

```powershell
.\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000
```

```bash
./.venv/bin/python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Dans [Swagger](http://127.0.0.1:8000/docs), ouvrir **POST /predict → Try it out**, coller le contenu de [examples/patient.json](examples/patient.json) puis cliquer sur **Execute**. La réponse attendue est HTTP 200 avec `probability`, `prediction`, trois contributions dans `top_3` et le même `run_id` que celui affiché par l’entraînement. L’API charge le dernier run terminé au démarrage. Après un nouvel entraînement, redémarrer Uvicorn pour servir le nouveau run.

### 3. Consulter le monitoring

| Fichier généré | Contenu |
|---|---|
| `reports/shap_drift.html` | Rapport Evidently sur les distributions SHAP |
| `reports/control_psi_ks.csv` | PSI et KS sur le scénario témoin |
| `reports/shifted_psi_ks.csv` | PSI et KS après modification des entrées |
| `reports/holdout_performance.html` | Rapport Evidently sur le jeu de test intact |
| `reports/performance.json` | AUC, accuracy, F1 et identifiant du run |

## Architecture et choix techniques

```mermaid
flowchart TD
    A["UCI Cleveland"] --> B["Entraînement XGBoost et TreeSHAP"]
    B --> C["MLflow et SQLite"]
    C --> D["FastAPI · Prédiction expliquée"]
    C --> E["PSI, KS et rapports Evidently"]
```

- **Données et évaluation.** Le dataset contient 303 observations réparties en trois lots stratifiés de 181, 61 et 61 observations pour l’entraînement, la référence SHAP et le test. La classe positive correspond à `num > 0`. XGBoost gère les valeurs manquantes. Les variables catégorielles conservent les codes numériques du jeu d’origine.
- **Explications.** TreeSHAP attribue des contributions signées au score de chaque observation. La sigmoïde de la valeur de base augmentée des **13 contributions** redonne la probabilité. Le top 3 est trié par valeur absolue. Le résumé global agrège la valeur absolue des contributions sur le lot de référence.
- **Versionnement.** Le modèle est enregistré dans le registre MLflow. L’explainer est sérialisé avec Cloudpickle et conservé comme artefact du même run. L’API recharge la paire depuis ce stockage local de confiance. La variable `HEART_RUN_ID` permet de fixer un run précis.
- **Dérive.** Le scénario perturbé diminue `thalach` et augmente `oldpeak` sur une copie du lot de test. Le PSI mesure l’écart entre des fréquences par intervalle. Le test KS compare les distributions cumulées et applique une correction de Bonferroni sur les 13 variables. Le seuil PSI de 0,25 sert à cette démonstration. Evidently applique ses propres tests par défaut.
- **Tests et CI.** Les tests vérifient la stabilité des contributions et du classement après rechargement, la cohérence entre SHAP et la probabilité, la réponse de l’API et la détection d’une dérive simulée. Le workflow GitHub Actions exécute la suite pytest sous Ubuntu avec Python 3.11 à chaque push et pull request.

## Résultats observés

Sur une exécution locale Windows, le modèle obtient sur les 61 observations de test une **ROC AUC de 0,909**, une **accuracy de 80,3 %** et un **F1 de 0,778**. Pour la requête exemple, l’API renvoie **18,77 %** pour la classe positive et une décision de classe 0 au seuil de 0,50. `thal` (−0,919) et `ca` (−0,883) diminuent le score, tandis que `cp` (+0,740) l’augmente.

Dans le scénario simulé, **PSI et KS signalent tous deux `oldpeak` et `thalach`**. Les chiffres peuvent varier selon l’environnement d’exécution. Le [rapport du projet](RAPPORT.md) présente une exécution de référence sous Linux.

## Limites du prototype

Les résultats portent sur un petit jeu de données public et une dérive simulée. Une alerte SHAP indique un changement dans les contributions du modèle. Mesurer une dégradation de performance demande des observations récentes étiquetées. Les valeurs SHAP décrivent le comportement du modèle sur ses entrées. Toute utilisation clinique demanderait une validation externe, une évaluation de la calibration et des sous-groupes, et des règles d’accès et de conservation adaptées aux données de santé.

## Fichiers principaux

| Fichier | Rôle |
|---|---|
| [train.py](train.py) | Entraînement, évaluation et journalisation MLflow |
| [app.py](app.py) | Validation des entrées et prédiction expliquée |
| [monitoring/drift_report.py](monitoring/drift_report.py) | Simulation et rapports PSI, KS et Evidently |
| [tests/test_shap_consistency.py](tests/test_shap_consistency.py) | Tests de cohérence, d’API et de monitoring |
| [.github/workflows/ci.yml](.github/workflows/ci.yml) | Vérification automatique des tests sous Ubuntu |

## Source des données

Janosi, A., Steinbrunn, W., Pfisterer, M. et Detrano, R. (1989). *Heart Disease*. UCI Machine Learning Repository. Le fichier original du sous-ensemble Cleveland est fourni dans `data/processed.cleveland.data`. [Dataset UCI](https://doi.org/10.24432/C52P4X) · [Licence CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
