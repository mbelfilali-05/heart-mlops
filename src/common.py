"""Schéma, accès MLflow et calcul SHAP partagés par les points d'entrée."""

import os
from dataclasses import dataclass
from pathlib import Path

import cloudpickle
import mlflow
import mlflow.xgboost
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "data" / "processed.cleveland.data"
EXPERIMENT = "heart-xai"
FEATURES = (
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal",
)


def load_data(path=DATA_FILE):
    data = pd.read_csv(path, header=None, names=[*FEATURES, "num"],
                       na_values="?", dtype=float)
    if data.empty or not data["num"].isin([0, 1, 2, 3, 4]).all():
        raise ValueError("La source Cleveland doit fournir une cible num entre 0 et 4.")
    return data.loc[:, list(FEATURES)], data["num"].gt(0).astype(int)


def configure_tracking():
    default_uri = f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", default_uri))


def resolve_run(run_id=None):
    configure_tracking()
    run_id = run_id or os.environ.get("HEART_RUN_ID")
    if run_id:
        return run_id
    experiment = mlflow.get_experiment_by_name(EXPERIMENT)
    if experiment is None:
        raise RuntimeError("Exécutez d'abord python train.py.")
    runs = mlflow.search_runs(
        [experiment.experiment_id],
        filter_string="attributes.status = 'FINISHED'",
        order_by=["attributes.start_time DESC"],
        max_results=1,
        output_format="list",
    )
    if not runs:
        raise RuntimeError("Aucun entraînement terminé. Exécutez python train.py.")
    return runs[0].info.run_id


@dataclass
class Assets:
    run_id: str
    model: object
    explainer: object


def load_assets(run_id=None):
    run_id = resolve_run(run_id)
    model = mlflow.xgboost.load_model(f"runs:/{run_id}/model")
    explainer_path = mlflow.artifacts.download_artifacts(
        artifact_uri=f"runs:/{run_id}/explainer/tree_explainer.pkl",
    )
    # Le stockage MLflow doit être contrôlé, car pickle exécute du code au chargement.
    with Path(explainer_path).open("rb") as file:
        explainer = cloudpickle.load(file)
    return Assets(run_id, model, explainer)


def load_run_table(run_id, artifact_path):
    client = mlflow.MlflowClient()
    experiment_id = client.get_run(run_id).info.experiment_id
    return client.load_table(experiment_id, artifact_path, run_ids=[run_id])


def explain(explainer, rows):
    """Contributions signées en log-odds, dans l'ordre des 13 variables."""
    return np.asarray(explainer.shap_values(rows), dtype=float)


def top_indices(values, n=3):
    return np.argsort(-np.abs(values), axis=-1, kind="stable")[..., :n]
