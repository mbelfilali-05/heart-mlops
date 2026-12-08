"""Entraîne XGBoost et logue le modèle, l'explainer et les références dans MLflow."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cloudpickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import shap
from mlflow.models import infer_signature
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from src.common import DATA_FILE, EXPERIMENT, FEATURES, configure_tracking, explain, load_data

SEED = 42
MODEL_PARAMS = {
    "n_estimators": 100, "max_depth": 3, "learning_rate": 0.05,
    "subsample": 0.85, "colsample_bytree": 0.9, "n_jobs": 1,
    "random_state": SEED, "eval_metric": "logloss",
}


def evaluate(model, rows, labels):
    probabilities = model.predict_proba(rows)[:, 1]
    decisions = probabilities >= 0.5
    return {
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "accuracy": float(accuracy_score(labels, decisions)),
        "f1": float(f1_score(labels, decisions)),
    }


def train(data_path=DATA_FILE):
    data_path = Path(data_path)
    rows, labels = load_data(data_path)
    train_rows, other_rows, train_labels, other_labels = train_test_split(
        rows, labels, test_size=0.40, stratify=labels, random_state=SEED,
    )
    reference_rows, test_rows, _, test_labels = train_test_split(
        other_rows, other_labels, test_size=0.50, stratify=other_labels, random_state=SEED,
    )
    model = XGBClassifier(**MODEL_PARAMS).fit(train_rows, train_labels)
    explainer = shap.TreeExplainer(model.get_booster(), model_output="raw")
    reference_values = explain(explainer, reference_rows)
    reference_shap = pd.DataFrame(reference_values, columns=list(FEATURES))
    global_importance = reference_shap.abs().mean().sort_values(ascending=False)
    scores = evaluate(model, test_rows, test_labels)

    configure_tracking()
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name="xgboost-treeshap") as run:
        mlflow.log_params({
            **MODEL_PARAMS, "train_size": len(train_rows),
            "reference_size": len(reference_rows), "test_size": len(test_rows),
            "decision_threshold": 0.5, "shap_scale": "log_odds",
            "data_sha256": hashlib.sha256(data_path.read_bytes()).hexdigest(),
        })
        mlflow.log_metrics(scores)
        with TemporaryDirectory() as directory:
            explainer_path = Path(directory) / "tree_explainer.pkl"
            with explainer_path.open("wb") as file:
                cloudpickle.dump(explainer, file)
            mlflow.log_artifact(str(explainer_path), artifact_path="explainer")
        mlflow.log_table(reference_shap, "reference/shap.json")
        mlflow.log_table(reference_rows.reset_index(drop=True), "reference/inputs.json")
        mlflow.log_table(test_rows.assign(target=test_labels).reset_index(drop=True),
                         "reference/holdout.json")
        mlflow.log_dict(global_importance.to_dict(), "global/mean_abs_shap.json")
        figure, axis = plt.subplots(figsize=(8, 5), layout="constrained")
        global_importance.sort_values().plot.barh(ax=axis, color="#11767d")
        axis.set_xlabel("Moyenne de |SHAP| (log-odds)")
        axis.set_title("Importance globale sur le lot de référence")
        mlflow.log_figure(figure, "global/summary.png")
        plt.close(figure)

        sample = reference_rows.iloc[[0]]
        mlflow.log_dict({
            "base_value": float(np.asarray(explainer.expected_value).item()),
            "probability": float(model.predict_proba(sample)[0, 1]),
            "shap": dict(zip(FEATURES, reference_values[0].tolist())),
        }, "reference/local_example.json")
        mlflow.xgboost.log_model(
            model, artifact_path="model", registered_model_name="heart-xgboost",
            model_format="ubj",
            signature=infer_signature(train_rows, model.predict(train_rows)),
            pip_requirements=["xgboost==2.1.4", "numpy==1.26.4", "pandas==2.2.3",
                              "scikit-learn==1.6.1"],
        )
        print(json.dumps({"run_id": run.info.run_id, **scores}, indent=2))
        return run.info.run_id


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DATA_FILE)
    train(parser.parse_args().data)
