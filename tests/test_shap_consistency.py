"""Le CI entraîne une fois et vérifie les artefacts réellement rechargés."""

import json

import numpy as np
import pytest
from fastapi.testclient import TestClient
from scipy.special import expit

from app import app
from monitoring.drift_report import drift_statistics
from src.common import FEATURES, ROOT, explain, load_assets, load_run_table, top_indices
from train import train


@pytest.fixture(scope="module")
def run_id(tmp_path_factory):
    workspace = tmp_path_factory.mktemp("tracking")
    with pytest.MonkeyPatch.context() as patch:
        patch.chdir(workspace)
        patch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{(workspace / 'test.db').as_posix()}")
        run_id = train()
        patch.setenv("HEART_RUN_ID", run_id)
        yield run_id


def test_shap_values_and_rank_survive_reload(run_id):
    assets = load_assets(run_id)
    inputs = load_run_table(run_id, "reference/inputs.json")
    expected = load_run_table(run_id, "reference/shap.json")
    actual = explain(assets.explainer, inputs.loc[:, list(FEATURES)])

    np.testing.assert_allclose(actual, expected.to_numpy(), rtol=1e-5, atol=1e-6)
    np.testing.assert_array_equal(top_indices(actual), top_indices(expected.to_numpy()))
    baseline = float(np.asarray(assets.explainer.expected_value).item())
    np.testing.assert_allclose(
        expit(baseline + actual.sum(axis=1)), assets.model.predict_proba(inputs)[:, 1],
        rtol=1e-5, atol=1e-6,
    )


def test_predict_returns_signed_top_three(run_id):
    payload = json.loads((ROOT / "examples" / "patient.json").read_text(encoding="utf-8"))
    with TestClient(app) as client:
        assert client.get("/health").json()["run_id"] == run_id
        response = client.post("/predict", json=payload)
        assert client.post("/predict", json={"age": 57}).status_code == 422

    assert response.status_code == 200
    assert response.json()["run_id"] == run_id
    assert 0 < response.json()["probability"] < 1
    assert response.json()["shap_scale"] == "log_odds"
    values = [abs(item["shap_value"]) for item in response.json()["top_3"]]
    assert len(values) == 3 and values == sorted(values, reverse=True)


def test_drift_control_and_large_shift(run_id):
    reference = load_run_table(run_id, "reference/shap.json")
    shifted = reference.copy()
    shifted["thalach"] += 10
    control = drift_statistics(reference, reference)
    result = drift_statistics(reference, shifted).set_index("feature")

    np.testing.assert_allclose(control["psi"], 0)
    assert bool(result.loc["thalach", "psi_alert"])
    assert bool(result.loc["thalach", "ks_alert"])
