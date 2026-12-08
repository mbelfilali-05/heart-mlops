"""Compare les SHAP d'un lot de référence et d'un lot courant simulé."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from evidently.metric_preset import ClassificationPreset, DataDriftPreset
from evidently.pipeline.column_mapping import ColumnMapping
from evidently.report import Report
from scipy.stats import ks_2samp

from src.common import FEATURES, explain, load_assets, load_run_table
from train import evaluate

PSI_THRESHOLD = 0.25
KS_ALPHA = 0.05


def population_stability_index(reference, current, n_bins=5):
    """Utilise des bornes de référence et un pseudo-compte dans chaque classe."""
    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)
    if not (reference.size and current.size
            and np.isfinite(reference).all() and np.isfinite(current).all()):
        raise ValueError("Le PSI requiert deux lots non vides et des SHAP finis.")
    if reference.min() == reference.max():
        value = reference[0]
        reference_counts = np.array([0, reference.size, 0])
        current_counts = np.array([(current < value).sum(), (current == value).sum(),
                                   (current > value).sum()])
    else:
        interior = np.unique(np.quantile(reference, np.arange(1, n_bins) / n_bins))
        edges = np.r_[-np.inf, interior, np.inf]
        reference_counts = np.histogram(reference, bins=edges)[0]
        current_counts = np.histogram(current, bins=edges)[0]
    baseline = reference_counts + 0.5
    shifted = current_counts + 0.5
    baseline /= baseline.sum()
    shifted /= shifted.sum()
    return float(np.sum((shifted - baseline) * np.log(shifted / baseline)))


def drift_statistics(reference, current):
    rows = []
    for feature in FEATURES:
        psi = population_stability_index(reference[feature], current[feature])
        ks = ks_2samp(reference[feature], current[feature], method="asymp")
        adjusted = min(1.0, float(ks.pvalue) * len(FEATURES))
        rows.append({
            "feature": feature, "psi": psi, "ks_statistic": float(ks.statistic),
            "ks_pvalue": float(ks.pvalue), "ks_pvalue_bonferroni": adjusted,
            "psi_alert": psi >= PSI_THRESHOLD, "ks_alert": adjusted < KS_ALPHA,
        })
    return pd.DataFrame(rows).sort_values("psi", ascending=False, ignore_index=True)


def generate_report(output, run_id=None):
    assets = load_assets(run_id)
    reference = load_run_table(assets.run_id, "reference/shap.json")
    holdout = load_run_table(assets.run_id, "reference/holdout.json")
    holdout_rows = holdout.loc[:, list(FEATURES)]
    labels = holdout["target"].astype(int)

    # Perturbations pédagogiques appliquées uniquement au lot courant indépendant.
    shifted_rows = holdout_rows.copy()
    shifted_rows["thalach"] = (shifted_rows["thalach"] - 35).clip(lower=60)
    shifted_rows["oldpeak"] = (shifted_rows["oldpeak"] + 1.5).clip(upper=6.2)
    clean_shap = pd.DataFrame(explain(assets.explainer, holdout_rows), columns=list(FEATURES))
    shifted_shap = pd.DataFrame(explain(assets.explainer, shifted_rows), columns=list(FEATURES))

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    control = drift_statistics(reference, clean_shap)
    shifted = drift_statistics(reference, shifted_shap)
    control.to_csv(output / "control_psi_ks.csv", index=False)
    shifted.to_csv(output / "shifted_psi_ks.csv", index=False)
    drift = Report(metrics=[DataDriftPreset()])
    drift.run(reference_data=reference, current_data=shifted_shap)
    drift.save_html(str(output / "shap_drift.html"))

    # Les vrais labels ne sont exploités que pour les individus non modifiés.
    scores = evaluate(assets.model, holdout_rows, labels)
    performance = holdout[["target"]].copy()
    performance["target"] = labels
    performance["prediction"] = (assets.model.predict_proba(holdout_rows)[:, 1] >= 0.5).astype(int)
    quality = Report(metrics=[ClassificationPreset()])
    quality.run(reference_data=None, current_data=performance,
                column_mapping=ColumnMapping(target="target", prediction="prediction",
                                             pos_label=1))
    quality.save_html(str(output / "holdout_performance.html"))

    scores_summary = json.dumps({"run_id": assets.run_id, "holdout": scores}, indent=2)
    (output / "performance.json").write_text(scores_summary, encoding="utf-8")
    print(f"Run {assets.run_id}")
    print(shifted.head(5).round(4).to_string(index=False))
    print(f"Rapports générés dans {output.resolve()}")
    return control, shifted


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id")
    parser.add_argument("--output", type=Path, default=Path("reports"))
    options = parser.parse_args()
    generate_report(options.output, options.run_id)
