"""Evaluate probability forecasts and fit calibration on an earlier cohort."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score

from pitch9.data import TARGET


def clip_probabilities(probabilities):
    return np.clip(np.asarray(probabilities, dtype=float), 1e-6, 1 - 1e-6)


def log_odds(probabilities):
    p = clip_probabilities(probabilities)
    return np.log(p / (1 - p)).reshape(-1, 1)


def fit_calibrator(y, probabilities):
    model = LogisticRegression(C=100.0)
    model.fit(log_odds(probabilities), y)

    def calibrate(probability):
        return model.predict_proba(log_odds(probability))[:, 1]

    return calibrate


def score(y, probability):
    observed = np.asarray(y)
    forecast = clip_probabilities(probability)
    base_rate = float(observed.mean())
    if base_rate in (0, 1):
        raise ValueError("Brier Skill Score requires both classes in the validation cohort.")
    brier = float(np.mean((forecast - observed) ** 2))
    return {
        "rows": len(observed),
        "event_rate": base_rate,
        "mean_probability": forecast.mean(),
        "brier": brier,
        "bss": 1 - brier / (base_rate * (1 - base_rate)),
        "roc_auc": roc_auc_score(observed, forecast),
        "log_loss": log_loss(observed, forecast),
    }


def reliable_bins(y, probability, bins=10):
    probability = clip_probabilities(probability)
    table = pd.DataFrame({"actual": np.asarray(y), "prediction": probability})
    table["bin"] = np.minimum((probability * bins).astype(int), bins - 1)
    return table.groupby("bin").agg(
        rows=("actual", "size"), observed_rate=("actual", "mean"), mean_prediction=("prediction", "mean")
    ).reset_index()


def save_scores(holdout, forecasts, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    measures, calibration = [], []
    for name, prediction in forecasts.items():
        measures.append({"model": name, **score(holdout[TARGET], prediction)})
        calibration.append(reliable_bins(holdout[TARGET], prediction).assign(model=name))
    report = pd.DataFrame(measures)
    report.to_csv(out_dir / "validation.csv", index=False)
    pd.concat(calibration, ignore_index=True).to_csv(out_dir / "reliability.csv", index=False)
    return report.sort_values("bss", ascending=False)
