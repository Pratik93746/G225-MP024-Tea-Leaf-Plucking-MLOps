"""Predict kg_per_worker for every row of holdout_features.csv with the @champion model.

Run it:  PYTHONPATH=src python -m mp024.predict_holdout   (after mp024.monitoring)
"""
from __future__ import annotations

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd

from mp024.config import load_params, resolve
from mp024.modeling import feature_columns, load_and_clean
from mp024.train import start_tracking


def predict_holdout(params: dict | None = None) -> pd.DataFrame:
    params = params or load_params()
    start_tracking(params)
    data = load_and_clean(params)
    holdout = data["holdout"]
    ml = params["mlflow"]

    try:
        champion = mlflow.sklearn.load_model(f"models:/{ml['registered_model_name']}@{ml['champion_alias']}")
    except Exception:
        import joblib
        champion = joblib.load(resolve(params["paths"]["model_path"]))
    prediction = np.clip(champion.predict(holdout[feature_columns(params)]), 0, None)

    out = pd.DataFrame({params["data"]["id_column"]: holdout[params["data"]["id_column"]], "prediction": prediction.round(4)})
    original_ids = pd.read_csv(resolve(params["paths"]["holdout_csv"]))[params["data"]["id_column"]]
    out = out.set_index(params["data"]["id_column"]).loc[original_ids].reset_index()   # keep the file's own row order

    assert len(out) == len(original_ids) and out["record_id"].is_unique, "every holdout record needs exactly one prediction"
    assert out["prediction"].notna().all()
    path = resolve(params["paths"]["predictions_path"])
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    print(f"saved {len(out)} predictions -> {path}")
    return out


if __name__ == "__main__":
    predict_holdout()
