"""Stage 4 – predict_holdout.py: generate predictions/holdout_predictions.csv.

Loads the champion model (v1 unless monitoring promotes v2) and predicts on
data/raw/holdout_features.csv, writing record_id,prediction rows.

Ops Lead: Ashirwad Sahu (S24CSEU1363), Group G225
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd

from mp024.config import load_params, resolve
from mp024.modeling import feature_columns, load_and_clean


def predict_holdout(params: dict | None = None) -> pd.DataFrame:
    """Load champion model, predict on holdout, return DataFrame(record_id, prediction)."""
    params = params or load_params()
    data = load_and_clean(params)
    holdout = data["holdout"]
    features = feature_columns(params)
    id_col: str = params["data"]["id_column"]

    # Determine whether monitoring promoted v2; if so, we need to rebuild v2.
    # For robustness, always use the saved champion (v1) unless monitoring.json
    # explicitly says champion_version == "v2".
    monitoring_path = resolve(params["paths"]["monitoring_path"])
    champion_version = "v1"
    if monitoring_path.exists():
        mon = json.loads(monitoring_path.read_text(encoding="utf-8"))
        champion_version = mon.get("champion_version", "v1")

    if champion_version == "v2":
        # Rebuild v2 on-the-fly (same approach as monitoring.py)
        from mp024.modeling import build_pipeline, split_later_by_date
        import pandas as _pd

        later_frac = float(params["monitoring"]["later_train_fraction"])
        train_clean = data["train"]
        later_clean = data["later"]
        later_train_part, _ = split_later_by_date(later_clean, later_frac)

        model_info = json.loads(
            resolve(params["paths"]["model_info_path"]).read_text(encoding="utf-8")
        )
        champion_name = model_info.get("candidate", "ridge_poly2_a10")
        candidates = params["training"]["candidates"]
        champion_cfg = next((c for c in candidates if c["name"] == champion_name), None)
        if champion_cfg is None:
            champion_cfg = {"name": "ridge_poly2_a10", "kind": "ridge", "alpha": 10.0, "poly_degree": 2}

        v2_train = _pd.concat([train_clean, later_train_part], ignore_index=True)
        model = build_pipeline(champion_cfg, params)
        model.fit(v2_train[features], v2_train[params["data"]["target"]])
    else:
        model = joblib.load(resolve(params["paths"]["model_path"]))

    preds = model.predict(holdout[features])
    df = pd.DataFrame({
        id_col: holdout[id_col].values,
        "prediction": preds.round(4),
    })
    return df


def main() -> None:
    params = load_params()
    df = predict_holdout(params)
    out_path = resolve(params["paths"]["predictions_path"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"Wrote {len(df)} predictions to {out_path}")


if __name__ == "__main__":
    main()
