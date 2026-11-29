"""Two months later: drift monitoring, per-group error, retrain v2, and the client's promotion rule.

1. PSI (Population Stability Index) of every numeric column: cleaned train.csv vs later.csv, 10 bins.
2. v1's MAE on later.csv, separately for each `section`.
3. v2 = same recipe as v1, trained on cleaned train + the FIRST 70% of later.csv (sorted by date).
   v1 and v2 are compared on the LAST 30% of later.csv.
4. Promote v2 only if its MAE is at least 15% lower than v1's.

Run it:  PYTHONPATH=src python -m mp024.monitoring   (after mp024.train)
"""
from __future__ import annotations

import json

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow import MlflowClient

from mp024.config import load_params, resolve, sha256_of_file
from mp024.modeling import build_pipeline, feature_columns, load_and_clean, mae, save_champion, split_later_by_date
from mp024.train import start_tracking

EPS = 1e-6  # keeps log() finite when a bin is empty


def psi(expected: pd.Series, actual: pd.Series, bins: int = 10) -> float:
    """Population Stability Index of ``actual`` against ``expected`` (the reference, here cleaned train.csv).

    Bin edges are the deciles of ``expected`` (so each bin holds ~10% of it); the outer edges are
    opened to -inf/+inf so values outside the training range land in the first/last bin.
        PSI = sum_over_bins (actual% - expected%) * ln(actual% / expected%)
    Rule of thumb: < 0.1 stable, 0.1-0.25 some drift, > 0.25 big drift.
    """
    exp = pd.Series(expected).dropna().to_numpy(dtype=float)
    act = pd.Series(actual).dropna().to_numpy(dtype=float)
    edges = np.unique(np.quantile(exp, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    exp_share = np.histogram(exp, bins=edges)[0] / len(exp)
    act_share = np.histogram(act, bins=edges)[0] / len(act)
    exp_share, act_share = np.clip(exp_share, EPS, None), np.clip(act_share, EPS, None)
    return float(np.sum((act_share - exp_share) * np.log(act_share / exp_share)))


def mae_by_group(frame: pd.DataFrame, prediction: np.ndarray, group_col: str, target: str) -> dict[str, float]:
    errors = (frame[target].to_numpy() - np.asarray(prediction)).__abs__()
    return {str(g): float(errors[(frame[group_col] == g).to_numpy()].mean()) for g in sorted(frame[group_col].unique())}


def promotion_decision(mae_v1: float, mae_v2: float, min_improvement: float) -> tuple[str, float]:
    """The client's rule: promote v2 only if its MAE is at least ``min_improvement`` (15%) lower than v1's."""
    improvement = (mae_v1 - mae_v2) / mae_v1
    return ("promote" if improvement >= min_improvement else "keep"), float(improvement)


def run_monitoring(params: dict | None = None) -> dict:
    params = params or load_params()
    start_tracking(params)
    data = load_and_clean(params)
    train, later = data["train"], data["later"]
    d, mon, ml = params["data"], params["monitoring"], params["mlflow"]
    features, target, group_col = feature_columns(params), d["target"], d["group_column"]
    reg_name, alias = ml["registered_model_name"], ml["champion_alias"]
    client = MlflowClient()
    train_sha = sha256_of_file(resolve(params["paths"]["train_csv"]))
    later_sha = sha256_of_file(resolve(params["paths"]["later_csv"]))

    # ---- 1. PSI per numeric column ----------------------------------------------------------
    psi_values = {c: psi(train[c], later[c], mon["psi_bins"]) for c in d["numeric_features"]}
    most_drifted = max(psi_values, key=psi_values.get)

    # ---- 2. v1 on later.csv, per section ----------------------------------------------------
    v1_version = client.get_model_version_by_alias(reg_name, alias)    # champion is v1 at this point
    v1_model = mlflow.sklearn.load_model(f"models:/{reg_name}/{v1_version.version}")
    v1_candidate = client.get_model_version(reg_name, v1_version.version).tags.get("candidate")
    cfg = next(c for c in params["training"]["candidates"] if c["name"] == v1_candidate)
    group_mae = mae_by_group(later, v1_model.predict(later[features]), group_col, target)
    worst_group = max(group_mae, key=group_mae.get)
    mae_v1_all_later = mae(later[target], v1_model.predict(later[features]))

    # ---- 3. retrain v2 on train + first 70% of later; compare on the last 30% ----------------
    later_first, later_check = split_later_by_date(later, mon["later_train_fraction"])
    train_v2 = pd.concat([train, later_first], ignore_index=True)
    v2_model = build_pipeline(cfg, params).fit(train_v2[features], train_v2[target])
    mae_v1_check = mae(later_check[target], v1_model.predict(later_check[features]))
    mae_v2_check = mae(later_check[target], v2_model.predict(later_check[features]))

    # ---- 4. the client's promotion rule ------------------------------------------------------
    decision, improvement = promotion_decision(mae_v1_check, mae_v2_check, mon["promotion_min_improvement"])

    # ---- log everything to MLflow (every run carries data_sha256) -----------------------------
    with mlflow.start_run(run_name="monitoring_v1_on_later") as run:
        mlflow.log_param("data_sha256", train_sha)
        mlflow.log_param("later_sha256", later_sha)
        mlflow.log_param("stage", "monitoring")
        mlflow.log_param("most_drifted_feature", most_drifted)
        mlflow.log_param("worst_served_group", worst_group)
        mlflow.log_metrics({f"psi_{c}": v for c, v in psi_values.items()})
        mlflow.log_metrics({f"mae_v1_later_{g.replace(' ', '_')}": v for g, v in group_mae.items()})
        mlflow.log_metric("mae_v1_later_all", mae_v1_all_later)
        monitoring_run_id = run.info.run_id

    with mlflow.start_run(run_name=f"v2_retrain_{cfg['name']}") as run:
        mlflow.log_param("data_sha256", train_sha)
        mlflow.log_param("later_sha256", later_sha)
        mlflow.log_param("stage", "v2_retrain")
        mlflow.log_param("train_rows", len(train_v2))
        mlflow.log_param("check_rows", len(later_check))
        mlflow.log_params({f"cfg_{k}": v for k, v in cfg.items()})
        mlflow.log_metrics({"mae_v1_on_check": mae_v1_check, "mae_v2_on_check": mae_v2_check,
                            "mae_improvement_pct": improvement * 100})
        mlflow.log_param("decision", decision)
        mlflow.sklearn.log_model(v2_model, name="model", serialization_format="cloudpickle")
        v2_run_id = run.info.run_id
    v2_version = mlflow.register_model(f"runs:/{v2_run_id}/model", reg_name)        # version 2
    client.set_model_version_tag(reg_name, v2_version.version, "candidate", cfg["name"])
    client.set_model_version_tag(reg_name, v2_version.version, "decision", decision)

    if decision == "promote":
        client.set_registered_model_alias(reg_name, alias, v2_version.version)
        champion_version, champion_model, champion_run = int(v2_version.version), v2_model, v2_run_id
    else:
        champion_version, champion_model, champion_run = int(v1_version.version), v1_model, v1_version.run_id
    save_champion(champion_model, {"registered_model": reg_name, "version": champion_version,
                                   "run_id": champion_run, "candidate": cfg["name"]}, params)

    result = {
        "psi": {c: round(v, 6) for c, v in psi_values.items()},
        "most_drifted_feature": most_drifted,
        "mae_by_group": {g: round(v, 6) for g, v in group_mae.items()},
        "worst_served_group": worst_group,
        "mae_v1_on_later_all_rows": round(mae_v1_all_later, 6),
        "mae_v1_on_check": round(mae_v1_check, 6),
        "mae_v2_on_check": round(mae_v2_check, 6),
        "improvement": round(improvement, 6),
        "required_improvement": mon["promotion_min_improvement"],
        "decision": decision,
        "champion_version": champion_version,
        "v1_version": int(v1_version.version), "v2_version": int(v2_version.version),
        "v1_run_id": v1_version.run_id, "v2_run_id": v2_run_id, "monitoring_run_id": monitoring_run_id,
        "check_rows": len(later_check), "v2_training_rows": len(train_v2),
        "check_window": [str(later_check["date"].min()), str(later_check["date"].max())],
    }
    out = resolve(params["paths"]["monitoring_path"])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    res = run_monitoring()
    print(json.dumps(res, indent=2))
