"""Stage 4 – Drift monitoring, per-section MAE, and v2 retraining evaluation.

Ops Lead: Ashirwad Sahu (S24CSEU1363), Group G225
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error

from mp024.config import load_params, resolve

# NOTE: mp024.modeling is imported lazily inside run_monitoring() so that
# test collection can import compute_psi without triggering the sklearn.ensemble
# top-level import (which loads Cython DLLs that may be blocked in some envs).


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def compute_psi(ref: pd.Series, cur: pd.Series, bins: int = 10) -> float:
    """Population Stability Index using *bins* equal-width bins.

    Args:
        ref: Reference distribution (e.g. cleaned train).
        cur: Current distribution (e.g. cleaned later).
        bins: Number of equal-width bins (default 10, per assignment).

    Returns:
        PSI as a float.  PSI < 0.1 = stable, 0.1–0.2 = slight shift,
        > 0.2 = significant shift.
    """
    ref = ref.dropna()
    cur = cur.dropna()
    min_val = float(min(ref.min(), cur.min()))
    max_val = float(max(ref.max(), cur.max()))
    # Extend slightly so boundary values are captured in an interior bin
    edges = np.linspace(min_val - 1e-9, max_val + 1e-9, bins + 1)
    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)
    # Replace zero-count bins with a small constant to avoid log(0)
    ref_pct = np.where(ref_counts == 0, 0.001, ref_counts / len(ref))
    cur_pct = np.where(cur_counts == 0, 0.001, cur_counts / len(cur))
    return float(np.sum((ref_pct - cur_pct) * np.log(ref_pct / cur_pct)))


def run_monitoring(params: dict | None = None) -> dict:
    """Run the full monitoring workflow and persist results.

    Steps
    -----
    1. Load and clean train + later data.
    2. Compute PSI for every numeric column (10 bins, train = reference).
    3. Identify the most-drifted column.
    4. Evaluate v1 (champion) on later.csv: overall MAE and per-section MAE.
    5. Identify the worst-served section.
    6. Split later.csv by date (70 / 30).
    7. Retrain v2 (same champion recipe) on train + first 70 % of later.
    8. Evaluate both v1 and v2 on the last 30 % of later.
    9. Apply the 15 % improvement rule; record promotion decision.
    10. Write results to reports/monitoring.json.

    Returns:
        dict of all computed monitoring metrics.
    """
    # Lazy imports to avoid blocking sklearn.ensemble DLLs at collection time
    from mp024.modeling import (  # noqa: PLC0415
        build_pipeline,
        feature_columns,
        load_and_clean,
        split_later_by_date,
    )

    warnings.filterwarnings("ignore")
    params = params or load_params()
    mon = params["monitoring"]
    psi_bins: int = int(mon["psi_bins"])
    later_frac: float = float(mon["later_train_fraction"])
    promo_threshold: float = float(mon["promotion_min_improvement"])

    # ── 1. Load data ──────────────────────────────────────────────────────────
    data = load_and_clean(params)
    train_clean: pd.DataFrame = data["train"]
    later_clean: pd.DataFrame = data["later"]
    features: list[str] = feature_columns(params)
    target: str = params["data"]["target"]
    group_col: str = params["data"]["group_column"]
    numeric_cols: list[str] = list(params["data"]["numeric_features"])

    # ── 2 & 3. PSI ────────────────────────────────────────────────────────────
    psi_all: dict[str, float] = {}
    for col in numeric_cols:
        psi_all[col] = round(compute_psi(train_clean[col], later_clean[col], psi_bins), 4)

    most_drifted_col: str = max(psi_all, key=psi_all.get)  # type: ignore[arg-type]
    most_drifted_psi: float = psi_all[most_drifted_col]

    # ── 4 & 5. v1 on later.csv ────────────────────────────────────────────────
    v1_model = joblib.load(resolve(params["paths"]["model_path"]))
    later_X = later_clean[features]
    later_y = later_clean[target]
    later_preds = v1_model.predict(later_X)
    later_pred_series = pd.Series(later_preds, index=later_clean.index)

    mae_by_section: dict[str, float] = {}
    for section, grp in later_clean.groupby(group_col):
        sec_preds = later_pred_series.loc[grp.index]
        mae_by_section[str(section)] = round(
            float(mean_absolute_error(grp[target], sec_preds)), 4
        )

    worst_section: str = max(mae_by_section, key=mae_by_section.get)  # type: ignore[arg-type]
    v1_mae_later_overall: float = round(float(mean_absolute_error(later_y, later_preds)), 4)

    # ── 6. Date-based 70/30 split of later ───────────────────────────────────
    later_train_part, later_eval_part = split_later_by_date(later_clean, later_frac)

    # ── 7 & 8. v1 on eval split; v2 retrain + eval ───────────────────────────
    eval_X = later_eval_part[features]
    eval_y = later_eval_part[target]

    eval_preds_v1 = v1_model.predict(eval_X)
    mae_v1_eval: float = round(float(mean_absolute_error(eval_y, eval_preds_v1)), 4)

    # Build v2 using the same recipe as the champion (do NOT save to disk / MLflow)
    model_info: dict = json.loads(
        resolve(params["paths"]["model_info_path"]).read_text(encoding="utf-8")
    )
    champion_name: str = model_info.get("candidate", "ridge_poly2_a10")
    candidates: list[dict] = params["training"]["candidates"]
    champion_cfg = next((c for c in candidates if c["name"] == champion_name), None)
    if champion_cfg is None:
        champion_cfg = {"name": "ridge_poly2_a10", "kind": "ridge", "alpha": 10.0, "poly_degree": 2}

    v2_train = pd.concat([train_clean, later_train_part], ignore_index=True)
    v2_pipe = build_pipeline(champion_cfg, params)
    v2_pipe.fit(v2_train[features], v2_train[target])

    eval_preds_v2 = v2_pipe.predict(eval_X)
    mae_v2_eval: float = round(float(mean_absolute_error(eval_y, eval_preds_v2)), 4)

    # ── 9. Promotion decision ─────────────────────────────────────────────────
    if mae_v1_eval > 0:
        improvement = (mae_v1_eval - mae_v2_eval) / mae_v1_eval
    else:
        improvement = 0.0
    promote: bool = improvement >= promo_threshold
    promotion_decision: str = "promote" if promote else "keep_v1"
    champion_version: str = "v2" if promote else "v1"

    # ── 10. Persist results ───────────────────────────────────────────────────
    result: dict = {
        "group_id": params["ids"]["group_id"],
        "problem_id": params["ids"]["problem_id"],
        "psi_all_columns": psi_all,
        "most_drifted_column": most_drifted_col,
        "most_drifted_psi": most_drifted_psi,
        "v1_mae_by_section": mae_by_section,
        "worst_served_section": worst_section,
        "v1_mae_later_overall": v1_mae_later_overall,
        "later_train_rows": len(later_train_part),
        "later_eval_rows": len(later_eval_part),
        "v1_mae_eval_split": mae_v1_eval,
        "v2_mae_eval_split": mae_v2_eval,
        "improvement_fraction": round(improvement, 4),
        "improvement_pct": round(improvement * 100, 2),
        "promotion_decision": promotion_decision,
        "champion_version": champion_version,
        "v2_champion_recipe": champion_name,
    }

    monitoring_path = resolve(params["paths"]["monitoring_path"])
    monitoring_path.parent.mkdir(parents=True, exist_ok=True)
    monitoring_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    return result


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    result = run_monitoring()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
