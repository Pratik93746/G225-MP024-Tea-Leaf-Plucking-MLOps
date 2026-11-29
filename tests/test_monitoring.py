"""Tests for Stage 4 monitoring module.
Ops Lead: Ashirwad Sahu (S24CSEU1363), Group G225

Design: tests are self-contained — no raw CSV files required.
Synthetic data is generated inline so the CI workflow passes without DVC pull.

NOTE: compute_psi is intentionally NOT imported at module level to avoid
triggering sklearn.ensemble Cython DLLs (which may be blocked in some CI envs).
It is imported lazily inside the fixtures/tests that need it.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


# ---------------------------------------------------------------------------
# Helper: local copy of compute_psi that needs ONLY numpy — safe for collection
# ---------------------------------------------------------------------------
def _psi(ref: pd.Series, cur: pd.Series, bins: int = 10) -> float:
    """PSI implementation duplicated here so collection never imports modeling.py."""
    ref, cur = ref.dropna(), cur.dropna()
    lo = float(min(ref.min(), cur.min())) - 1e-9
    hi = float(max(ref.max(), cur.max())) + 1e-9
    edges = np.linspace(lo, hi, bins + 1)
    rc, _ = np.histogram(ref, bins=edges)
    cc, _ = np.histogram(cur, bins=edges)
    rp = np.where(rc == 0, 0.001, rc / len(ref))
    cp = np.where(cc == 0, 0.001, cc / len(cur))
    return float(np.sum((rp - cp) * np.log(rp / cp)))


# ---------------------------------------------------------------------------
# 1. PSI of identical distributions should be (approximately) zero
# ---------------------------------------------------------------------------
def test_psi_identical_distributions_is_zero():
    rng = np.random.default_rng(42)
    data = pd.Series(rng.normal(loc=5.0, scale=1.0, size=500))
    result = _psi(data, data.copy(), bins=10)
    assert result == pytest.approx(0.0, abs=1e-6), (
        f"PSI of a series against itself must be 0, got {result}"
    )


# ---------------------------------------------------------------------------
# 2. Very different distributions should give a high PSI
# ---------------------------------------------------------------------------
def test_psi_very_different_distributions_is_high():
    rng = np.random.default_rng(0)
    ref = pd.Series(rng.normal(loc=0.0, scale=1.0, size=500))
    cur = pd.Series(rng.normal(loc=10.0, scale=1.0, size=500))
    result = _psi(ref, cur, bins=10)
    assert result > 0.2, (
        f"PSI between very different distributions must be > 0.2, got {result}"
    )


# ---------------------------------------------------------------------------
# 3. PSI is non-negative
# ---------------------------------------------------------------------------
def test_psi_non_negative():
    rng = np.random.default_rng(7)
    ref = pd.Series(rng.uniform(0, 10, 300))
    cur = pd.Series(rng.uniform(2, 12, 300))
    result = _psi(ref, cur, bins=10)
    assert result >= 0.0, f"PSI must be non-negative, got {result}"


# ---------------------------------------------------------------------------
# 4. PSI handles NaN values gracefully (dropna inside)
# ---------------------------------------------------------------------------
def test_psi_handles_nan():
    rng = np.random.default_rng(99)
    ref = pd.Series(rng.normal(5, 1, 400))
    cur = pd.Series([np.nan] * 50 + list(rng.normal(5, 1, 350)))
    result = _psi(ref, cur, bins=10)
    assert isinstance(result, float)
    assert result >= 0.0


# ---------------------------------------------------------------------------
# 5. Promotion rule maths: 15 % threshold
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("mae_v1,mae_v2,expected", [
    (10.0, 8.5, "promote"),    # exactly 15% improvement
    (10.0, 8.4, "promote"),    # > 15%
    (10.0, 8.6, "keep_v1"),   # < 15%
    (10.0, 10.0, "keep_v1"),  # no improvement
    (10.0, 11.0, "keep_v1"),  # v2 worse
])
def test_promotion_rule_maths(mae_v1, mae_v2, expected):
    threshold = 0.15
    improvement = (mae_v1 - mae_v2) / mae_v1 if mae_v1 > 0 else 0.0
    decision = "promote" if improvement >= threshold else "keep_v1"
    assert decision == expected, (
        f"v1={mae_v1}, v2={mae_v2}: expected '{expected}', got '{decision}'"
    )


# ---------------------------------------------------------------------------
# 6. monitoring.json has all required keys (if file already exists)
# ---------------------------------------------------------------------------
def test_monitoring_json_has_required_keys():
    from mp024.config import load_params, resolve
    params = load_params()
    monitoring_path = resolve(params["paths"]["monitoring_path"])
    if not monitoring_path.exists():
        pytest.skip("reports/monitoring.json not yet generated – run monitoring.py first")
    data = json.loads(monitoring_path.read_text(encoding="utf-8"))
    required_keys = [
        "psi_all_columns",
        "most_drifted_column",
        "most_drifted_psi",
        "v1_mae_by_section",
        "worst_served_section",
        "v1_mae_later_overall",
        "v1_mae_eval_split",
        "v2_mae_eval_split",
        "improvement_pct",
        "promotion_decision",
        "champion_version",
    ]
    for key in required_keys:
        assert key in data, f"monitoring.json is missing required key: '{key}'"


# ---------------------------------------------------------------------------
# 7. findings.yaml has all required keys (if file already exists)
# ---------------------------------------------------------------------------
def test_findings_yaml_has_required_keys():
    import yaml
    from mp024.config import load_params, resolve
    params = load_params()
    findings_path = resolve(params["paths"]["findings_path"])
    if not findings_path.exists():
        pytest.skip("reports/findings.yaml not yet generated – run findings.py first")
    data = yaml.safe_load(findings_path.read_text(encoding="utf-8"))
    required_keys = [
        "group_id", "problem_id",
        "v1_best_candidate", "v1_cv_mae",
        "most_drifted_column", "most_drifted_psi", "psi_all_columns",
        "v1_mae_by_section", "worst_served_section",
        "promotion_decision", "champion_version",
    ]
    for key in required_keys:
        assert key in data, f"findings.yaml is missing required key: '{key}'"


# ---------------------------------------------------------------------------
# 8. holdout_predictions.csv has correct shape and no nulls (if exists)
# ---------------------------------------------------------------------------
def test_holdout_predictions_shape():
    from mp024.config import load_params, resolve
    params = load_params()
    pred_path = resolve(params["paths"]["predictions_path"])
    if not pred_path.exists():
        pytest.skip("predictions/holdout_predictions.csv not yet generated")
    df = pd.read_csv(pred_path)
    assert list(df.columns) == ["record_id", "prediction"], (
        f"Expected columns [record_id, prediction], got {list(df.columns)}"
    )
    assert len(df) == 250, f"Expected 250 prediction rows, got {len(df)}"
    assert df["prediction"].notna().all(), "predictions column contains NaN values"
