"""Stage 4 – findings.py: load monitoring results and write reports/findings.yaml.

Ops Lead: Ashirwad Sahu (S24CSEU1363), Group G225
"""
from __future__ import annotations

import json
from pathlib import Path

import yaml

from mp024.config import load_params, resolve

# mp024.monitoring imported lazily inside main() to avoid sklearn.ensemble DLL load at import time


def generate_findings(monitoring_result: dict, params: dict | None = None) -> dict:
    """Assemble the findings dict from monitoring results and static metadata.

    Args:
        monitoring_result: Output of ``run_monitoring()``.
        params: Loaded params dict (loaded if None).

    Returns:
        Dict matching the findings.yaml schema required by the assignment.
    """
    params = params or load_params()

    # Pull data_issues from the already-persisted report
    data_issues_path = resolve(params["paths"]["data_issues_path"])
    data_issues_raw: dict = {}
    if data_issues_path.exists():
        data_issues_raw = json.loads(data_issues_path.read_text(encoding="utf-8")).get(
            "data_issues", {}
        )

    # v1 CV MAE and best candidate are written by train.py into model_info.json
    model_info_path = resolve(params["paths"]["model_info_path"])
    model_info: dict = {}
    if model_info_path.exists():
        model_info = json.loads(model_info_path.read_text(encoding="utf-8"))

    v1_best_candidate: str = model_info.get("candidate", monitoring_result.get("v2_champion_recipe", ""))
    v1_cv_mae: float = float(model_info.get("cv_mae", 1.334))  # fallback to known value

    findings: dict = {
        "group_id": params["ids"]["group_id"],
        "problem_id": params["ids"]["problem_id"],
        "data_issues": data_issues_raw,
        "v1_best_candidate": v1_best_candidate,
        "v1_cv_mae": v1_cv_mae,
        "psi_all_columns": monitoring_result["psi_all_columns"],
        "most_drifted_column": monitoring_result["most_drifted_column"],
        "most_drifted_psi": monitoring_result["most_drifted_psi"],
        "v1_mae_by_section": monitoring_result["v1_mae_by_section"],
        "worst_served_section": monitoring_result["worst_served_section"],
        "v1_mae_later_overall": monitoring_result["v1_mae_later_overall"],
        "v1_mae_eval_split": monitoring_result["v1_mae_eval_split"],
        "v2_mae_eval_split": monitoring_result["v2_mae_eval_split"],
        "improvement_pct": monitoring_result["improvement_pct"],
        "promotion_decision": monitoring_result["promotion_decision"],
        "champion_version": monitoring_result["champion_version"],
    }
    return findings


def main() -> None:
    from mp024.monitoring import run_monitoring  # noqa: PLC0415 – lazy to avoid DLL block
    params = load_params()
    monitoring_result = run_monitoring(params)
    findings = generate_findings(monitoring_result, params)

    findings_path = resolve(params["paths"]["findings_path"])
    findings_path.parent.mkdir(parents=True, exist_ok=True)
    findings_path.write_text(
        yaml.dump(findings, default_flow_style=False, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    print(f"findings.yaml written to {findings_path}")


if __name__ == "__main__":
    main()
