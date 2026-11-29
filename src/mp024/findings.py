"""Assemble reports/findings.yaml (the form the marking tool reads) from what the pipeline measured.

Nothing is typed by hand: the data part comes from reports/data_issues.json (data_checks.py),
the monitoring part from reports/monitoring.json (monitoring.py), the tracking part from MLflow.

Run it:  PYTHONPATH=src python -m mp024.findings   (last step of the pipeline)
"""
from __future__ import annotations

import json

import mlflow
import yaml
from mlflow import MlflowClient

from mp024.config import load_params, resolve

HEADER = """# MP024 findings - filled in by `python -m mp024.findings` from our own code's output.
# data_issues  <- src/mp024/data_checks.py   (reports/data_issues.json)
# monitoring   <- src/mp024/monitoring.py    (reports/monitoring.json)
# tracking     <- the MLflow registry in mlflow.db
"""


def build_findings(params: dict | None = None) -> dict:
    params = params or load_params()
    paths, ml = params["paths"], params["mlflow"]
    issues = json.loads(resolve(paths["data_issues_path"]).read_text(encoding="utf-8"))["data_issues"]
    mon = json.loads(resolve(paths["monitoring_path"]).read_text(encoding="utf-8"))

    mlflow.set_tracking_uri(ml["tracking_uri"])
    client = MlflowClient()
    champion = client.get_model_version_by_alias(ml["registered_model_name"], ml["champion_alias"])

    return {
        "group_id": params["ids"]["group_id"],
        "problem_id": params["ids"]["problem_id"],
        "data_issues": issues,
        "tracking": {
            "experiment_name": ml["experiment_name"],
            "best_run_id": mon["v1_run_id"],              # the run of the v1 model
            "registered_model_name": ml["registered_model_name"],
            "champion_version": int(champion.version),
        },
        "monitoring": {
            "psi": {c: round(v, 4) for c, v in mon["psi"].items()},
            "most_drifted_feature": mon["most_drifted_feature"],
            "mae_by_group": {g: round(v, 4) for g, v in mon["mae_by_group"].items()},
            "worst_served_group": mon["worst_served_group"],
            "mae_v1_on_check": round(mon["mae_v1_on_check"], 4),
            "mae_v2_on_check": round(mon["mae_v2_on_check"], 4),
            "decision": mon["decision"],
        },
    }


def write_findings(params: dict | None = None) -> dict:
    params = params or load_params()
    findings = build_findings(params)
    path = resolve(params["paths"]["findings_path"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(HEADER + yaml.safe_dump(findings, sort_keys=False, default_flow_style=False), encoding="utf-8")
    print(f"saved -> {path}")
    return findings


if __name__ == "__main__":
    write_findings()
