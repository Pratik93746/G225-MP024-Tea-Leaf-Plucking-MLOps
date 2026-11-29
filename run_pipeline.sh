#!/usr/bin/env bash
# run_pipeline.sh – re-run the full MP024 pipeline from raw CSVs.
# Usage: bash run_pipeline.sh
# Requires: pip install -r requirements.txt  (or conda env with requirements)
set -e

export PYTHONPATH="src:."

echo "=== Step 1: Data quality checks ==="
python -m mp024.data_checks

echo "=== Step 2: Train v1 model ==="
python -m mp024.train

echo "=== Step 3: Drift monitoring + v2 evaluation ==="
python -m mp024.monitoring

echo "=== Step 4: Holdout predictions ==="
python -m mp024.predict_holdout

echo "=== Step 5: Findings report ==="
python -m mp024.findings

echo "=== Pipeline complete. Outputs: ==="
echo "  models/model.joblib"
echo "  models/model_info.json"
echo "  reports/data_issues.json"
echo "  reports/monitoring.json"
echo "  reports/findings.yaml"
echo "  predictions/holdout_predictions.csv"
