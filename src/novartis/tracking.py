"""Log experiment summaries to a local MLflow database. Nothing leaves the machine.

Backfill from reports/: python -m novartis.tracking baseline models pretrained candidates
Browse:                 mlflow ui --backend-store-uri sqlite:///mlflow.db
"""
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def log_stage(stage, reports=ROOT / "reports", uri=f"sqlite:///{ROOT / 'mlflow.db'}"):
    """One run per model: summary metrics, plus every fold score as a step so spread stays visible."""
    import mlflow

    reports = Path(reports)
    summary = pd.read_csv(reports / f"{stage}_summary.csv", index_col=0)
    scores = pd.read_csv(reports / f"{stage}_scores.csv", index_col=0)
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment("novartis-progression")
    for name, metrics in summary.iterrows():
        model, features = name.split(" | ")
        with mlflow.start_run(run_name=f"{stage}: {model}"):
            mlflow.set_tags({"stage": stage, "logged_at_commit": commit or "unknown"})
            mlflow.log_params({"model": model, "features": features})
            mlflow.log_metrics(metrics.to_dict())
            for step, (split, score) in enumerate(scores[name].items()):
                mlflow.log_metric("shift_score" if split.startswith("test on") else "fold_score", score, step=step)
    return len(summary)


if __name__ == "__main__":
    for stage in sys.argv[1:]:
        print(f"{stage}: logged {log_stage(stage)} runs")
