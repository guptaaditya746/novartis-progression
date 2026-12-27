"""Log experiment summaries to a local MLflow database and an offline W&B folder. Nothing leaves the machine.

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


def log_run(name, settings, metrics, tags=None, uri=f"sqlite:///{ROOT / 'mlflow.db'}", folder=ROOT / "artifacts"):
    """Log one run to MLflow and to Weights & Biases."""
    import mlflow

    metrics = {k: float(v) for k, v in metrics.items()}
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment("novartis-progression")
    with mlflow.start_run(run_name=name):
        mlflow.set_tags(tags or {})
        mlflow.log_params(settings)
        mlflow.log_metrics(metrics)
    log_wandb(name, settings, metrics, tags, folder)


def log_wandb(name, settings, metrics, tags=None, folder=ROOT / "artifacts"):
    """Settings and scores only: never patient data, files, code or machine details.

    It writes to a local folder. Uploading is a separate, deliberate step: bash scripts/sync_wandb.sh
    """
    import wandb

    Path(folder).mkdir(parents=True, exist_ok=True)
    quiet = wandb.Settings(console="off", save_code=False, disable_git=True, x_disable_meta=True, x_disable_stats=True,
                           silent=True, host="private")
    with wandb.init(project="novartis-progression", name=name, config={**settings, **(tags or {})}, dir=folder,
                    mode=os.environ.get("NOVARTIS_WANDB_MODE", "offline"), settings=quiet) as run:
        run.log(metrics)


def reports_to_wandb(stages=("baseline", "models", "pretrained", "candidates"), reports=ROOT / "reports"):
    """One W&B run per earlier experiment, from the summary tables."""
    for stage in stages:
        for name, row in pd.read_csv(Path(reports) / f"{stage}_summary.csv", index_col=0).iterrows():
            model, features = name.split(" | ")
            log_wandb(f"{stage}: {model}, {features}", {"model": model, "features": features}, row.to_dict(), {"stage": stage})


if __name__ == "__main__":
    for stage in sys.argv[1:]:
        print(f"{stage}: logged {log_stage(stage)} runs")
