"""Train the blend on all patients and save it for the API.

Usage: python scripts/train_model.py [--data data/raw] [--out artifacts/model.joblib] [--synthetic]
"""
import argparse
import subprocess
import tempfile
from pathlib import Path

import joblib

from novartis.data import load_split
from novartis.serving import RiskService
from novartis.synthetic import write_split


def git_version():
    try:
        result = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    except FileNotFoundError:  # no git inside the Docker image
        return "unknown"
    return result.stdout.strip() or "unknown"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/raw")
    parser.add_argument("--out", default="artifacts/model.joblib")
    parser.add_argument("--synthetic", action="store_true", help="use made-up patients (demo and CI)")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        if args.synthetic:
            write_split(folder)
        service = RiskService(git_version() + ("-synthetic" if args.synthetic else ""))
        service.fit(*load_split(folder if args.synthetic else args.data, "train"))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(service, args.out)
    print(f"saved {args.out}: version {service.version}, {service.n_train} patients, {len(service.columns)} features")


if __name__ == "__main__":
    main()
