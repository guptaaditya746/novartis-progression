# Novartis progression

[Research guide](research/README.md) · [Paper draft](research/manuscript.md) · [Remote runs](research/REMOTE.md)

[![CI](https://github.com/guptaaditya746/novartis-progression/actions/workflows/ci.yml/badge.svg)](https://github.com/guptaaditya746/novartis-progression/actions/workflows/ci.yml)

Ranking breast cancer patients by risk of earlier progression, from their first 99 days of treatment.
Built for the Kaggle competition [Novartis - Breast Cancer Progression Prediction](https://www.kaggle.com/competitions/novartis-breastcancer).

**Learning notes, reading path and experiment log: [NOTES.md](NOTES.md)** · **Experiment dashboard: [Weights & Biases](https://wandb.ai/aditya_wandb/novartis-progression)** (private, needs the owner's login)

## Results so far

| Model | Random folds | Shifted groups | Kaggle public |
|---|---:|---:|---:|
| Cox (reference) | 0.631 | 0.610 | |
| Cox + XGBoost | 0.637 | 0.613 | 0.69 |
| TabPFN v2 | 0.644 | 0.603 | |
| Five-family blend | 0.643 | 0.616 | |
| **Five-family blend + TabPFN** | **0.644** | **0.616** | **0.70** |

C-index; 0.5 is random. Training has registry patients only, while half the Kaggle score comes from clinical-trial patients,
so every model is also scored on patient groups it never trained on.
Thirteen approaches are compared: Cox, XGBoost, CatBoost, AFT, survival forest, martingale trees, pairwise ranking,
horizon classifiers (IPCW), discrete hazard, DeepSurv, DeepHit, and the pretrained TabPFN v2 and SurvivalPFN.

## What drives the predictions

Five features carry most of the signal: 0.630 with five, 0.637 with all 38. Details in section 8 of the notes.
In the submitted model, metastasis sites and prior drugs earn half of the score above random.

![Three typical cases](reports/figures/typical_cases.png)

![Top features only](reports/figures/top_k_features.png)

## Run it

```bash
uv venv && uv pip install -e ".[dev,serve,experiments]"
kaggle competitions download -c novartis-breastcancer -p data/raw && unzip data/raw/*.zip -d data/raw
.venv/bin/pytest -q
.venv/bin/python scripts/run_experiments.py models      # about 2.5 minutes on 12 threads
.venv/bin/python scripts/run_experiments.py pretrained  # slow on CPU; needs .[pretrained] and the weights below
.venv/bin/python scripts/run_explain.py && .venv/bin/python scripts/plot_explain.py  # needs .[explain,experiments]
.venv/bin/python scripts/build_kaggle_notebook.py five-family-blend  # then: kaggle kernels push -p kaggle/five-family-blend
```

Pretrained weights go in `resources/models/` (git-ignored):

```bash
kaggle models variations versions download prior-labsai/tabpfn-v2-models/other/default/1 -p resources/models/tabpfn_v2 --untar
kaggle datasets download leoprovorov/survivalpfn-v01-offline -p resources/models/survivalpfn --unzip
```

## Serve it

```bash
.venv/bin/python scripts/train_model.py              # add --synthetic to try it without the data
docker build -t novartis-api .
docker run -p 8000:8000 -v "$PWD/artifacts:/models:ro" novartis-api
curl localhost:8000/predict -H 'content-type: application/json' -d @examples/patient.json
```

`/predict` returns a relative risk from 0 to 1 (the average of five models' percentiles among the training patients; not a probability), `/drift` compares 100 or more patients with the training data,
and `/docs` shows the full API. Research demo only, not a medical device.

## Track experiments

Every model is one run on the [W&B dashboard](https://wandb.ai/aditya_wandb/novartis-progression): sort by `cv` (random patients), then by `shift` (new patient types).
[How to read it](NOTES.md#the-experiment-dashboard-weights--biases). Only settings and scores are uploaded, never patient data.

```bash
.venv/bin/python scripts/run_pipeline.py --synthetic --trials 3 --splits 8  # check data, tune with Optuna, test, gate; made-up patients
bash scripts/sync_wandb.sh                                                  # runs are saved offline; this uploads them
```

The same runs are in a local MLflow database. Browse them with `.venv/bin/mlflow ui --backend-store-uri sqlite:///mlflow.db`
(fill it from the saved reports with `python -m novartis.tracking baseline models pretrained candidates`).

## Layout

| Path | What it does |
|---|---|
| `src/novartis/data.py` | Loads tables, rejects duplicate patients and records after day 99 |
| `src/novartis/features.py` | One row per patient, nothing learned from the data |
| `src/novartis/metric.py` | C-index per study, written from scratch |
| `src/novartis/models.py` | Cox and pairwise models from scratch, boosted and forest models, rank blend |
| `src/novartis/neural.py` | DeepSurv and DeepHit in PyTorch |
| `src/novartis/foundation.py` | TabPFN v2 and SurvivalPFN wrappers |
| `src/novartis/explain.py` | Six explanation methods: Cox, permutation, SHAP, LIME, Captum, EBM |
| `src/novartis/validation.py` | Shared random folds and group-shift tests |
| `src/novartis/serving.py`, `api.py` | Single-patient scoring and the HTTP API |
| `src/novartis/drift.py` | Checks whether new patients differ from the training patients |
| `src/novartis/tracking.py` | Logs experiments to MLflow and Weights & Biases |
| `src/novartis/tuning.py` | Optuna search, and the gate a new model must pass |
| `src/novartis/synthetic.py` | Made-up patients for tests, CI and demos |
| `scripts/` | Experiment runner and Kaggle notebook builder |
| `reports/` | Scores per model and per fold |

Competition rules forbid redistributing the data and privately sharing code outside the team.
`data/` and `resources/` are git-ignored and never part of this repo.
