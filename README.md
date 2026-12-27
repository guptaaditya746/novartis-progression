# Novartis progression

Ranking breast cancer patients by risk of earlier progression, from their first 99 days of treatment.
Built for the Kaggle competition [Novartis - Breast Cancer Progression Prediction](https://www.kaggle.com/competitions/novartis-breastcancer).

**Learning notes, reading path and experiment log: [NOTES.md](NOTES.md)**

## Run it

```bash
uv venv && uv pip install -e ".[dev]"
kaggle competitions download -c novartis-breastcancer -p data/raw && unzip data/raw/*.zip -d data/raw
.venv/bin/pytest -q
.venv/bin/python scripts/run_experiments.py baseline   # or: models
```

## Layout

| Path | What it does |
|---|---|
| `src/novartis/data.py` | Loads tables, rejects duplicate patients and records after day 99 |
| `src/novartis/features.py` | One row per patient, nothing learned from the data |
| `src/novartis/metric.py` | C-index per study, written from scratch |
| `src/novartis/models.py` | Ridge Cox from scratch, XGBoost Cox, rank blend |
| `src/novartis/validation.py` | Repeated stratified folds shared by all models |

Competition rules forbid redistributing the data and privately sharing code outside the team.
`data/` and `resources/` are git-ignored; keep this repo private while the competition runs.
