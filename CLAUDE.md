# Project guide for Claude

Kaggle competition novartis-breastcancer, and a portfolio project for junior-to-mid ML engineer interviews.
The user must be able to explain everything: prefer simple code, and explain in plain language.

- **Start here:** `NOTES.md` is the single notes file. Section 12 has the plan and the current state. Record every result there, including failures.
- **Goal:** a high C-index on registry *and* trial patients. Training has registry patients only, so judge every change on both
  random folds and the shift tests in `validation.py`. Gains under 0.005 are unproven.
- **Best so far:** five-family blend + TabPFN, public 0.70 (`kaggle/tabpfn-blend`).

## Rules
- Never print patient rows or IDs, only aggregates. Whether AI assistants may see patient rows is an open question to the organisers.
- `data/`, `resources/`, `artifacts/` stay out of git. The repo stays private: no private code sharing outside the team.
- Masked columns are codes. Never guess what they mean.
- No TabPFN 2.5 or newer (non-commercial licence).
- Kaggle: 3 submissions a day. Submit only when a change wins on both local tests, never to tune on the leaderboard.
- Tests and CI use `synthetic.py` only.

## Commands
- Check: `.venv/bin/ruff check . && .venv/bin/pytest -q -W ignore`
- Experiments: `.venv/bin/python scripts/run_experiments.py {baseline,models,pretrained,candidates}` (`NOVARTIS_WORKERS` sets parallelism)
- Kaggle notebook: `.venv/bin/python scripts/build_kaggle_notebook.py <name>`

## On the Slurm cluster
- Set up once with `bash cluster/setup.sh` inside a compute session. Batch jobs: `sbatch cluster/job.sbatch <script>`.
- Do not run heavy work on the login node. Ask the user for the GPU rules before submitting jobs.
- Most models need CPUs only. Request a GPU just for TabPFN and SurvivalPFN.
- The home folder is readable by others: keep the repo folder at mode 700.
