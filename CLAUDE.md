# Project guide for Claude

Kaggle competition novartis-breastcancer, and a portfolio project for junior-to-mid ML engineer interviews.
The user must be able to explain everything: prefer simple code, and explain in plain language.

- **Start here:** `NOTES.md` is the single notes file. Section 12 has the plan and the current state. Record every result there, including failures.
- **Goal:** a high C-index on registry *and* trial patients. Training has registry patients only, so judge every change on both
  random folds and the shift tests in `validation.py`. Gains under 0.005 are unproven.
- **Best so far:** five-family blend + TabPFN, public 0.70 (`kaggle/tabpfn-blend`).

- **The user is a visual learner and revises on GitHub.** Give every new result or concept in `NOTES.md` a picture: a small Mermaid
  diagram for ideas and processes, a chart from `scripts/plot_results.py` for numbers. Look at each chart before committing.

## Rules
- Never print patient rows or IDs, only aggregates. Whether AI assistants may see patient rows is an open question to the organisers.
- `data/`, `resources/`, `artifacts/` stay out of git. The repo is public since 28 December 2026 (the user's decision): only aggregates, never patient rows or IDs, in any file or commit.
- Masked columns are codes. Never guess what they mean.
- No TabPFN 2.5 or newer (non-commercial licence).
- Kaggle: 3 submissions a day. Submit only when a change wins on both local tests, never to tune on the leaderboard.
- Tests and CI use `synthetic.py` only.

## Commands
- Check: `.venv/bin/ruff check . && .venv/bin/pytest -q -W ignore`
- Experiments: `.venv/bin/python scripts/run_experiments.py {baseline,models,pretrained,candidates}` (`NOVARTIS_WORKERS` sets parallelism)
- Kaggle notebook: `.venv/bin/python scripts/build_kaggle_notebook.py <name>`

## On the Slurm cluster
The user's Slurm policy (`~/thesis/thesis-research-agent/docs/slurm-execution-policy.md` on the cluster) applies. In short:
- Data and weights: `bash cluster/get_data.sh` once. Everything else: `sbatch --job-name=nv-<stage> cluster/job.sbatch <script>`.
- One run is one job. No heavy work on the login node, no `nohup`, no steps inside the user's own interactive jobs.
- Home and repo are on Ceph, and a blocked Ceph can hang a node. Locks, caches, environments and temporary files go to `/var/tmp`. Never wait on a lock on Ceph.
- If a node hangs: start nothing new, cancel only our own job, and tell the user.
- Job 15511 on gammaweb06 (3g.20gb slice, 32 CPUs, ends 28 Dec 2026 08:15) was offered by the user for this project. Run steps in it, one at a time, with
  `[GPU=1] bash cluster/in_job.sh 15511 nv-<stage> <script>`. Never touch other jobs. When it has ended, use `sbatch`.
- GPU only for TabPFN and SurvivalPFN, smallest first: `--gres=gpu:2g.10gb:1`, then `gpu:3g.20gb:1`. Never H100. No second GPU without asking.
- Smoke test every new launcher first. Submit, return, then check with `squeue`/`sacct`; no long waits.
- Afterwards: check that the job ended, the results are in `reports/`, and `/var/tmp/$USER-novartis/run-*` is gone.
- The home folder is readable by others: keep the repo folder at mode 700.
