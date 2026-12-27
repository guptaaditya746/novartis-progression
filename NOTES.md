# Study notes: Novartis breast cancer progression

The one file to follow. Work top to bottom, tick boxes, and write answers in your own words.

**Now:** models, steps 1-3 done · **Next:** neural and foundation models (steps 4-6), first Kaggle submission
**Deadlines (23:59 UTC):** join/merge 11 Mar 2027 · final submission 18 Mar 2027 · 3 submissions per day

## 1. The problem in five lines

- **Input:** patient history plus the first 99 days of treatment.
- **Output:** one risk score per patient. Higher means the disease gets worse sooner. Only the order matters.
- **Train:** 1,146 patients, all from a real-world registry (`STUDYTYPE` 2).
- **Hidden test:** about 574 registry patients and 346 clinical-trial patients (`STUDYTYPE` 1).
- **Score:** the average of the C-index in each study. Half the score comes from a kind of patient we never train on.

## 2. Concepts to learn first

| Concept | Plain meaning | Where it shows up here |
|---|---|---|
| Censoring | We stopped watching before the disease got worse. We know "at least this long", not the real time | 47% of training patients |
| C-index | Of all pairs we can order, the share ordered correctly. 0.5 is random, 1.0 is perfect | `metric.py` |
| Cox model | Learns how each feature multiplies risk, without modelling the time itself | `RidgeCox` in `models.py` |
| Risk set | Everyone still being watched at a given moment | `cox_loss` |
| Landmark analysis | Fix a day (99), use only what was known by then, predict what comes after | `validate` in `data.py` |
| Domain shift | Test patients differ from training patients | Registry vs trial |
| Leakage | The model sees information it would not have in real life | Section 5 |
| Ablation | Remove or add one thing and measure the change | Section 6 |

## 3. Reading path (no code running needed)

For each one, write three lines in section 9: what they did, why, and one thing you doubt.

### Discussions
- [ ] [What Are We Generalizing To?](https://www.kaggle.com/competitions/novartis-breastcancer/discussion/772141): should you trust local validation or the leaderboard? Read this first.
- [ ] [Real world to clinical trial domain shift](https://www.kaggle.com/competitions/novartis-breastcancer/discussion/770784): uses published trials to reason about the hidden patients.
- [ ] [Yet another data leak competition?](https://www.kaggle.com/competitions/novartis-breastcancer/discussion/773131): argues that public scores near 0.80 imply an unrealistic trial C-index of about 0.94. A suspicion, not proven.
- [ ] [Almost everyone is tied at 0.71](https://www.kaggle.com/competitions/novartis-breastcancer/discussion/770075): score noise and ties.
- [ ] [External data under rule C(7)](https://www.kaggle.com/competitions/novartis-breastcancer/discussion/769844): what outside data is allowed.

### Notebooks
Claude has read the text of the ones marked (read). The others are picked by title and votes only.
- [ ] [The First 100 Days: Deep EDA](https://www.kaggle.com/code/evgendvorkin/the-first-100-days-breast-cancer-deep-eda): start here to get a feel for the data.
- [ ] [XGBoost Cox starter with 5-fold CV](https://www.kaggle.com/code/dansmirnov03/novartis-xgboost-cox-starter-with-5-fold-cv): short, compare it with our `XGBCox`.
- [ ] [Compact Clinical Cox, No Missing Flags](https://www.kaggle.com/code/malyshevdanil/novartis-compact-clinical-cox-no-missing-flags) (read): the author publicly corrects their own selection bias. A great lesson.
- [ ] [What Survives Distribution Shift](https://www.kaggle.com/code/areebbb/novartis-what-survives-distribution-shift-0-73) (read): local gains that failed on the leaderboard, with stress tests.
- [ ] [Is 0.73 Better Than 0.71?](https://www.kaggle.com/code/superduperspacezebra/novartis-is-0-73-better-than-0-71-test-bench) (read): when a score gap means something.
- [ ] [Rank 1 Breasts and Hope Ensemble](https://www.kaggle.com/code/prvsiyan/rank-1-breasts-and-hope-ensemble): read last, as an example of heavy ensembling.

## 4. What the community has learned so far

As of 27 Dec 2026. These are participants' claims, not things we have checked.

- Honest models tend to land around 0.63-0.65 in local validation and 0.70-0.71 on the public leaderboard.
- The public leaderboard uses about 35% of test patients, roughly 121 trial and 201 registry. A 0.01 gap is often noise.
- Several people improved local validation and scored *worse* publicly.
- Some 0.73 notebooks use blend weights worked out from 22 public scores. That fits the public leaderboard, so it may drop on the private one. We should not copy it blindly.

## 5. Our data findings (stage 1)

| Finding | What we did about it |
|---|---|
| 53% of patients progressed; median time to progression is about 1,108 days | Use survival models, not plain regression |
| `THERAPY5` and other trial-only columns are all zero in training (61 constant columns) | A model cannot learn from them; dropped |
| `HISTGRAD` = 99 means "unknown", not a high grade | Turned into missing |
| No row in a prior-treatment table means no confirmed treatment | Counted as 0 |
| Only one visit is not the same as "no change" | Change stays missing |
| 78% have a quality-of-life score, but over 60% lack a usable change | One likely reason those features add noise |
| No records after day 99 in the tables | Checked on every load, so leakage would stop the run |

**How we prevent leakage:** features use only the patient's own rows. Everything learned (medians, clipping, scaling, weights) is fitted inside each training fold, and a test checks it.

## 6. Experiment log

Same 15 folds for every row (5-fold, repeated 3 times). Registry patients only, so this says nothing direct about the trial half.

| # | Model | Features | CV C-index | vs reference | Folds won |
|---|---|---|---:|---:|---:|
| 1 | Cox | ECOG only | 0.5364 | -0.0942 | 0/15 |
| 2 | Cox | history | 0.6266 | -0.0040 | 3/15 |
| 3 | Cox (reference) | history + ECOG | 0.6306 | - | - |
| 4 | Cox | all | 0.6243 | -0.0063 | 6/15 |
| 5 | XGBoost Cox | history + ECOG | 0.6335 | +0.0030 | 10/15 |
| 6 | XGBoost Cox | all | 0.6178 | -0.0127 | 3/15 |
| 7 | **Cox + XGBoost** | **history + ECOG** | **0.6375** | **+0.0069** | **11/15** |
| 8 | Cox + XGBoost | all | 0.6270 | -0.0036 | 6/15 |

Second run, all on history + ECOG, same folds. Default-style settings, nothing tuned.

| # | Model | CV C-index | vs Cox | Folds won |
|---|---|---:|---:|---:|
| 9 | Random survival forest | 0.6365 | +0.0059 | 10/15 |
| 10 | XGBoost AFT | 0.6362 | +0.0056 | 10/15 |
| 11 | Extra trees on martingale residuals | 0.6360 | +0.0055 | 9/15 |
| 12 | Pairwise ridge | 0.6336 | +0.0030 | 12/15 |
| 13 | CatBoost Cox | 0.6171 | -0.0135 | 6/15 |

**What it shows**
- Runs 9-12: very different methods land within 0.003 of each other. The data is the limit, not the algorithm.
- CatBoost is worst with these settings. That may be overfitting (depth 4, 400 rounds), so tune it before judging it.
- Medical history carries most of the signal. ECOG alone is weak but adds a little.
- Adding all visit data made both models worse here: 65 features is a lot for 1,146 patients.
- A simple Cox nearly matches boosted trees, and blending the two is best.

**Be careful:** scores vary by about 0.03 between folds, and the folds overlap. We also picked the best of 8 rows, so 0.6375 is slightly optimistic. Treat gains under 0.005 as unproven.

## 7. Models map

**The big idea:** most algorithms cannot handle "we stopped watching this patient". Each family below solves that differently.
Code for steps 1-3 is in `src/novartis/models.py`.

| Step | Family | How it handles censoring | Status |
|---|---|---|---|
| 1 | Cox (linear, XGBoost, CatBoost) | At each progression, compare that patient with everyone still being watched | done |
| 2a | Random survival forest | Splits patients into groups whose survival curves differ most | done |
| 2b | AFT | Predicts log time; a censored patient only gives a lower bound | done |
| 2c | Martingale residuals | Observed minus expected events becomes a normal regression target | done |
| 3 | Pairwise ranking | Trains only on pairs whose order is known, close to the metric | done |
| 4a | DeepSurv, DeepHit | Neural net with the Cox loss, or with a distribution over time bins | next |
| 4b | Discrete-time hazard | One row per patient per time interval, then normal classification | next |
| 4c | Horizon classifiers | "Progressed by day h?", reweighted for patients lost earlier (IPCW) | next |
| 5 | TabPFN v2 | Pretrained; needs a converted target such as 2c or 4c | next |
| 6 | SurvivalPFN | Pretrained on synthetic survival data; takes censoring directly | next |
| 7 | Blending | Average ranks of models that make different mistakes | started |

### What public notebooks say (24 collected; nothing re-run)
- SurvivalPFN runs in 16 notebooks. One author reports +0.0005 on normal validation and +0.002 to +0.014 on held-out patient groups. Weak but promising for the shift.
- TabPFN: no clear gain shown. TabICL (0.608) and DeepSurv (0.637) did not beat simple models, by one author's account.
- Nobody trained a random survival forest or DeepHit, so our results there are our own.
- The strongest public ensembles use **negative weights solved from leaderboard scores**. The author's own simulation found a public gain and no average private gain.

### Bugs to find (great interview practice)
Reported by the mapping agents from reading the code. Confirm each one yourself.
- [ ] [GBSurvivalAnalysis notebook](https://www.kaggle.com/code/mpwolke/breast-cancer-harrell-s-c-index-gbsurvivalanalysis), cell 23: which column is used as survival time?
- [ ] [Multi-paradigm Cox-AFT](https://www.kaggle.com/code/avikdas567/landmark-pfs-prediction-via-multi-paradigm-cox-aft), cells 26, 28 and 34: does a high prediction mean high or low risk?
- [ ] Same notebook, cell 29: how is the best epoch chosen, and why does that make the score too good?

### Rules to respect
- Participants report that the organisers advised against non-commercial models. That covers TabPFN 2.5 and newer, so use TabPFN v2.
- Do not try to work out what masked codes mean. Participants report that the organisers asked people not to.

## 8. Interview questions from this stage

Answer out loud in under 90 seconds, then write your version.

1. Why not predict the number of days with normal regression?
   > *your answer*
2. What is the C-index, and how is it related to AUC?
   > *your answer*
3. How did you make sure there was no data leakage?
   > *your answer*
4. Why did adding more features make the model worse?
   > *your answer*
5. Why compare models on the same folds instead of comparing two averages?
   > *your answer*
6. Your test data comes from a different population. What do you do?
   > *your answer*
7. Why average ranks instead of raw predictions?
   > *your answer*
8. Name three ways to train on censored data, and one weakness of each.
   > *your answer*
9. What is a martingale residual, and why does it let you use any regression model?
   > *your answer*
10. If C-index is the metric, why not optimise it directly?
   > *your answer*
11. Five different models score almost the same. What does that tell you?
   > *your answer*

**Code to explain line by line:** `cindex` in `metric.py`, then `cox_loss`, `martingale_residuals` and `pairwise_loss` in `models.py`.

## 9. My reading notes

| Date | Resource | What they did and why | What I doubt |
|---|---|---|---|
| | | | |

## 10. Roadmap

- [x] Stage 1: data checks, features, metric, tests, first baseline
- [ ] First submission: package the blend as an offline Kaggle notebook, ranking inside each study
- [ ] Stage 2: validation that imitates the shift (hold out whole patient groups)
- [ ] Stage 3: models, following the map in section 7 (steps 1-3 done)
- [ ] Stage 4: explainability, comparing several libraries on the same model
- [ ] Stage 5: engineering (MLflow, FastAPI, Docker, CI, drift checks)
