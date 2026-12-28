# Study notes: Novartis breast cancer progression

The one file to follow. Work top to bottom, tick boxes, and write answers in your own words.

**Now:** all roadmap steps A-H done, best public score 0.70 · tuning, learned blend weights and similarity weighting gave no proven gain · **Next:** mock interview with section 10
**Dashboard:** [W&B](https://wandb.ai/aditya_wandb/novartis-progression) ([how to read it](#the-experiment-dashboard-weights--biases))
**Deadlines (23:59 UTC):** join/merge 11 Mar 2027 · final submission 18 Mar 2027 · 3 submissions per day

## The whole project in one picture

```mermaid
flowchart LR
    A[Raw tables<br/>patients, visits, drugs] --> B{Any record<br/>after day 99?}
    B -- yes --> X[Reject:<br/>data leakage]
    B -- no --> C[38 features]
    C --> D[Five model families]
    D --> E[Average<br/>their rankings]
    E --> F[Test 1:<br/>random patients]
    E --> G[Test 2:<br/>unseen patient types]
    F --> H{Better on both,<br/>beyond luck?}
    G --> H
    H -- yes --> I[Submit / serve]
    H -- no --> J[Write down<br/>what we learned]
```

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
| Landmark analysis | Fix a day (99). Take only patients still progression-free then, use only what was known by then, predict what comes after | `validate` in `data.py` |
| Domain shift | Test patients differ from training patients | Registry vs trial |
| Leakage | The model sees information it would not have in real life | Section 5 |
| Ablation | Remove or add one thing and measure the change | Section 6 |

**Time and leakage:** the model may only see what is left of the landmark.

```mermaid
flowchart LR
    P[Before treatment<br/>history, diagnosis] --> Q[Day 0 to 99<br/>first visits, ECOG]
    Q --> L{{Day 99<br/>landmark}}
    L --> R[After day 99<br/>what we predict]
    R -. never used as a feature .-> Q
```

**Censoring:** what do we really know about each patient?

```mermaid
flowchart TD
    S[Patient is followed] --> T{Disease got worse<br/>while we watched?}
    T -- yes --> U[Event: exact day known]
    T -- no --> V[Censored: we only know<br/>it had not happened yet]
    U --> W[C-index compares pairs:<br/>who progressed first?]
    V --> W
    W --> Y[A pair counts only if the earlier<br/>day is a real progression]
```

## 3. Reading path (no code running needed)

For each one, write three lines in section 11: what they did, why, and one thing you doubt.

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
| No row in a prior-treatment table means no confirmed treatment | Counts become 0. "Time since last prior drug" stays missing, and Cox then fills in the median |
| Only one visit is not the same as "no change" | Change stays missing |
| 78% have a quality-of-life score, but over 60% lack a usable change | One likely reason those features add noise |
| No records after day 99 in the dated tables | Checked on every load: training stops, late test rows are dropped with a message. Undated totals such as `SAECOUNT` cannot be checked, so we rely on the organisers there |

**How we prevent leakage:** features use only the patient's own rows. Everything learned (medians, clipping, scaling, weights) is fitted inside each training fold. A test checks for Cox that a prediction does not change with the other patients in the batch; the other models rely on the same fold loop.

## 6. Experiment log

Two tests for every model, on identical splits. All use registry patients only, because trial outcomes are hidden.
- **CV:** 15 random folds. "How well does it rank new patients of the same kind?"
- **Shift:** 6 tests that train on one kind of patient and score another (age 70+ / under 70, de novo / recurrent, ECOG 0 / 1+). "Does it survive a change of population?"

Rebuild with `python scripts/run_experiments.py {baseline,models,pretrained,candidates}`. Per-fold scores are in `reports/`.

### 6a. Which features? (reference: Cox on history + ECOG)

| Model | CV | vs Cox | Folds won | Shift | vs Cox | Tests won |
|---|---:|---:|---:|---:|---:|---:|
| cox+xgb, history+ecog | 0.6375 | +0.0069 | 11/15 | 0.6130 | +0.0031 | 5/6 |
| xgb, history+ecog | 0.6335 | +0.0030 | 10/15 | 0.6029 | -0.0070 | 2/6 |
| cox, history+ecog | 0.6306 | +0.0000 | 0/15 | 0.6099 | +0.0000 | 0/6 |
| cox+xgb, all | 0.6270 | -0.0036 | 6/15 | 0.6012 | -0.0087 | 0/6 |
| cox, history | 0.6266 | -0.0040 | 3/15 | 0.6095 | -0.0004 | 1/6 |
| cox, all | 0.6243 | -0.0063 | 6/15 | 0.6064 | -0.0035 | 0/6 |
| xgb, all | 0.6178 | -0.0127 | 3/15 | 0.5819 | -0.0280 | 0/6 |
| cox, ecog | 0.5364 | -0.0942 | 0/15 | 0.5203 | -0.0896 | 0/6 |

- History carries most of the signal. ECOG alone is weak. Adding it raises the score slightly, but the interval for that gain includes zero.
- Adding all visit data (65 features) hurts everywhere, and hurts trees most under shift.

### 6b. Which model? (all on history + ECOG, fixed hand-picked settings, nothing tuned)

| Model | CV | vs Cox | Folds won | Shift | vs Cox | Tests won |
|---|---:|---:|---:|---:|---:|---:|
| family_blend | 0.6411 | +0.0105 | 12/15 | 0.6146 | +0.0047 | 5/6 |
| horizon_classifiers | 0.6379 | +0.0073 | 10/15 | 0.6103 | +0.0004 | 4/6 |
| cox+xgb | 0.6375 | +0.0069 | 11/15 | 0.6130 | +0.0031 | 5/6 |
| survival_forest | 0.6365 | +0.0059 | 10/15 | 0.6058 | -0.0042 | 4/6 |
| xgb_aft | 0.6362 | +0.0056 | 10/15 | 0.6048 | -0.0051 | 2/6 |
| martingale_trees | 0.6361 | +0.0055 | 9/15 | 0.6091 | -0.0008 | 4/6 |
| pairwise | 0.6336 | +0.0030 | 12/15 | 0.6108 | +0.0009 | 4/6 |
| xgb | 0.6335 | +0.0030 | 10/15 | 0.6029 | -0.0070 | 2/6 |
| cox | 0.6306 | +0.0000 | 0/15 | 0.6099 | +0.0000 | 0/6 |
| discrete_hazard | 0.6304 | -0.0001 | 8/15 | 0.6053 | -0.0046 | 2/6 |
| deepsurv | 0.6292 | -0.0014 | 5/15 | 0.6067 | -0.0032 | 1/6 |
| deephit | 0.6235 | -0.0071 | 4/15 | 0.5971 | -0.0128 | 1/6 |
| catboost_cox | 0.6171 | -0.0135 | 6/15 | 0.6101 | +0.0002 | 3/6 |

`family_blend` = Cox + XGBoost Cox + forest + AFT + pairwise, equal weights, fixed before seeing any score.

- **The equal-weight blend has the highest score on both tests among these models** (TabPFN in 6c beats it on CV only). Its lead over the other strong models is about the size of the noise. For its lead over Cox, see 6f.
- **Good on CV does not mean good under shift.** XGBoost, AFT and the forest beat Cox on random folds but have a lower average on the shift tests. **One of the six tests causes this:** trained on de novo, tested on recurrent patients, they lose about 0.05. Without that test their average is slightly above Cox. In the opposite direction, tested on de novo, they beat Cox.
- **Why does that one test fail?** Solved in 6m: only 5 of the 393 de novo patients had prior drugs, so trees never learned those features, while Cox gave them a weight. "Trees cannot extrapolate" was the tempting but wrong answer.
- **Neural nets do not help here.** DeepSurv matches Cox at best; DeepHit is worse. Expected with 1,146 patients.

### 6c. Pretrained models

| Model | CV | vs Cox | Folds won | Shift | vs Cox | Tests won |
|---|---:|---:|---:|---:|---:|---:|
| cox | 0.6306 | +0.0000 | 0/15 | 0.6099 | +0.0000 | 0/6 |
| survivalpfn | 0.6219 | -0.0087 | 3/15 | 0.6041 | -0.0058 | 3/6 |
| tabpfn_martingale | 0.6435 | +0.0129 | 13/15 | 0.6028 | -0.0071 | 3/6 |
| family_blend+survivalpfn | 0.6406 | +0.0100 | 13/15 | 0.6148 | +0.0049 | 5/6 |

- **TabPFN v2 has the best CV of any single model (0.6435, 13/15 folds) but a lower shift average than Cox.** Same pattern as the trees: it comes from the "test on recurrent" case (0.561 against 0.611).
- **SurvivalPFN has lower averages than Cox on both tests,** even though it was designed for censored data. Under shift it wins 3 of 6 tests, so that part is not clear. We used it as is, without tuning.
- **Adding SurvivalPFN to the blend changes nothing:** CV -0.0005, shift +0.0002.
- **Cost:** this run took 11 minutes on CPU, against 2.5 minutes for all 13 models in 6b.
- **TabPFN inside a blend:** see 6d.

**Be careful:** scores vary by about 0.03 between folds, folds overlap, and there are only 6 shift tests. Section 6f shows which gains are beyond luck. We also chose features, models and the submission on these same folds, so **the winning scores are a little optimistic** (selection bias). The shift groups are a rough stand-in, not the real trial.

### 6d. Choosing the second submission

Rule, decided before the scores came in (git cannot show this, because both were committed together): beat Cox + XGBoost on both tests, then take the higher average of CV and shift.
`kaggle_blend` is `family_blend` with martingale trees instead of the forest, because Kaggle does not ship the forest's library.

| Model | CV | Folds won vs Cox | Shift | Tests won | Average |
|---|---:|---:|---:|---:|---:|
| Cox + XGBoost (submitted first) | 0.6375 | 11/15 | 0.6130 | 5/6 | 0.6253 |
| kaggle_blend | 0.6428 | 14/15 | **0.6163** | 5/6 | 0.6296 |
| **kaggle_blend + TabPFN** | **0.6440** | 15/15 | 0.6157 | 5/6 | **0.6299** |

- TabPFN wins by 0.0003. **That is noise, not evidence.** We follow the rule anyway: changing it after seeing the result is how people fool themselves.
- In a real product I would ship the version without TabPFN: same quality, far faster, fewer dependencies, no licence question.
- A better rule for next time: "prefer the simpler model unless the gain is at least 0.005".

### 6e. Kaggle submissions

| Date | Model | CV | Shift | Public score |
|---|---|---:|---:|---:|
| 27 Dec 2026 | Cox + XGBoost, history + ECOG ([private notebook](https://www.kaggle.com/code/adi4r86/novartis-cox-xgb-blend)) | 0.6375 | 0.6130 | 0.69 |
| 27 Dec 2026 | Five-family blend + TabPFN v2 ([private notebook](https://www.kaggle.com/code/adi4r86/novartis-tabpfn-blend)) | 0.6440 | 0.6157 | **0.70** |

Both local tests and the public score moved the same way, which is reassuring but not proof: scores are rounded to two decimals
and the public board uses only about 320 patients. Forum users report 0.68-0.70 for a similar CV.
How it works: `scripts/build_kaggle_notebook.py` bundles the package into one offline notebook. Each notebook is a snapshot of the code at that time, so rebuild it before a new submission.

### 6f. Which gains are real? (`python scripts/run_significance.py`)

We resample the patients 1,000 times and compare each model with Cox on the same draws. "All" intervals are wider,
because they hold for all 12 comparisons at once. Use those after picking a winner.

| Model | CV gain over Cox | 95% interval, all | Shift gain | 95% interval, all |
|---|---:|---|---:|---|
| **Five-family blend (Kaggle version)** | **+0.012** | **+0.002 to +0.023** | +0.006 | -0.003 to +0.016 |
| Horizon classifiers | +0.007 | -0.014 to +0.028 | +0.000 | -0.017 to +0.018 |
| Cox + XGBoost | +0.007 | -0.003 to +0.016 | +0.003 | -0.005 to +0.011 |
| XGBoost | +0.003 | -0.015 to +0.021 | -0.007 | -0.022 to +0.008 |

![Gain of each model over Cox](reports/figures/gains_over_cox.png)

How to read it: a bar that touches the zero line means "could be luck".

- **Only the blend beats Cox beyond luck, and only on random patients.** Under shift nothing is proven.
- **TabPFN was checked later** (`reports/blending_vs_cox.csv`): its gain over Cox on CV is +0.012, but the interval includes zero. The blend with TabPFN does beat Cox on CV.
- **No single model beats Cox reliably.** Blending is what helps, probably because averaging removes noise.
- **Limits:** the models are not refitted, so luck in the training patients is not covered.

### 6g. New features: a lesson in fooling yourself

We tried nine new feature groups (`scripts/run_features.py`). "Timing" (time since first drug, time since surgery, early-stage diagnosis
within two years) looked best: +0.0055 on CV and +0.0044 under shift. Is it real?

1. **First idea, wrong:** test it again on new random folds. Those contain the same patients, so the lucky winner stays lucky.
   In a simulation with useless features, the winner still gained +0.0014 on "fresh" folds but lost 0.0025 on truly new patients.
2. **Better:** nested selection (`scripts/nested_features.py`). Pick the best group using only the training part of each fold, then score on the rest.

```mermaid
flowchart TB
    subgraph bad[Fooling yourself]
        a1[All patients] --> a2[Try 9 groups,<br/>keep the best]
        a2 --> a3[Score it on the<br/>same patients]
        a3 --> a4[Looks good: +0.006]
    end
    subgraph good[Nested selection]
        b1[All patients] --> b2[Training part]
        b1 --> b3[Held-out part]
        b2 --> b4[Try 9 groups,<br/>keep the best]
        b4 --> b5[Score the choice]
        b3 --> b5
        b5 --> b6[Honest: -0.001]
    end
```

| Honest estimate | Gain | 95% interval |
|---|---:|---|
| CV | -0.001 | -0.006 to +0.004 |
| Shift | +0.003 | -0.001 to +0.008 |

![Effect of each feature group](reports/figures/feature_groups.png)

- **Decision: not adopted, not submitted.** Timing was picked in 12 of 16 splits, so it is a candidate worth remembering, not a proven gain.
- **What clearly matters among the current features:** metastasis sites. Removing them costs about 0.02 on both tests.
- Vital signs, weight, ECG and quality of life showed no gain.

### 6h. Tuning: more search, worse model (`scripts/run_tuning.py`)

Nested cross-validation: for each of the 21 splits, 5 inner folds *inside the training part* choose the best of 9 Cox penalties and
40 random XGBoost settings (our current settings are always one of the options). The winner is then scored on patients that took no part in the choice.

| Tuned minus current settings | CV | 95% interval | Shift | 95% interval |
|---|---:|---|---:|---|
| Cox | -0.001 | -0.004 to +0.002 | -0.001 | -0.003 to +0.000 |
| XGBoost | **-0.006** | -0.012 to -0.001 | **-0.009** | -0.016 to -0.002 |
| Cox + XGBoost | -0.003 | -0.007 to +0.000 | -0.003 | -0.008 to +0.001 |

![Tuned against current settings](reports/figures/tuning.png)

- **Tuning did not help, and it made XGBoost worse.** Decision: keep the current settings.
- **The inner folds promised +0.006 for XGBoost, and we got -0.006 (CV) and -0.009 (shift).** The best of 40 noisy scores is partly just the luckiest one.
  Someone who reports the inner score would have announced a gain that does not exist.
- **The choice is unstable:** XGBoost got 15 different winning settings in 21 splits, from 1-level to 4-level trees. The data cannot tell these settings apart.
- **In plain words:** with about 600 progressions, sensible simple settings beat a search. The search costs more in luck than it gains in fit.
- **Limits:** one round of 5 inner folds is noisy; repeating it might choose better. Our current settings were picked by hand early in the
  project on the same patients, so they may be slightly favoured. This does not show that tuning never helps.

### 6i. Beyond the C-index: are the percentages right? (`scripts/run_calibration.py`)

The C-index checks only the *order*. A doctor may ask "what is the chance this patient is progression-free in 2 years?", and that number can be wrong even when the order is good.

```mermaid
flowchart LR
    A[Risk score] --> B{Two different<br/>questions}
    B --> C[Right order?<br/>C-index, AUC]
    B --> D[Right percentage?<br/>Calibration]
    C --> E[Brier score<br/>checks both at once]
    D --> E
```

| Measure | Plain meaning | Good value |
|---|---|---|
| AUC at 2 years | Of one patient who progressed by then and one who did not, how often is the first ranked higher? | 1.0; coin flip 0.5 |
| Brier score | Average squared error of the predicted chance | 0; compare with giving everyone the same chance |
| Calibration error | Group patients by predicted chance: how far is the prediction from what happened? | 0 points |

Five-family blend (no TabPFN) on patients not used for training. "Same chance" gives everyone the training average.

| | AUC 1y / 2y / 3y | Brier 1y / 2y / 3y | Same chance: Brier | Calibration error 1y / 2y / 3y |
|---|---|---|---|---|
| Random patients | 0.69 / 0.67 / 0.69 | 0.139 / 0.213 / 0.226 | 0.148 / 0.232 / 0.250 | 2 / 2 / 3 points |
| Unseen patient types | 0.66 / 0.64 / 0.65 | 0.141 / 0.221 / 0.242 | 0.147 / 0.235 / 0.257 | 6 / 8 / 10 points |

![Predicted against observed](reports/figures/calibration.png)

- **The predictions beat "same chance for everyone" at every horizon on both tests.** All six Brier intervals exclude zero (2 years: -0.019, -0.026 to -0.012 on CV;
  -0.014, -0.019 to -0.008 under shift). The gain is modest, 4-10%: progression is hard to predict from this data.
- **On random patients the percentages are about right** (2-3 points off).
- **On new kinds of patients the order partly survives, but the percentages do not.** They miss by 6-10 points. Example: trained on patients under 70, the model is
  about 10 points too pessimistic for patients aged 70+. It learned the average of its own patients, and the new group has another average.
- **We expected raw XGBoost percentages to be too extreme. They were not:** recalibrating on out-of-fold scores changed little on CV. Our trees are small and strongly regularised.
  Under shift it lowers the Brier score slightly, but we did not test that difference on its own.
- **"Same chance for everyone" is almost perfectly calibrated on random patients, and useless.** So never report calibration without a ranking measure.
- **For the competition this changes nothing**, because only the order counts. In a hospital I would recalibrate on local patients first.
- **Limits:** the intervals do not refit the models or the censoring curve. Each shift group is a fairly small sample, so part of its error is chance.

### 6j. Blending: equal weights against learned weights (`scripts/run_blending.py`)

Can we do better than a plain average of our six models (five families + TabPFN)? "Stacking" learns how much to trust each model.

```mermaid
flowchart LR
    A[Training part] --> B[5 inner folds:<br/>each model scores<br/>patients it has not seen]
    B --> C[Learn one weight<br/>per model]
    A --> D[Refit all six models]
    C --> E[Weighted average]
    D --> E
    E --> F[Score on<br/>held-out patients]
```

| Blend | CV | vs equal weights | 95% interval, all | Shift | vs equal weights | 95% interval, all |
|---|---:|---:|---|---:|---:|---|
| Equal weights (submitted) | 0.6440 | | | 0.6158 | | |
| Learned weights | 0.6430 | -0.001 | -0.004 to +0.002 | 0.6170 | +0.001 | -0.003 to +0.006 |
| Halfway between the two | 0.6440 | -0.000 | -0.002 to +0.002 | 0.6172 | +0.001 | -0.001 to +0.004 |
| Only the best single model | 0.6406 | -0.003 | -0.011 to +0.004 | 0.6135 | -0.002 | -0.010 to +0.006 |
| Equal weights without TabPFN | 0.6428 | -0.001 | -0.003 to +0.001 | 0.6163 | +0.001 | -0.002 to +0.003 |

![Learned against equal weights](reports/figures/blending.png)
![Learned weights per split](reports/figures/blend_weights.png)

- **Learned weights do not beat equal weights.** Every interval includes zero and every gain is under 0.005. Decision: keep equal weights.
- **The learned weights jump around:** TabPFN gets between 0 and 0.69, depending on the split. The six models rank patients in similar ways, so the data
  cannot say who deserves the credit. Equal weights have nothing to learn, so they cannot learn noise.
- **TabPFN is still unproven inside the blend** (0.001 on CV, nothing under shift). This agrees with 6d.
- **Method:** a Cox model on the six models' ranks, without negative weights, using out-of-fold scores only. Learning weights on scores of already seen patients would reward the model that overfits most.
- **Limit:** we tried one way of learning weights. With far more patients, stacking may well win.

### 6k. Domain adaptation: weight training patients by similarity (`scripts/run_weighting.py`)

The idea: if the target patients are older, let older training patients count more. Only the target group's *features* are used, never its outcomes.

```mermaid
flowchart LR
    A[Training patients] --> C[Small model:<br/>training or target?]
    B[Target patients,<br/>features only] --> C
    C --> D[Looks like the target:<br/>weight up to 10x]
    C --> E[Looks different:<br/>weight down to 1/10]
    D --> F[Train Cox and XGBoost<br/>with these weights]
    E --> F
```

"Full" uses these weights; "gentle" uses their square root. Both were fixed before seeing any score. Intervals hold for both versions at once.

| Weighted minus unweighted | CV | 95% interval | Shift | 95% interval |
|---|---:|---|---:|---|
| Cox, gentle | -0.002 | -0.004 to +0.000 | +0.003 | -0.002 to +0.008 |
| Cox, full | **-0.005** | -0.008 to -0.001 | -0.000 | -0.009 to +0.008 |
| XGBoost, gentle | +0.001 | -0.002 to +0.004 | -0.004 | -0.011 to +0.003 |
| XGBoost, full | +0.000 | -0.005 to +0.005 | -0.008 | -0.018 to +0.003 |
| Cox + XGBoost, gentle | -0.000 | -0.002 to +0.002 | -0.000 | -0.006 to +0.006 |
| Cox + XGBoost, full | -0.002 | -0.006 to +0.002 | -0.003 | -0.012 to +0.006 |

![Weighted against unweighted](reports/figures/weighting.png)

- **No proven gain anywhere.** Decision: not adopted. Because Cox + XGBoost did not improve, we did not extend it to the five-family blend.
- **A likely reason: weighting throws information away.** Full weights leave the information of only 38-62% of the training patients. For "test on recurrent",
  393 patients count like 163. On random folds there is no shift to correct, so weights only add noise.
- **Weighting cannot invent patients.** It helps when the target kind exists in training but is rare. De novo and recurrent patients can be told apart almost
  perfectly (AUC 0.98) even without the columns that define them, so there is little overlap to build on.
- **What it can never fix:** a feature that means something different in the target group. Weights change *who* counts, not what a feature means.
- **Two mistakes of mine, fixed before these results.** (1) I left out the last ECOG value as the group-defining column, but baseline + change gives it back; now all
  three ECOG columns are left out. The conclusion was the same in both runs. (2) I tried to measure how different the real trial patients are, but the local `test.csv`
  is a 6-patient placeholder. That question can only be asked inside a Kaggle notebook.

### 6l. New PyTorch models: 64 networks at once (`scripts/run_neural_ideas.py`)

On the GPU, 64 small networks train side by side (`ensemble.py`). Two ideas, with settings fixed in advance: a bigger DeepSurv ensemble, and a **neural additive model** (one tiny
network per feature, added up, so every feature has a curve you can read).

| Model | CV | vs Cox | 95% interval, all | Shift | vs Cox | 95% interval, all |
|---|---:|---:|---|---:|---:|---|
| DeepSurv, 3 networks | 0.6292 | -0.001 | -0.007 to +0.004 | 0.6078 | -0.002 | -0.006 to +0.002 |
| DeepSurv, 64 networks | 0.6292 | -0.001 | -0.006 to +0.004 | 0.6075 | -0.002 | -0.006 to +0.001 |
| Additive, 64 networks | 0.6300 | -0.001 | -0.008 to +0.006 | 0.6019 | **-0.008** | -0.015 to -0.001 |

![Neural ensembles against Cox](reports/figures/neural_ideas.png)

- **No gain.** Adding either one to the six-model blend changes it by less than 0.001. Not adopted.
- **Why the network cannot win: it has learned the Cox model.** Its ranking has a 0.986 rank correlation with Cox, and a straight line explains 99.7% of its output (section 8b).
  With strong regularisation and about 600 progressions, it finds no bends worth keeping.
- **More networks remove random noise, not shared mistakes.** All 64 see the same patients and settle on the same answer.

### 6m. Solved: why trees fail on recurrent patients (`scripts/run_recurrent_puzzle.py`)

Trained on de novo patients and scored on recurrent ones, trees reach 0.56-0.57 and Cox 0.61. Section 6b left this open.

```mermaid
flowchart TD
    A[393 de novo patients<br/>only 5 had prior drugs] --> B[Trees: too few<br/>to split on]
    A --> C[Cox: gives the feature<br/>a weight anyway]
    D[753 recurrent patients<br/>82% had prior drugs] --> E[Trees cannot use<br/>this information: 0.56]
    D --> F[Cox can,<br/>if the weight is right: 0.61]
    B --> E
    C --> F
```

![Hiding the prior-drug features](reports/figures/recurrent_puzzle.png)

| Test on the trained model | Cox | XGBoost | AFT | Martingale trees |
|---|---:|---:|---:|---:|
| As trained | 0.611 | 0.557 | 0.567 | 0.572 |
| Prior-drug features hidden | **0.559** | 0.557 | 0.567 | 0.572 |
| Trees may split off tiny groups | | 0.560 | 0.570 | 0.566 |
| Trained on recurrent patients instead | 0.636 | 0.639 | 0.642 | 0.626 |

- **Trees never used the prior-drug features:** hiding them changes their score by exactly zero. Hiding them costs Cox 0.053 (interval -0.097 to -0.008) and removes its whole lead over XGBoost.
- **My first guess was only half right.** I blamed the minimum leaf size, but smaller leaves did not help: with 5 patients, other splits always look better.
- **Cox was partly lucky.** Leave out those 5 patients and Cox falls to 0.558. Leave out just one of them and it lands anywhere from 0.594 to 0.623; leaving out one other patient gives 0.610 to 0.614.
- **Trees are not bad at recurrent patients:** trained on that kind of patient, they do as well as Cox.
- **What this changes:** "trees are weak under shift" rests mostly on one test, and that test rests on 5 patients. The general lesson: a model cannot learn a feature that hardly
  varies in training. Before a shift, check which features are nearly constant in training but not in the target.
- **This is a diagnosis on one test, not a reason to change the submission.**

### 6n. The full pipeline with Optuna and a gate (`scripts/run_pipeline.py`)

One command checks the data, tunes all five families of the blend together, tests the result on unseen patients and decides if it may replace the current model.

```mermaid
flowchart LR
    A[Check data] --> B[Optuna: 100 trials<br/>on training patients only]
    B --> C[Test on patients<br/>the search never saw]
    C --> D{Gate: 0.005 better<br/>and beyond luck?}
    D -- no --> E[Keep the current model]
    D -- yes --> F[Train on everyone<br/>and save as challenger]
```

| Tuned minus current | C-index | Gain | 95% interval |
|---|---:|---:|---|
| Promised by the inner folds | | +0.0053 | |
| Random patients | 0.6430 | +0.0002 | -0.003 to +0.003 |
| New patient types | 0.6164 | +0.0001 | -0.003 to +0.003 |

![Promised and real gain](reports/figures/promised_and_real.png)

- **The gate said no, on all three checks.** The current model stays.
- **The promised gain vanished completely.** The search had 14 settings and 100 tries for each of the 21 splits, so part of what it found was luck in the inner folds.
- **Better than the random search in 6h, which made XGBoost worse.** Likely reasons: 10 inner folds instead of 5, and a blend, where one badly tuned member matters less. We did not test which.
- **Optuna stopped about 19 of 100 trials early** (pruning), because they started worse than the others. That saves time, not accuracy.
- **Two searches, same answer:** settings are not what limits this model.
- **Limit:** the tuned blend used 200 trees per forest instead of 500, for speed. That may cost it a little.

### 6o. Visit patterns and signs of decline (`scripts/run_visits.py`)

The idea: a patient who gets worse may be seen more often, or stop coming. And the *slope* of weight, ECOG and pulse may say more than the last value.

```mermaid
flowchart LR
    A[Visit tables<br/>days 0 to 99] --> B[Visit pattern:<br/>how many, last day, gaps]
    A --> C[Getting worse:<br/>slopes, signs of decline]
    B --> D[Inner folds choose<br/>which to add]
    C --> D
    D --> E{Gate}
    E -- no --> F[Keep the current model]
```

| Added to the blend | Random patients (95% interval) | New patient types (95% interval) |
|---|---|---|
| Visit pattern | -0.006 (-0.011 to -0.001) | +0.000 (-0.005 to +0.005) |
| Getting worse | -0.004 (-0.009 to +0.002) | +0.000 (-0.005 to +0.005) |
| Both | -0.007 (-0.014 to +0.000) | +0.000 (-0.006 to +0.006) |
| Chosen by inner folds | -0.001 (-0.002 to +0.001) | +0.000 (-0.002 to +0.002) |

![Visit features](reports/figures/visit_features.png)

- **No gain. The gate said no, so nothing was submitted.**
- **The visit pattern alone scores 0.504, the same as guessing.** When a patient was seen says nothing here about later progression.
- **Useless features are not free:** with 1,146 patients, every extra column gives the model another chance to fit noise.
- **The inner folds protected us:** in 18 of 21 splits they kept the current features.
- **Limit:** this is registry data. Trials have fixed visit plans and fuller records, so the result may differ there. We cannot test that locally.

## 7. Models map

**The big idea:** most algorithms cannot handle "we stopped watching this patient". Each family below solves that differently.
Code: `models.py` (steps 1-3, 4b, 4c), `neural.py` (4a), `foundation.py` (5, 6), all in `src/novartis/`.

| Step | Family | How it handles censoring | Status |
|---|---|---|---|
| 1 | Cox (linear, XGBoost, CatBoost) | At each progression, compare that patient with everyone still being watched | done |
| 2a | Random survival forest | Splits patients into groups whose survival curves differ most | done |
| 2b | AFT | Predicts log time; a censored patient only gives a lower bound | done |
| 2c | Martingale residuals | Observed minus expected events becomes a normal regression target | done |
| 3 | Pairwise ranking | Trains only on pairs whose order is known, close to the metric | done |
| 4a | DeepSurv, DeepHit | Neural net with the Cox loss, or with a distribution over time bins | done |
| 4b | Discrete-time hazard | One row per patient per time interval, then normal classification | done |
| 4c | Horizon classifiers | "Progressed by day h?", reweighted for patients lost earlier (IPCW) | done |
| 5 | TabPFN v2 | Pretrained; needs a converted target such as 2c or 4c | done |
| 6 | SurvivalPFN | Pretrained on synthetic survival data; takes censoring directly | done |
| 7 | Blending | Average ranks of models that make different mistakes | first version done |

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

### Rules to respect (organisers' own replies in the forum)
- **Masked columns** ([thread](https://www.kaggle.com/competitions/novartis-breastcancer/discussion/771591)): do not try to recover their meaning. Use them as numbered codes only.
  We use a plain count of all `METALOC` columns (`n_meta_sites`). Others asked if that is fine; no answer yet.
- **Licences** ([thread](https://www.kaggle.com/competitions/novartis-breastcancer/discussion/769844)): they advise against *data* under non-commercial licences. The same reasoning likely applies to model weights, so avoid TabPFN 2.5 and newer. TabPFN v2 has been asked about, with no answer yet.
- **Test features** ([thread](https://www.kaggle.com/competitions/novartis-breastcancer/discussion/771221)): using them without labels, inside the notebook, is generally acceptable.
- **AI assistants** ([thread](https://www.kaggle.com/competitions/novartis-breastcancer/discussion/772695)): whether they may see patient-level rows is **unanswered**. Safe habit: share code and aggregate results only, never patient rows.
- **Code sharing:** no private sharing outside your team. Public sharing on Kaggle, for everyone, is allowed. The user made this repo public on 28 December 2026.
- **Releasing a model** (official rules, read 27 Dec 2026): not required; only winners hand over code, to Novartis. The data is "competition use only" and must not be redistributed.
  The rules do not say whether a trained model counts, so ask in the forum first. **Never publish the fitted TabPFN blend: it stores the training patients.** Plan: release code only, after the deadline.

### Useful to know
- `scikit-survival` and `lifelines` are not in Kaggle's image and submissions run offline. The forest needs an attached package, or use martingale trees instead.
- One participant's best public gain came from adding a model that *disagrees* with the blend, not from tuning weights ([thread](https://www.kaggle.com/competitions/novartis-breastcancer/discussion/772581)).
- Shrinking Cox towards published hazard ratios did not help another participant ([thread](https://www.kaggle.com/competitions/novartis-breastcancer/discussion/769465)).

## 8. Explainability

Code: `explain.py`. Rebuild with `python scripts/run_explain.py`, then `python scripts/plot_explain.py`.
Permutation, SHAP, LIME and gradients are measured on held-out patients. Cox coefficients and EBM importances come from the fitted model itself. All are averaged over 5 folds (the top-5 test uses 15), and only summaries are saved.

| Tool | Question it answers | Weak spot |
|---|---|---|
| Cox coefficients | How strongly does the linear model weigh it? | Correlated features share the credit |
| Permutation (own code) | How much worse is the ranking if I scramble it? | Noisy; misleading when features are correlated |
| SHAP | How far does it move each prediction? | Shows importance, not direction, once you average absolute values |
| LIME | What does a simple model say near this patient? | Depends on how it makes up fake patients |
| Captum (integrated gradients) | Same as SHAP, for a neural net | Depends on the baseline patient you choose |
| InterpretML (EBM) | What curve did each feature get? | Only as good as the model: it is a separate model |

![Importance by method](reports/figures/importance_by_method.png)
![Top features only](reports/figures/top_k_features.png)

**What we found**
- **Few features matter.** With 5 features picked by SHAP, the Cox + XGBoost blend scores 0.630, against 0.637 with all 38. Five random features give 0.566. The five are picked again inside each training fold, so this is a fair test.
- **Most methods agree on the main features:** masked site code `METALOC4`, time since the last prior drug, age group, last ECOG and time since diagnosis. There are exceptions: Cox ranks time since diagnosis only 14th.
- **LIME disagrees on the top feature.** It gives `METALOC4` 3% while SHAP gives 15%, on the *same* XGBoost model. A likely reason: LIME invents in-between values for a yes/no column.
- **SHAP is the most stable:** its ranking barely changes between folds (0.87 correlation). Permutation is the least stable (0.45-0.49), because scrambling one feature changes the score by little more than noise.

**Do not over-claim**
- Important to the *model* does not mean it *causes* progression.
- `METALOC4` and `RECSTATUS2` are masked. Report them as codes and never guess what they stand for (competition rule).
- All of this describes registry patients. It may differ in the trial.

### 8b. Captum in depth: is the explanation true? (`scripts/run_captum.py`)

An explanation always looks convincing. So we explain the 64-network DeepSurv in six ways and run tests that a wrong explanation would fail. Held-out patients, 5 folds.

```mermaid
flowchart LR
    A[Trained network] --> B[Captum: how much did each<br/>feature move the risk?]
    B --> C{Do the parts<br/>add up?}
    B --> D{Does hiding the top<br/>features hurt?}
    B --> E{Does it change if the<br/>model learned nothing?}
    B --> F{Same answer from<br/>another network?}
```

**What each method does**

| Method | Idea in one line | Parts add up to the prediction? (error) | Difference from Shapley, per patient |
|---|---|---:|---:|
| Shapley sampling | Add features in random orders, average each one's effect. Slow, our reference | 0% | 0% |
| Integrated Gradients | Walk from an average patient to this one, add up the slopes | 0% | 4% |
| DeepLift | Compare each neuron with its value for an average patient | 0% | 4% |
| Feature ablation | Hide one feature, see what changes | 9% | 7% |
| Gradient x input | Slope at this patient times the value. One step, no walk | 20% | 9% |
| GradientSHAP | Integrated Gradients against many real patients | 8% | 9% |

![What the network uses](reports/figures/captum.png)

**Test results**

| Test | Result | Pass? |
|---|---|---|
| Hide the top 5 features | C-index falls from 0.631 to 0.572; 5 random features: 0.621 | yes |
| Compare with an untrained network | rank correlation 0.36 | yes, mostly: it should be low |
| Compare with a network trained on shuffled outcomes | 0.15 | yes |
| Use a low-risk patient as the reference | 0.92 | stable, but not identical |
| One network against another | 0.92 | good |
| 3 networks against 3 others | 0.96 | better |
| 32 networks against 32 others | 0.995 | the real reason to train 64 |

- **All six methods agree here (at least 0.998), and that is not proof that they are good.** The network is 99.7% a straight line, and for a straight line these methods nearly coincide.
  On a strongly curved model they would differ more.
- **The untrained network scores 0.36, not 0.** The method also reflects how the inputs are spread, not only what was learned. That is why this check is worth doing.
- **64 networks do not predict better (6l), but they explain more reliably.**
- **Always name the reference patient.** "Important" means "compared with an average patient". Another reference changes the ranking a little.

**A model that needs no explainer:** the additive model's curves are the whole model.

![Curves of the additive model](reports/figures/additive_curves.png)

- Time since diagnosis is the one clearly bent curve: flat at first, then lower risk for a long time since diagnosis. Cox can only draw straight lines.
- The price: it is weaker than Cox on new patient types (-0.008). The curves describe the model, not causes, and the band shows only disagreement between networks.

### 8c. What drives the submitted model? (`scripts/run_blend_shapley.py`)

This explains the model we really submitted: all six members, TabPFN included. We hide feature groups in all 1,024 possible combinations and measure the score each time.
That gives **exact** Shapley values: each group's fair share of the score. Held-out patients, every patient once.

```mermaid
flowchart LR
    A[10 feature groups] --> B[1,024 combinations<br/>of hidden groups]
    B --> C[All six models score<br/>the held-out patients]
    C --> D[C-index of each<br/>combination]
    D --> E[Fair share<br/>of each group]
```

![Where the score comes from](reports/figures/blend_drivers.png)

- **From random (0.500) to 0.640 is 14 points. Two groups earn half of them:** metastasis sites (3.9) and prior drugs (3.2).
- Age and menopause (2.0), diagnosis (1.9) and receptors and grade (1.5) are also clear of zero.
- **Not proven:** ECOG, event and drug counts, current therapy, dose action, prior surgery and radiation. Their intervals include zero.
- **Blue bar against orange diamond:** the diamond is what we lose if only this group is hidden. It is smaller, because the groups overlap: when one is
  missing, others fill in. Age earns 2.0 points, but hiding it alone costs only 0.7. "I removed it and little changed" does not mean "it carries no signal".
- **The six models largely agree** on the two top groups. TabPFN leans more on diagnosis (16% of its total effect, against 6% for Cox).
- The five-fold score here is 0.640, not 0.644, because it uses 5 of the 15 folds.

### 8d. Case study: three typical patients

Built from real held-out patients, but **no single person is shown**: each case is the average of more than 100 patients with similar predicted risk (lowest, middle and highest tenth).

![Three typical cases](reports/figures/typical_cases.png)

| | Low risk | Middle | High risk |
|---|---:|---:|---:|
| Patients | 111 | 111 | 115 |
| Risk score (0-100) | 7 | 48 | 93 |
| Aged 70+ | 65% | 32% | 23% |
| ECOG 1+ | 17% | 48% | 58% |
| Masked site code METALOC4 | 0% | 5% | 82% |
| Had prior drugs | 48% | 44% | 90% |
| **Really progression-free after 1 year** | **97%** | 84% | **64%** |
| **After 3 years** | **80%** | 46% | **28%** |

**How to tell it in an interview:** "The model puts these patients in the top tenth. Mostly because of the metastasis sites, +23 points, and earlier drug treatment, +14. And it was right
as a group: after three years only 28% were progression-free, against 80% in the lowest tenth. For one single patient it can still be wrong: 28% of the high-risk group did well."

- **Good at the ends, unsure in the middle.** A C-index of 0.64 sounds weak, yet the two ends are clearly different. That is where such a model could be useful.
- Older patients have *lower* predicted risk here. That is a pattern in this registry, not advice.
- `METALOC4` is a masked code. We report it and do not guess what it means.

## 9. Engineering

| Part | Where | What it does |
|---|---|---|
| CI | `.github/workflows/ci.yml` | On every push to main and every pull request: lint, tests, build the Docker image, start it, score one patient |
| Made-up patients | `synthetic.py` | Made-up values in the main real columns (a subset), no real record. CI never sees competition data |
| Tracking | `tracking.py` | Runs go into a local MLflow database; scores also go to a private W&B dashboard (guide below) |
| Tuning and gate | `tuning.py`, `run_pipeline.py` | Data check, Optuna search, honest test, and a gate that a new model must pass |
| Serving | `serving.py`, `api.py`, `Dockerfile` | Scores patients over HTTP with the five-family blend, without TabPFN |
| Drift | `drift.py` | PSI per feature: do new patients look like the training patients? |

```mermaid
flowchart LR
    subgraph train[Training]
        t1[Real data] --> t2[Feature code] --> t3[Five models] --> t4[model.joblib]
    end
    subgraph serve[Serving in Docker]
        s1[Patient as JSON] --> s2{Valid and<br/>before day 99?}
        s2 -- no --> s3[HTTP 422]
        s2 -- yes --> s4[Same feature code] --> s5[Risk 0 to 1]
        s4 --> s6[Drift check]
    end
    t4 --> s5
```

### The experiment dashboard (Weights & Biases)

**Open it: [wandb.ai/aditya_wandb/novartis-progression](https://wandb.ai/aditya_wandb/novartis-progression)** (private: log in with your own account)

```mermaid
flowchart LR
    A[Run an experiment] --> B[Scores saved offline<br/>on this machine]
    B --> C[bash scripts/sync_wandb.sh]
    C --> D[W&B dashboard:<br/>sort, filter, compare]
    A --> E[MLflow: the same scores,<br/>local only]
```

**What the names mean.** One run is one model. `models: xgb, history+ecog` = experiment stage, model, feature set.

| Column | Meaning | How to read it |
|---|---|---|
| `cv` | C-index on random patients | Higher is better; 0.5 is random |
| `shift` | C-index on new patient types | The one to trust for the trial patients |
| `cv_vs_ref`, `shift_vs_ref` | Gain over Cox | Under 0.005 counts as unproven |
| `cv_won`, `shift_won` | Tests won against Cox | Out of 15 and out of 6 |
| `cv_std` | Spread between folds | About 0.03, much larger than most gains |
| `cv_gain`, `cv_low`, `cv_high` | Pipeline runs: gain and 95% interval | Real only if `cv_low` is above 0 |
| `promised` | Pipeline runs: gain on the inner folds | If it is far above `cv_gain`, the search fooled itself |

**Five things to try**
1. **Sort:** open the *Runs* table and sort by `cv`, then by `shift`. Watch `tabpfn_martingale` fall below `cox`.
2. **Show columns:** in the table, use *Columns* to show only `model`, `stage`, `cv` and `shift`.
3. **Draw the trade-off:** *Add panel* → *Scatter plot*, x = `cv`, y = `shift`. Top right is what we want: good on both.
4. **Group:** group the runs by `stage` or `features` to see that using all features scores lower.
5. **Compare two runs:** tick both and look at the difference in settings and scores.

**Good to know**
- `cox, history+ecog` appears once per stage, because it is the reference each time. The scores are the same.
- Each run holds final scores, not training curves, so W&B's line charts show a single point.
- The dashboard has no confidence intervals for the older runs. Section 6f does. Never pick a winner by sorting alone: the top of a sorted list is partly luck.
- **Privacy:** only settings and scores are uploaded. No patient data, code, file paths or machine names.
- **Setup on another machine:** put your key in `/var/tmp/$USER-novartis/wandb.key` and run `chmod 600` on it. Never commit it.

### Three design decisions to be able to defend
1. **A patient's score must not depend on who else is in the request.** The Kaggle blend ranks patients against each other, so one patient alone would always get the same score. The API gives each model's percentile within the training population and averages them, and a test checks that scoring alone and in a group agree.
2. **One feature function for training and serving.** The API rebuilds the training tables and calls the same `build_features`. This greatly reduces training-serving skew, one of the most common production bugs. The mapping from the request to tables is still separate code, so it has its own tests.
3. **Reject the future.** Any record after day 99 gets HTTP 422, and so does a misspelt field. Silent errors are worse than loud ones.

### Does the drift alarm work? (`python scripts/check_drift.py`)

| New patients | Features on alert | Largest PSI |
|---|---:|---:|
| De novo (trained on recurrent) | 11 of 38 | 10.5 |
| Recurrent (trained on de novo) | 8 | 4.7 |
| Age 70+ / under 70 | 2 / 1 | 9.8 / 1.2 |
| ECOG 0 / 1+ | 3 / 3 | 1.1 / 10.1 |
| 400 random patients, repeated 200 times | 0 every time | 0.03 on average |

- It catches every group change and never raised a false alarm on random patients.
- Part of this is easy by design: the age groups differ in age. The de novo split is the real demonstration, because many other features move with it.
- A PSI of 10.5 is the maximum for a yes/no feature that flips completely, here the one that defines the group. The 11 alerts say more than that number.
- The false-alarm test used 400 patients. The API accepts 100, where PSI is noisier; that is not tested.
- **Limit:** drift says the patients changed, not that the predictions got worse. That needs outcomes, which arrive months later.

### Speed
One patient takes about 150 ms and 1,000 take about 230 ms (local Docker, laptop CPU). Most of it is fixed overhead, so batching pays off.
The first version took 277 ms: the tree model started worker threads just to score a single row.

### Known gaps
- The API averages percentiles, while our tests rank patients within a batch. On random patients the order is almost the same, but on the shifted groups the C-index differed by up to 0.006.
- No login, rate limit or request logging, so do not put this on the internet as it is.
- The image is about 800 MB, partly because XGBoost brings an NVIDIA library we do not use.

## 10. Interview questions from this stage

Answer out loud in under 90 seconds, write your version, and only then open the model answer. Do not learn them by heart: interviewers ask "why?" next.

1. Why not predict the number of days with normal regression?
   > *your answer*

   <details><summary>Model answer</summary>

   For 47% of patients we never saw a progression. We only know "at least this many days". Normal regression would either drop them, which removes mostly the patients who do well, or treat the last day seen as the progression day, which is wrong. Survival models use the partial information. The competition also scores only the order, so I do not need the exact day.

   </details>

2. What is the C-index, and how is it related to AUC?
   > *your answer*

   <details><summary>Model answer</summary>

   Take every pair of patients where we know who progressed first. The C-index is the share of pairs where the model gave the earlier one the higher risk. 0.5 is random, 1.0 is perfect. AUC is the same idea for yes/no outcomes: the chance that a positive ranks above a negative. The C-index extends it to times and skips pairs we cannot order because of censoring.

   </details>

3. How did you make sure there was no data leakage?
   > *your answer*

   <details><summary>Model answer</summary>

   Three layers. First, time: features may only use records up to day 99, and the code refuses later rows. Second, statistics: medians, clipping and scaling are learned inside each training fold. Third, choices: settings, features and blend weights are chosen with inner folds, never on the patients that score them. One honest gap: undated totals in the data cannot be checked, so I rely on the organisers there.

   </details>

4. Why did adding more features make the model worse?
   > *your answer*

   <details><summary>Model answer</summary>

   I went from 38 to 65 features by adding all visit data, and the blend dropped from 0.638 to 0.627. With about 600 progressions, each extra weak feature gives the model another chance to fit noise. Many were also mostly missing: over 60% of patients had no usable quality-of-life change. Trees suffered most, especially on new kinds of patients.

   </details>

5. Why compare models on the same folds instead of comparing two averages?
   > *your answer*

   <details><summary>Model answer</summary>

   Some folds are simply harder, and scores vary by about 0.03 between folds. Our model differences are about 0.01, so they would drown in that. On the same folds both models face the same patients, the difficulty cancels, and I can look at the difference directly. I then bootstrap patients to get an interval for it. The folds overlap, so I do not treat 15 folds as 15 independent experiments.

   </details>

6. Your test data comes from a different population. What do you do?
   > *your answer*

   <details><summary>Model answer</summary>

   First I measure it: I built six tests that train on one kind of patient and score another, for example de novo against recurrent. Then I prefer changes that hold on both random folds and those tests. I also tried weighting training patients by similarity to the target, and it gave no proven gain. My tests are only a stand-in for the real trial, and I say so.

   </details>

7. Why average ranks instead of raw predictions?
   > *your answer*

   <details><summary>Model answer</summary>

   The models speak different languages. Cox gives a log-risk, AFT a log time, trees a residual. Averaging raw values would let the one with the largest spread dominate. Ranks put them on one scale, and the metric only looks at order. The price: I lose how far apart patients are, and a rank depends on who else is in the batch, which matters for an API.

   </details>

8. Name three ways to train on censored data, and one weakness of each.
   > *your answer*

   <details><summary>Model answer</summary>

   Cox compares each patient who progresses with everyone still being watched; it assumes a feature multiplies risk by the same factor at all times. AFT predicts log time and uses censored patients as a lower bound; it assumes a shape for the time distribution. Horizon classifiers ask "progressed by day h?" and reweight for lost patients; they need a chosen horizon and a good model of who gets lost.

   </details>

9. What is a martingale residual, and why does it let you use any regression model?
   > *your answer*

   <details><summary>Model answer</summary>

   It is the observed number of events, 0 or 1, minus the number expected for someone watched that long. Early progression gives about +1; a long time without progression gives a clearly negative number. So a censored time becomes one ordinary number, and any regression model can learn it. The weakness: it squeezes time and event into one value, so some information is lost.

   </details>

10. If C-index is the metric, why not optimise it directly?
   > *your answer*

   <details><summary>Model answer</summary>

   The C-index counts pairs, so it moves in steps. A tiny change in the model usually changes no pair, so the gradient is zero and there is nothing to follow. I use a smooth stand-in: a logistic loss on each comparable pair. Our pairwise model does this. It scored 0.634 against 0.631 for Cox, which is not a proven gain.

   </details>

11. Five different models score almost the same. What does that tell you?
   > *your answer*

   <details><summary>Model answer</summary>

   The limit is probably the data, not the algorithm. They all find the same few strong signals, and what is left is noise or was never measured. So I would look for better data before a sixth model. If their mistakes differ, averaging still helps: our blends beat Cox beyond luck on random patients, and no single model did.

   </details>


12. Your boosted trees win on CV but have a lower average under shift, and one of six shift tests causes it. Which model do you ship, and what do you check first?
   > *your answer*

   <details><summary>Model answer</summary>

   I ship the blend, because it holds up best on both tests, or Cox if simplicity matters most. First I check the failing test: trained on de novo, scored on recurrent patients, the trees lose about 0.05. I hid one feature group at a time. Hiding prior drugs changed the trees by exactly zero, so they never used it: only 5 of 393 training patients had prior drugs. Cox did use it, and without those 5 patients it falls to the same level as XGBoost. So that test shows missing information in training, not that trees are bad, and Cox was partly lucky.

   </details>

13. What is IPCW, and what goes wrong if you just drop censored patients?
   > *your answer*

   <details><summary>Model answer</summary>

   Inverse probability of censoring weighting. If only half of the patients are still being followed at two years, each one we can see counts double, to stand in for a similar one who was lost. If I drop censored patients, I keep all early progressions but lose many patients who were doing well, so risk looks too high. IPCW assumes that being lost does not depend on the patient's hidden risk.

   </details>

14. What does DeepSurv change compared with Cox? What does DeepHit no longer assume?
   > *your answer*

   <details><summary>Model answer</summary>

   DeepSurv keeps the Cox loss and swaps the linear score for a neural net, so it can learn curves and interactions, but it keeps proportional hazards. DeepHit drops that assumption: it predicts a probability for each time bin, so risk curves may cross. With 1,146 patients neither beat plain Cox (0.629 and 0.624 against 0.631).

   </details>

15. How can a pretrained model predict on your table without training on it? Ours had the best CV: why not simply ship it?
   > *your answer*

   <details><summary>Model answer</summary>

   TabPFN was trained on a huge number of synthetic tables. My training patients are given to it as context, a bit like examples in a prompt, and it predicts the new ones in one pass, with no weight updates. It had the best CV of any single model (0.644) but was below Cox on the shift tests. It is also slower and raises a licence question, and inside the blend it adds only 0.001, which is not proven.

   </details>

16. Why fix the number of epochs instead of keeping the best validation epoch?
   > *your answer*

   <details><summary>Model answer</summary>

   If I keep the epoch with the best validation score, I have used the validation patients to make a choice, so that score is too optimistic. With small folds the best epoch is partly luck. I fix the number in advance, or choose it with an inner split, and keep the outer fold only for scoring.

   </details>

17. SHAP and LIME disagree on the most important feature of the same model. What do you do?
   > *your answer*

   <details><summary>Model answer</summary>

   I do not pick the one I like. I check how each works. LIME invents patients near the real one, and for a yes/no feature it can invent impossible in-between values. That is a likely reason it gave METALOC4 3% where SHAP gave 15%. SHAP was also more stable across folds. Then I test directly: with only the five features SHAP picks, the model keeps 0.630 of 0.637.

   </details>

18. A doctor asks: "so this feature causes progression?" What do you say?
   > *your answer*

   <details><summary>Model answer</summary>

   No. The model uses it to predict; that does not make it a cause. It could be a sign of something else, such as how advanced the disease already is. A cause needs a different design: ideally a randomised trial, or a careful causal analysis with stated assumptions. This model says who may need attention, not what to change.

   </details>

19. How would you check that an explanation is actually right?
   > *your answer*

   <details><summary>Model answer</summary>

   I test what it claims. If these features matter, a model with only those should keep most of the score, and random ones should not: 0.630 against 0.566 with five features. I also check that it stays stable across folds, and that several methods agree. On made-up data where I know the truth, the method should find it.

   </details>

20. Your model ranks patients within a batch. What breaks when you put it behind an API?
   > *your answer*

   <details><summary>Model answer</summary>

   Alone in a request, a patient is always first of one, so everyone gets the same score. The score would also change depending on who else is in the request. I fixed it by comparing each patient with the training population instead: every model gives a percentile, and I average those. The percentiles come from out-of-fold predictions, because scores on patients a model has already seen are too extreme.

   </details>

21. What is training-serving skew, and how did you prevent it?
   > *your answer*

   <details><summary>Model answer</summary>

   The features in production are computed differently from those in training, so the model gets inputs it never learned from, usually without any error. I use one feature function for both. The API turns the JSON request into the same tables and calls the same code. That conversion is separate code, so it has its own tests. Misspelt fields and records after day 99 are rejected.

   </details>

22. Outcomes arrive months later. How do you monitor the model until then?
   > *your answer*

   <details><summary>Model answer</summary>

   I watch the inputs. For each feature I compare new patients with training patients using PSI. It raised alerts for every group change I simulated, and none in 200 random samples of 400 patients. I would also watch missing values, error rates and the spread of scores. But drift only says the patients changed, not that the model is wrong. When outcomes arrive I check the ranking and the calibration.

   </details>

23. How do you test an ML pipeline in CI when the data is confidential?
   > *your answer*

   <details><summary>Model answer</summary>

   CI never sees real data. A script makes up patients with the main real columns but random values. The tests check behaviour, not scores: late records are rejected, a patient gets the same score alone or in a group, my C-index matches a trusted library. CI also builds the Docker image, starts it and scores one made-up patient. Quality on real data is measured separately.

   </details>

24. A single prediction is slow. How do you find out why?
   > *your answer*

   <details><summary>Model answer</summary>

   I measure before I guess. I time the parts: reading the request, building features, each model. Then I compare one patient with 1,000. It was about 150 ms against 230 ms, so most of the cost is fixed, not per patient. An earlier version took 277 ms because the tree model started worker threads just to score one row. Using a single thread there fixed it.

   </details>

25. You tried nine feature groups and one looks good. How do you check it honestly?
   > *your answer*

   <details><summary>Model answer</summary>

   I repeat the whole choice inside each training fold: try all nine groups there, keep the best, and score that choice on patients that were not involved. My best group looked like +0.006, but the honest estimate was -0.001 on random patients and +0.003 under shift, and both intervals include zero. So I did not adopt it.

   </details>

26. Why are new random folds not new evidence?
   > *your answer*

   <details><summary>Model answer</summary>

   They are the same patients, only shuffled. If a feature fits these 1,146 patients by luck, it fits them in every shuffle. In a simulation with useless features, the winner still gained 0.0014 on fresh folds but lost 0.0025 on truly new patients. New evidence needs new patients, or a choice made without the patients that score it.

   </details>


27. You tuned XGBoost and it got worse. How can that happen?
   > *your answer*

   <details><summary>Model answer</summary>

   I tried 40 settings and kept the best on inner folds. With noisy scores the best of 40 is partly the luckiest. The inner folds promised +0.006, but on patients not used for tuning it was 0.006 worse, and 0.009 worse under shift. The winner also kept changing: 15 different winners in 21 splits. So I kept simple settings. This is one search on small data; it does not mean tuning is useless.

   </details>

28. Your model ranks well. Can a doctor trust the percentage it shows?
   > *your answer*

   <details><summary>Model answer</summary>

   Those are two questions. Ranking is order; calibration is whether "70%" really happens 70% of the time. On random patients our percentages were 2-3 points off, which is good. On new kinds of patients they were 6-10 points off, while the order partly survived. So I would show percentages only after recalibrating on local patients.

   </details>

29. Why not learn the blend weights?
   > *your answer*

   <details><summary>Model answer</summary>

   I tried, with out-of-fold scores so the weights are not fooled by overfitting. It gave -0.001 on random patients and +0.001 under shift, both within noise. The weights jumped around: TabPFN got between 0 and 0.69. The models are similar, so the data cannot say who deserves the credit. Equal weights have nothing to learn, so nothing to overfit.

   </details>

30. What is importance weighting, and when does it fail?
   > *your answer*

   <details><summary>Model answer</summary>

   I train a small model to tell training from target patients using features only, and give more weight to training patients who look like the target. It helps when the target kind is present but rare in training. It fails when the groups hardly overlap, because no weight creates missing patients, and when a feature means something different in the target. Here it gave no proven gain and cut the useful sample to 38-62%.

   </details>

31. How do you know an explanation is true and not just plausible?
   > *your answer*

   <details><summary>Model answer</summary>

   I try to break it. The parts should add up to the prediction. Hiding the top features should hurt more than hiding random ones: 0.572 against 0.621 in our network. An untrained network, or one trained on shuffled outcomes, should give a different explanation: the rank correlations were 0.36 and 0.15. And another training run should agree: 0.92 for single networks, 0.995 for groups of 32.

   </details>

32. Six explanation methods agree. Is that strong evidence?
   > *your answer*

   <details><summary>Model answer</summary>

   Not by itself. Our network is 99.7% a straight line, and for a straight line these methods give nearly the same answer. They also share ideas, so they can share mistakes. I trust the tests against reality more: what happens to the score when I hide the features?

   </details>

33. Your model has a C-index of only 0.64. Is it useless?
   > *your answer*

   <details><summary>Model answer</summary>

   No, but its use is limited. In the highest tenth of predicted risk, 28% were still progression-free after three years; in the lowest tenth, 80%. So it separates the extremes well. In the middle it says little, and for one single patient it is often wrong. I would use it to choose groups, for example for a trial or for closer follow-up, not to decide one person's treatment. It also needs a test on patients from another source first.

   </details>

34. You hide a feature and the score hardly changes. Is the feature useless?
   > *your answer*

   <details><summary>Model answer</summary>

   Not necessarily. Other features may carry the same information. In our model, hiding age alone costs 0.7 points, but its fair share over all combinations is 2.0. Shapley values average over every combination, so they show this overlap. For ten groups that is 1,024 combinations, which I could compute exactly. For 38 single features it would be far too many, so there I would sample.

   </details>

**Code to explain line by line:** `cindex` in `metric.py`, then `cox_loss`, `martingale_residuals` and `pairwise_loss` in `models.py`.

<details><summary>What each function does, step by step</summary>

- **`cindex`:** take each patient who progressed (rows) against everyone (columns). A pair is usable if the other was still being watched. Count 1 if the
  risk order is right and 0.5 for a tie, then divide by the number of usable pairs.
- **`cox_loss`:** patients are sorted by time, longest first, so a running sum gives "everyone still being watched". For each progression, the loss asks how large
  that patient's share of the total risk was. The gradient is that patient's features minus the risk-weighted average of the group. L2 keeps weights small.
- **`martingale_residuals`:** at each time, divide progressions by patients at risk and add these up. That is the expected number of events. Return observed minus expected.
- **`pairwise_loss`:** for each usable pair, the margin is the risk of the earlier patient minus the risk of the later one. The logistic loss is small when the margin is clearly positive.

</details>

### Interview kit

```mermaid
flowchart LR
    A[Problem<br/>rank patients by risk] --> B[Hard part<br/>censoring, new kind<br/>of patients]
    B --> C[What I built<br/>two tests, five-model blend,<br/>API]
    C --> D[Result<br/>0.644 CV, 0.70 public<br/>with TabPFN added]
    D --> E[Lesson<br/>most ideas failed<br/>an honest test]
```

**60-second pitch** (about 145 words; practise it, then use your own words)

> I built a model that ranks breast cancer patients by how soon their disease is likely to get worse, using their history and the first 99 days of treatment.
> Two things made it hard. For almost half of the patients we never see the outcome, so I used survival models. And half of the final score comes from clinical-trial
> patients, a group I have no training data for. So I judged every idea on two tests: random patients, and kinds of patients the model had never seen. The best model is
> an equal-weight blend of different model families. It scored 0.70 on the public leaderboard, where 0.5 is random. I also built an API with Docker, CI and drift checks.
> The main lesson was honesty: tuning, new features, learned weights and domain adaptation looked promising, but none was a proven gain when I tested it properly. I can show you why.

**CV bullet points** (pick three; use only what you can explain)

- Built a survival-analysis pipeline in Python to rank 1,146 breast cancer patients (47% censored) by progression risk; cross-validated C-index 0.644, public leaderboard 0.70.
- Designed a validation scheme with nested cross-validation, six population-shift tests and paired bootstrap intervals; it stopped tuning, feature and stacking changes that looked
  like gains but were not.
- Compared 13 models, including Cox, gradient boosting, neural networks and pretrained tabular models; only equal-weight blends beat Cox beyond chance, on random patients.
- Served the model through a FastAPI service in Docker, with input checks against data leakage, drift monitoring and CI on synthetic patients; about 150 ms per prediction.
- Checked probability calibration at 1-3 years: 2-3 points error on familiar patients, 6-10 on new patient groups.

**Be ready for these follow-ups**
- *"Is 0.70 good?"* It is in the range forum users report for honest models. The public board uses only about 320 patients, so 0.01 is often noise. I do not know the final trial result yet.
- *"What was your part?"* Say openly that you worked with an AI assistant. Then explain a decision and its reason. That is why you must be able to explain every line.
- *"What would you do next?"* Get better data before more models; test the timing features on new patients; recalibrate before any real use.

## 11. My reading notes

| Date | Resource | What they did and why | What I doubt |
|---|---|---|---|
| | | | |

## 12. Roadmap

Done: data checks, features, 13 models, shift tests, 2 submissions (public 0.70), explainability, API, Docker, CI, drift checks.

### Current plan (started 27 Dec 2026)

Every step ends with a result in these notes, whether it worked or not.

- [x] A. **Is the gain real?** Only for the five-family blend, on random patients (6f)
- [x] B. **Tuning done honestly:** no gain. Tuned XGBoost is worse than our simple settings on both tests (6h)
- [x] C. **Features that survive shift:** none of nine new groups is proven, none adopted (6g)
- [x] D. **Domain adaptation:** weighting training patients by similarity gives no proven gain (6k)
- [x] E. **Blending:** learned weights do not beat equal weights (6j)
- [x] F. **Beyond the C-index:** percentages are about right on random patients, but 6-10 points off on new kinds of patients (6i)
- [x] G. **API:** percentiles now come from out-of-fold predictions
- [x] H. **Interview kit:** 34 model answers, a 60-second pitch and CV bullet points (section 10). Next: practise out loud

- [x] I. **More PyTorch:** 64-network ensembles and an additive model give no gain (6l); Captum explanations pass most truth tests (8b)
- [x] J. **Why trees fail on recurrent patients:** 5 training patients decide it (6m)
- [x] K. **Explain the submitted model:** metastasis sites and prior drugs earn half of the score (8c); case study of three typical patients (8d)
- [x] L. **End-to-end pipeline:** Optuna, gate, MLflow and W&B work; 100 trials per split gave no real gain (6n)
- [x] M. **Visit patterns and signs of decline:** no gain; the pattern alone is no better than guessing (6o)

Kaggle submissions: only when a change beats the current best on both local tests by more than noise, never to tune on the leaderboard.
