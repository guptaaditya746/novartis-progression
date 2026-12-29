# Ideas log (Novartis progression)

## To try

Use [NOTES.md, sections 6 and 12](../NOTES.md) for the full experiment record. Reuse the same 15 random folds and six population shifts. Fit transformations inside training folds. Keep patient-level outputs private.

### 1. Can a simpler blend reproduce the submitted ranking?

Build a cost versus accuracy curve by dropping one model family at a time, then distil the blend into a compact survival model using inner out-of-fold predictions. Compare both options with the full blend and Cox on identical outer folds. Measure latency and memory.

**Decision.** For a cheaper replacement, propose a maximum loss of 0.005 C-index on both evaluations. Require the paired lower bounds to clear −0.005 and at least halve inference time. Report each shifted group.

### 2. Can a shared prior-treatment effect help trees transfer?

Estimate a regularised effect of prior drugs from training patients and give trees a survival-model offset for the remaining risk. Compare with Cox, plain trees and the existing blend. Test both directions of the de novo versus recurrent shift. Vary training support for prior treatment in a separate sensitivity study.

**Decision.** Look for a gain of at least 0.005 over the blend on both random and shifted evaluations, with paired patient intervals above zero. Report instability when only a few exposed patients drive the estimate.

### 3. Can survival probabilities stay calibrated across populations?

Compare the current probability estimates with a pooled baseline-hazard recalibration and a partially pooled subgroup version. Learn calibration from inner held-out predictions. Evaluate only horizons with adequate follow-up and estimate censoring weights within training data.

**Decision.** Require lower censoring-adjusted Brier error on shifted groups without a material loss of ranking. Show calibration curves and uncertainty by group. Keep claims limited to registry data.

After each run, record the date, revision, split, compute used, paired scores, uncertainty and artifact link. Move the idea to the matching section below. Keep inconclusive results labelled as such.

## Tried: worked

| Idea | Result | Note |
| --- | --- | --- |
| Five-family blend against Cox | Random-fold C-index gain +0.012, simultaneous interval +0.002 to +0.023 | Shift gain remains uncertain. See [section 6f](../NOTES.md). |

## Tried: did not work (and why)

| Idea | Result | Why |
| --- | --- | --- |
| Tune XGBoost | Worse on both evaluations | The apparent gain disappeared on outer splits. See [sections 6h and 6n](../NOTES.md). |
