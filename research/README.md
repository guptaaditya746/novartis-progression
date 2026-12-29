# Survival model simplification

**Can a compact model preserve ranking under population shift?**

Proposed follow-up. Execution is pending. [Existing project](../README.md) · [Ideas and prior decisions](../docs/ideas-log.md) · [Learning notes](../NOTES.md)

## Reading and reproduction

Concordance depends on comparable patient pairs and censoring. The existing study reports a small incremental benefit from TabPFN. [Read the reference](https://scikit-survival.readthedocs.io/en/stable/user_guide/evaluating-survival-models.html)

Start with [the existing project entry point](../scripts/run_experiments.py). Match its split, preprocessing, scorer and compute budget before changing one factor. Record the upstream revision, dataset version, reported value, reproduced value and difference. If the population or metric differs, report the two estimates separately.

## Comparison

| Choice | Proposed design |
| --- | --- |
| Reference | full submitted blend |
| Candidate | distilled survival model |
| Outcome | concordance index (higher is better) |
| Independent unit | independent validation cohort |
| Development grid | distillation weight · 0.25, 0.5, 0.75 |

Fit teacher predictions inside training folds. Compare random and shifted populations separately. Keep the existing paired patient bootstrap for overlapping folds.

**Source fields.** cohort, split, aggregate C-index, inference time and model revision only. Keep raw data in its authorised environment. Export only paired aggregate scores. Check missingness, duplicate IDs, group sizes, outliers, failed runs and split overlap before fitting. Keep the same cases across settings.

## Interview questions

**How is the endpoint calculated?** Concordance counts correctly ordered comparable pairs with half credit for tied risks. Use the project scorer and censoring convention.

**What could produce a misleading win?** The six shift tests reuse patients. Never enter them as independent cohorts. Use only disjoint cohort aggregates here and keep patient records in the authorised environment.

**Why compare in pairs?** For matched scores A and B, Var(B − A) = Var(A) + Var(B) − 2 Cov(A,B). Shared difficulty can reduce the variance of the difference. Equal group weights answer a different question from pooling all cases.

## Next decision

Check the original study criteria first. Freeze the setting on development scores. Inspect the held-out effect, its interval and the failure cases before accepting a change. Treat this replay as exploratory wherever the project specifies a different scorer, weighting or multiple-testing rule.

[Remote workflow](REMOTE.md) · [Machine-readable grid](study.json) · [Paper draft](manuscript.md)
