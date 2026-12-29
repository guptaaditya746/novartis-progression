# Survival model simplification — working manuscript

## Abstract

Concordance depends on comparable patient pairs and censoring. The existing study reports a small incremental benefit from TabPFN. We propose a paired study of distilled survival model against full submitted blend. The primary question is whether the change improves concordance index on unseen groups.

## Methods

Fit teacher predictions inside training folds. Compare random and shifted populations separately. Keep the existing paired patient bootstrap for overlapping folds. The proposed search varies distillation weight over 0.25, 0.5, 0.75. We select the best mean development gain, resolving ties by the listed order. Each independent validation cohort contributes equally to the exploratory estimate.

Concordance counts correctly ordered comparable pairs with half credit for tied risks. Use the project scorer and censoring convention.

## Planned results

| Comparison | Independent groups | Reference | Candidate | Signed gain | Interval |
| --- | --- | --- | --- | --- | --- |
| concordance index | pending | pending | pending | pending | pending |

Figure 1 will show the held-out paired gain with a zero reference line. Report the study-specific checks alongside the [replay report](REMOTE.md). Keep synthetic controls separate from measured evidence.

## Limitations

The six shift tests reuse patients. Never enter them as independent cohorts. Use only disjoint cohort aggregates here and keep patient records in the authorised environment. The development search adds selection uncertainty. The group bootstrap conditions on the already selected setting. Report how many groups were available and whether confirmation used genuinely fresh data.

## Reference

[Survival model evaluation](https://scikit-survival.readthedocs.io/en/stable/user_guide/evaluating-survival-models.html)
