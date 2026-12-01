> Historical first-model stage. For the December 1 tree comparison, reduced model, and completed k-means analysis, see [EXTENDED_RESULTS.md](EXTENDED_RESULTS.md) and [EXTENDED_GUIDE.md](EXTENDED_GUIDE.md).

# First decision-tree results

Initial run: November 30, 2026. This is an evaluated baseline, not an optimized
classifier or a claim of statistical significance. Results below refer to the
specific source hash and environment in `results/first_model/run_metadata.json`.
Label 1 is provisionally interpreted as churn.

## Evaluation design

- All 5,630 rows and 18 candidate predictors retained. CustomerID excluded.
- 5,074 exact predictor-profile groups; 556 repeated profiles after the first.
- 4,504 training records and 1,126 held-out test records, with no matching
  profile group spanning training/test or fitting/validation partitions.
- Five training-validation folds, with new preprocessing fitted in every fold.
- Fixed tree: depth 4, minimum leaf size 20, balanced class weights.
- Feature inspection and single-column removal use validation folds only.
- No tuning or feature deletion based on the held-out results.

## Performance

| Held-out measure | Decision tree | Majority-class baseline |
|---|---:|---:|
| Accuracy | 75.58% | 83.13% |
| Balanced accuracy | 77.34% | 50.00% |
| Precision for class 1 | 39.07% | 0.00%* |
| Recall for class 1 | 80.00% | 0.00% |
| F1 for class 1 | 0.5250 | 0.0000 |

*The baseline predicts no positives; precision is undefined and the scoring
code reports zero using `zero_division=0`.

The tree caught **152 of 190** positive-label records and missed **38**. It
correctly classified **699** negative-label records and incorrectly flagged
**237**. Of its 389 positive predictions, 152 were correct. It detects many
positives but generates substantial unnecessary alerts. The baseline has higher
accuracy because most records are negative, while missing every positive.

Training-validation F1 averaged **0.5910**, with fold SD **0.0293**. Recall
averaged **80.60%**, and precision averaged **46.98%**. The test F1 is lower
than the validation mean. This gap and the high false-alert count are reasons
to evaluate the baseline cautiously and investigate further on training data.
Fold SD is descriptive, not a confidence interval.

## What the variable evidence says

Both columns below are changes on the 0-1 F1 scale, averaged across training-
validation folds. Positive permutation drop means the current tree relies on
the variable. Negative removal change means retraining without it hurt.

| Variable | F1 drop when shuffled | F1 change when removed | Interpretation |
|---|---:|---:|---|
| Tenure | +0.2678 | -0.1259 | Strongest evidence to retain; investigate missing values and units carefully |
| Complain | +0.0464 | +0.0091 | Tree relies on it, but retrained alternatives can substitute; small removal gain varies across folds |
| CashbackAmount | +0.0210 | -0.0117 | Useful candidate; keep provisionally and verify meaning/currency |
| MaritalStatus | +0.0192 | -0.0159 | Some predictive contribution; consider necessity and business appropriateness |
| SatisfactionScore | +0.0069 | +0.0052 | Weak/variable effect in this starter; no deletion justified |
| PreferredPaymentMode | +0.0067 | -0.0006 | Small contribution; resolve category definitions before merging |

For Complain, the SD of removal changes is 0.0336, larger than the mean gain
0.0091. Removing it is not an established improvement. Tenure's removal penalty
has SD 0.0468 and is the clearest effect in this initial comparison. The two
diagnostics answer different questions: reliance by an already-fitted tree
versus performance after retraining without the feature.

CityTier, CouponUsed, NumberOfDeviceRegistered, Gender, HourSpendOnApp, and
WarehouseToHome had zero permutation effect and zero individual removal change
in these folds. They are candidates for a later simpler-model comparison,
not demonstrated useless variables. PreferedOrderCat had zero permutation
effect but a small negative removal change, illustrating why zero importance
does not automatically imply safe deletion. OrderCount and DaySinceLastOrder
had near-zero effects. The complete 18-variable table and variability are in
`results/first_model/feature_review.csv`.

## Keep, change, or delete?

| Item | Current decision | Reason / next action |
|---|---|---|
| CustomerID | Excluded from model inputs; preserved in raw data | Identifier rather than customer behavior |
| Churn | Outcome only | Including it as a predictor would leak the answer |
| Tenure | Keep | Strongest validation evidence; missing data does not justify deleting it |
| Other 17 candidate predictors | Keep for this baseline | Review full fold evidence before changing the feature set |
| Missing numeric values | Training-median imputation plus missing indicators | Retains observations; compare alternatives later inside training folds |
| Text categories and CityTier | One-hot encoding | Avoids assuming a numerical ordering |
| Potential synonyms | Preserve original labels | Confirm semantic equivalence before a column-specific mapping |
| Extreme values | Preserve | Model importance cannot establish that values are errors |
| Repeated profiles | Preserve and group during evaluation | Avoid spreading exact copies across partitions without asserting they are duplicates to delete |
| Balanced class weights | Provisional | High recall comes with many false alerts; compare alternatives on training folds |

## Recommended next experiment

Compare the same shallow tree with and without balanced class weights on the
same training-validation partitions. Choose a metric based on whether missing
churn or generating false alerts matters more. After that, consider a small,
predeclared feature-subset comparison. Do not optimize against the now-visible
test results, remove multiple zero-importance columns without joint validation,
or edit data to increase the score.

The original workbook remains unchanged. Unknown timing prevents a claim that
this is a verified advance forecast. Exact-match grouping does not resolve
near-duplicates or dataset provenance. No p-values, causal effects, retention
uplift, or cross-business generalization have been established.

Implementation and explanations: `first_model.py`, `first_model.ipynb`, and
`MODEL_GUIDE.md`. This stage adds scikit-learn and matplotlib. Record these in
the final report if they were not covered in class, and retain the assistance
record in NOTES.md.
