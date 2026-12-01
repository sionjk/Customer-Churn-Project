> Historical first-model stage. For the December 1 tree comparison, reduced model, and completed k-means analysis, see [EXTENDED_RESULTS.md](EXTENDED_RESULTS.md) and [EXTENDED_GUIDE.md](EXTENDED_GUIDE.md).

# First model: what it does and how to use it

This is a baseline decision-tree classifier for the recorded `Churn` outcome.
It answers whether the supplied characteristics help classify the recorded label
and which variables this particular tree relies on. It does not demonstrate
future forecasting, causality, or statistical significance.

## Run it

Use Python 3.11 or newer and an environment containing `requirements.txt`.
From this project folder:

```powershell
python -m pip install -r requirements.txt
python first_model.py
```

Alternatively open `first_model.ipynb`, select your project kernel, and run the
cells in order. The notebook calls the same script, avoiding two divergent
implementations. The commented implementation is in `first_model.py`.
The evaluated runtime versions are recorded with each run. Training reruns
replace files in `results/first_model/`; they never modify the raw workbook.

## 1. Define the outcome and candidates

The script requires a nonmissing binary Churn column and unique nonmissing IDs.
It treats 1 as the positive class, with the working interpretation that this
means churn. The dictionary itself only says “Churn Flag,” so document external
confirmation and the event timing before making business claims.

CustomerID is excluded because it identifies the record. Churn is excluded from
the inputs because it is the outcome. The remaining 18 variables stay in the
first model. Gender and marital status are included as candidate predictors for
this exploratory baseline, not endorsed as criteria for business targeting.
Evaluate their necessity and business appropriateness before operational use.

## 2. Preserve records and group matching profiles

All 5,630 records remain. Rows with exactly the same 18 original predictor values
(including missing positions) receive the same group number, without consulting
their Churn labels. Their values may describe genuine different customers, so
we do not delete them. Keeping these profiles together reduces the risk that
copies appear on both sides of an evaluation split.

This is a conservative evaluation assumption, not proof that profiles represent
one person. It protects exact matches only. Near-duplicates, unknown collection
processes, and undocumented time relationships remain limitations. Metrics are
row-weighted, so repeated profiles retain their original representation.

## 3. Reserve the test partition

The first fold of a seeded, shuffled five-fold StratifiedGroupKFold split becomes
the approximately 20% test set. The other four folds form the training partition.
Grouping takes precedence over exact size and class proportions. The script
checks that no profile group crosses the boundary and that both labels occur.
It saves local split assignments for traceability. The split is never chosen
based on which one gives a higher score.

## 4. Prepare data within each fit

Numerical variables receive training medians for missing entries. The pipeline
also creates missingness flags for numerical fields with missing training values.
These are provisional modeling choices, not corrections to the original Excel
file. Missingness patterns may change in other datasets, affecting performance.

Categorical variables receive the most frequent training category if needed and
one-hot encoding. CityTier is treated categorically rather than as a distance.
Unknown validation/test categories are handled without learning their vocabulary.
No category synonyms are merged: their definitions still need confirmation.
No outliers are removed or clipped. A decision tree does not require scaling.

Both imputation and encoding belong inside a Pipeline so every validation fold
learns them independently from its fitting portion. The test set never supplies
medians or category vocabularies. This is the purpose of the extra pipeline code.

## 5. Fit one manageable model

The decision tree has maximum depth 4, minimum leaf size 20, and balanced class
weights. These are fixed starter settings, not the result of a tuning search.
Balanced weights give the uncommon positive class more influence and may improve
recall at the expense of false alerts. Its probabilities are not calibrated risk
estimates. Later experiments should compare settings using training folds.

A DummyClassifier always predicts the most frequent training class. This shows
why high accuracy by itself is insufficient on this imbalanced outcome.

## 6. Validate and review variables

Five stratified group folds run entirely inside the training partition. Every
fold fits a fresh pipeline. Accuracy, balanced accuracy, positive-class precision,
recall, and F1 are saved. F1 is the provisional feature-review measure because it
balances precision and recall; actual outreach costs may justify another choice.

Two complementary diagnostics address your keep/change/delete question:

- **Permutation:** shuffle one original validation column ten times and measure
  how much F1 falls. A larger positive drop indicates the fitted tree relies on
  it. Shuffling an original categorical column evaluates all its encoded levels
  together. Reported error bars are the SD of five fold means, not confidence
  intervals or p-values. A negative mean means shuffling improved this score.
- **Single-column removal:** refit the tree without one feature on each same
  fold, then compare F1. A negative change means removal hurt; a positive change
  means removal helped on average. This permits other predictors to substitute.

Neither diagnostic justifies calling a variable “statistically significant.” A
shallow tree may not use a helpful variable, and correlated variables can hide
each other's contribution. Small improvements that vary across folds are weak
grounds for deletion. These comparisons are exploratory and not corrected for
testing 18 variables. Removing several variables together needs a new validation
experiment; individual removal results do not add together.

Official explanation: https://scikit-learn.org/stable/modules/permutation_importance.html

## 7. Evaluate the unchanged baseline once

All 18 predictors remain in the final tree. The script fits on the training
partition and computes final held-out metrics and a confusion matrix. Feature
ranking and removal diagnostics do not use test data. The test results are now
visible, so avoid repeatedly tuning to them or calling future reuse a fresh,
unbiased final assessment. Use training-validation results for further choices.

The confusion matrix uses actual labels on rows and predictions on columns:
top-left true negatives, top-right false positives, bottom-left false negatives,
and bottom-right true positives, assuming 1 denotes churn.

## Files to read

| File in results/first_model | Purpose |
|---|---|
| test_metrics.csv | Baseline versus tree on the held-out partition |
| cv_summary.csv, cv_fold_metrics.csv | Mean/SD and individual training-validation results |
| feature_review.csv | Permutation and single-column-removal summaries for all 18 predictors |
| permutation_repeats.csv, removal_fold_results.csv | Detailed diagnostic evidence |
| confusion_matrix.png | Actual held-out classification results |
| feature_importance.png | Validation permutation ranking and variability |
| fitted_tree.png, tree_rules.txt | Actual fitted tree, replacing the hypothetical mockup |
| run_metadata.json | Source hash, split sizes, versions, settings, and assumptions |
| split_assignments.csv, test_predictions.csv | Local row-level audit records, excluded from Git |

## Decisions to make next

Review MODEL_RESULTS.md, then inspect the fold-level evidence before proposing
a change. Keep the raw dataset. Test only a small number of justified alternatives
on training data: missing-value handling, category definitions, class weights,
or a limited feature subset. Predictive importance cannot tell you whether an
extreme value is erroneous or whether a column was recorded after churn.
Document timing and definitions even for high-importance variables.

K-means remains a separate later method; no clustering implementation was added.
