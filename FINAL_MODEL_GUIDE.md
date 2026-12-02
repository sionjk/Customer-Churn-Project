# Final workflow: decision trees, k-means, and random forests

Read FINAL_MODEL_RESULTS.md for the measured results and chosen model. Open
final_analysis.ipynb for saved charts and tables. It reads saved results by
default; you do not need to retrain to review the analysis.

## Run the analysis

From the project folder, in your chosen Python environment:

```powershell
python -m pip install -r requirements.txt
python final_model.py
```

The raw workbook must be at `data/raw/E Commerce Dataset.xlsx`, sheet `E Comm`.
The experiment writes only `results/final_model/` and preserves earlier stages.
The final fitted pipeline is `results/final_model/final_model.joblib`.
The original split-assignment file is optional: when present, it is checked;
otherwise the original split is reproduced from seed 42 and exact-profile groups.

## What “best” means here

The three project methods are **decision trees, random forests, and k-means**,
as confirmed by the user on December 2, 2026. Decision trees and random forests
are compared as churn classifiers. K-means is used separately to describe
customer behavior groups; it is not scored as a supervised churn classifier.

The objective is the greatest **mean outer-validation F1** among the two eligible
classifier families. F1 balances precision and recall for recorded Churn=1.
Exact ties are resolved by average precision, then family name. This chooses
the best tested procedure under that objective, not the best possible algorithm
or a model that maximizes every statistic at once. Business costs might justify
a different objective, such as recall at a fixed false-alert budget.

The eligible classifiers are a decision tree and a random forest.
Each has three preset configurations, for six configurations in total.
A fixed original tree and majority-class model provide context. The earlier
15-variable reduced tree remains an earlier experiment, not the default input
set for unrelated algorithms. The new comparison retains all 18 predictors:
weak importance in one tree is not sufficient reason to remove information
before comparing different kinds of classifiers.

A decision tree uses sequential splits to classify records. Random forest
averages the predictions from many trees fitted to bootstrap samples, with
random feature subsets considered at splits. This reduces dependence on a
single tree. K-means groups similar customers by numeric distances after
training-only imputation and scaling. These are the only analytical model
families in the final project.

## How evaluation stays separate from choices

1. Reproduce the original group-based split: 4,504 training records and 1,126
   historical test records. Original exact matches on all 18 predictors remain
   together. Churn and CustomerID are not used to define matches.
2. Split the training partition into five outer group folds, using the same
   folds as the prior analysis. Each outer validation fold is held aside.
3. Inside an outer training portion, use three inner group folds. For each
   candidate configuration, fit its pipeline on inner fitting records and
   predict the inner validation records. Assemble predictions in which every
   record was scored by a model that did not train on it (out-of-fold, OOF).
4. Compare cutoffs 0.100 through 0.900 in increments of 0.025 on those inner OOF
   scores. Choose the greatest F1, resolving cutoff ties toward 0.50. Compare
   configurations by their best inner F1, then average precision.
5. Refit that selected configuration on the outer training portion and evaluate
   once on its outer validation fold, using the inner-chosen cutoff. Repeat
   for all five folds and all families.
6. Choose the family from outer mean F1, repeat its inner configuration/cutoff
   selection on all 4,504 training records, and fit its final pipeline there.
   Save the choice before evaluating the historical test partition.

Inner selection scores are optimistic and are not reported as generalization
performance. Outer scores evaluate each procedure. Choosing the best family
from those same outer scores can add some selection optimism; no new external
dataset exists to independently validate the winner. The historical test set
was previously viewed, so its results remain secondary evidence. Neither
repeated cross-validation nor resampling makes that test newly untouched.

Preprocessing is learned inside every fitting sample: numeric medians and
missing indicators, categorical modes, and one-hot category vocabularies.
The supervised trees do not need scaling. K-means retains the StandardScaler
in its separate pipeline. CityTier is treated as a category, with integer-valued codes
normalized consistently between CSV and Excel inputs. Unknown categorical
levels are ignored by the encoder. The original labels are not merged, and
outliers are not silently clipped or deleted.

The threshold method follows the principle in scikit-learn's
[threshold-tuning guide](https://scikit-learn.org/stable/modules/classification_threshold.html):
choose the cutoff using predictions on records not used to fit that classifier.
This implementation uses explicit loops to preserve the profile-group splits.

## What the reported measures mean

| Measure | Interpretation |
|---|---|
| Precision | Among flagged records, the fraction whose recorded label is 1 |
| Recall / sensitivity | Fraction of recorded label-1 cases caught |
| Specificity | Fraction of label-0 cases correctly left unflagged |
| F1 | Harmonic mean of precision and recall; primary selection measure |
| Accuracy | Correct predictions across both classes; can favor the majority |
| Balanced accuracy | Average recall of the two classes |
| Negative predictive value | Fraction of unflagged cases whose recorded label is 0 |
| MCC | Classification association using all four confusion-matrix counts |
| ROC AUC | Ranking discrimination across thresholds; 0.5 is random ranking |
| Average precision (AP) | Precision–recall ranking summary; compare with positive prevalence |
| Brier score | Mean squared error of probability estimates; lower is better |

AP is the scikit-learn weighted precision–recall summary, **not** the trapezoidal
area under the curve. See the [official AP definition](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html).
The Brier score and a calibration plot check probability quality. No probability
calibrator was fitted, and a high AUC does not establish calibrated individual
risk. Report the output as a model score, particularly while the churn definition
and timing remain uncertain.

Means and SDs across folds describe variability; SD is not a confidence interval.
To recompute ranking metrics exactly from saved score CSVs, use
`pd.read_csv(path, float_precision='round_trip')`; tiny parsing differences
can change ties between decision-tree scores.
Historical-test confidence intervals use 500 bootstrap draws of whole exact-
profile groups with the model fixed. These are approximate conditional intervals;
they do not include uncertainty from model search, retraining, earlier test
exposure, or unrecognized related records.

## Variable and error analysis

For the selected family, shuffle each original input five times within each
outer validation fold. Measure the decrease in both F1 (at that fold's frozen
cutoff) and AP. Original-column shuffling keeps category dummy variables and
missing indicators together. It describes predictive reliance, not causal
effects or statistical significance. Correlated variables can substitute.
The feature review is performed after choosing a family and is not used to
change the final feature set. Dropping inputs would require a new validated
experiment for this model.

Additional outputs describe:

- Actual false alerts and missed positives on the historical test records.
- Precision and captured positive cases when ranking the top 10%, 20%, or 30%
  by score. These are ranking statistics, not proven retention uplift or ROI.
- Results separately for records with and without missing predictor values.
- Results in the two previously fitted behavior clusters, if local cluster
  assignments exist. Cluster membership is not a classifier input. Subgroup
  metrics are exploratory and have smaller denominators.
- Training-fit metrics as an overfitting check, clearly separated from validation.

## Score another file without retraining

```powershell
python predict_churn.py --input "new_customers.csv"
```

Or, to exercise the input workflow with your workbook:

```powershell
python predict_churn.py --input "data/raw/E Commerce Dataset.xlsx" --sheet "E Comm"
```

This second command scores all existing records, including training records;
it is not an independent performance evaluation. Inputs need all 18 predictor
columns with the original names. Numeric fields can be missing but cannot
contain invalid text or infinity. CustomerID is copied to the output if present;
Churn is ignored as an input. The CSV contains record number, optional ID,
churn_score, frozen threshold, and predicted_Churn. By default it is written
under `results/final_model/local/`, which Git ignores. Use `--output` to choose
another destination. The `--model` argument selects a saved bundle.

Use the pinned environment and only load a trusted model bundle you generated:
joblib loads executable Python objects. The model is fitted on the original
training partition, not refitted on all records after reporting test results.
Keep its configuration, cutoff, source hash, and library versions together.

## Useful files

| File under results/final_model | Purpose |
|---|---|
| final_model.joblib | Reusable fitted preprocessing/classifier bundle and cutoff |
| frozen_model_choice.json | Family, features, settings, cutoff, and fit count |
| search_specification.json | Declared candidate configurations and selection rule |
| nested_cv_summary.csv / nested_cv_fold_metrics.csv | Primary comparative evidence |
| inner_search_results.csv / outer_selection_log.json | Per-fold selection audit |
| final_inner_search.csv / final_inner_threshold_curve.csv | Final configuration/cutoff selection evidence |
| historical_test_metrics.csv / confusion_matrix.csv | Frozen final-model check |
| historical_test_default_cutoff.csv | Secondary comparison at 0.50, not used to choose cutoff |
| historical_test_bootstrap_intervals.csv | Conditional group-bootstrap intervals |
| feature_importance.csv / feature_permutation_repeats.csv | Original-variable reliance and variability |
| historical_test_calibration.csv | Score versus observed outcome in quantile bins |
| historical_test_ranking_capture.csv | Capture/precision at limited contact volumes |
| historical_test_missingness_metrics.csv | Error/performance breakdown by missingness |
| historical_test_cluster_metrics.csv | Optional connection to prior behavior clusters |
| data_audit.csv / run_metadata.json | Dataset checks, source hash, provenance, versions |
| *.png | Saved comparison, threshold, calibration, importance, and diagnostic charts |

`local/` contains customer-level predictions and cached fitted fold models;
those are excluded from Git and the shareable project ZIP. The raw workbook
also stays local. Existing k-means analysis is preserved as the unsupervised
method; compare its profiles with the final classifier in your own discussion.

## Class disclosure and limitations

The user confirmed that the project's three analytical methods—decision trees,
random forests, and k-means—were covered in class. Nested group validation,
threshold selection, permutation importance, AP/ROC AUC, calibration checks,
and group-bootstrap intervals are supporting evaluation procedures, not extra
prediction/segmentation models. Disclose any of these supporting techniques
or libraries that were not taught, as the assignment requires. Their coverage
has not been inferred from the confirmation about model families.

Libraries: NumPy, pandas, openpyxl, scikit-learn, matplotlib, joblib (saving the
pipeline), and threadpoolctl (limiting computation threads). The last two were
already installed as dependencies and are now explicitly listed because the
code imports them. The final notebook uses the same libraries; standard-library
helpers handle paths, JSON, hashes, timestamps, and command-line arguments.

Recorded churn is not a defined future event horizon. Predictors may have
unclear measurement timing. Dataset provenance, near-duplicates, sampling, and
generalization to other businesses remain limitations. Do not interpret strong
metrics as proof of production readiness or effectiveness of a retention action.
Codex assisted with the implementation and result explanation; keep your own
interpretation and accurately record assistance in the assignment.
