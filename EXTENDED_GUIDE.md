> A final multi-model comparison is now available in [FINAL_MODEL_RESULTS.md](FINAL_MODEL_RESULTS.md). This document preserves the earlier stage; its single-tree reduction is not the final ensemble feature set.

# Decision trees, reduced predictors, and customer segments

Run `python extended_analysis.py` from the project folder. Review the saved
k-means results in `final_analysis.ipynb` and the reduced-tree experiment
in `EXTENDED_RESULTS.md` and `results/extended/`. Install `requirements.txt` in
your chosen environment first. The Excel workbook belongs in `data/raw/`.

The code uses the same libraries as the first model. NumPy is now listed as a
direct dependency because the code imports it directly. KMeans, StandardScaler,
GridSearchCV, and the new metrics are part of scikit-learn, not new packages.
Notebook display uses IPython, provided by your notebook environment.

## 1. Preserve the source and evaluation split

All 5,630 records stay in the original workbook. Exact matches on the original
18 predictors are grouped without looking at Churn. The seeded split remains
4,504 training records and 1,126 historical test records. If saved first-model
split assignments exist, the script checks that they match exactly.

The original test results are already known. This experiment does not pretend
that reusing those records produces a new, untouched final assessment. Its main
comparison is nested group cross-validation inside the training partition.
Matching profiles stay together at every level. This only addresses exact
matches; near-duplicates, independence, and measurement timing remain unresolved.

## 2. Compare a modest range of tree settings

The same median imputation, missing-value indicators, categorical imputation,
and one-hot encoding are used. Every fit learns its own preprocessing. The
search compares 24 combinations:

- Maximum depth: 3, 4, 6, or 8.
- Minimum training records per leaf: 10, 20, or 40.
- Class weights: ordinary or balanced.

F1 for label 1 chooses settings. F1 gives precision and recall equal emphasis;
it is a practical starting point, not a business cost calculation. The search
does not tune a probability threshold or claim calibrated churn probabilities.
It retains the original fixed tree and a majority-class classifier as baselines.

## 3. Select features inside training folds

For each of five outer folds, only the outer training portion is used to:

1. Choose full-tree settings using three inner group folds.
2. Fit those settings separately on each inner fitting portion, shuffle each
   original validation column five times, and measure the average decrease in F1.
3. Keep a feature if its mean decrease is at least 0.003 and it has a positive
   effect in at least two of the three folds. Keep at least two features.
4. Retune a reduced tree on those selected columns using the same inner folds.

Then evaluate both models on the untouched outer validation portion. Repeating
this five times evaluates the complete feature-selection and tuning procedure.
The selected subset may differ between folds; that variability is saved.
Inner scores used for choosing settings/features are optimistic selection
diagnostics, so use outer scores when reporting comparative performance.

The final full and reduced models repeat this procedure using all training
records. The historical test set supplies no feature rankings, settings,
preprocessing, or choice between models.

The screening cutoff is a declared practical rule, not a p-value. The reduced
procedure is recommended only if its outer mean F1 is no more than 0.01 below
the full procedure and its recall no more than 0.03 below. Those tolerances are
not a statistical equivalence test or proof that the models are interchangeable.
If it fails this rule, keep the fuller tree while retaining the reduced model
as a documented experiment.

## 4. Review what variables contribute

An additional descriptive review uses each outer validation fold:

- Shuffle each original feature ten times in its tuned full tree. A positive
  average F1 decrease indicates reliance on that feature.
- Refit with the same chosen tree settings but omit one original feature at a
  time. A negative change in F1 means omission hurt; a positive change means it
  helped. This diagnostic does not retune after each omission.

These outer diagnostics do not feed back into that fold's model selection.
`feature_review.csv` contains the means, fold SDs, positive-effect fold counts,
reduced-selection frequency, and final retained/dropped status. The separate
`final_selection_ranking.csv` documents the inner evidence that actually chose
the final subset. They can differ because they use different fitting samples.

Zero importance means no detected contribution in this experiment, not that a
variable has no relationship to churn. Correlated predictors may substitute
for each other. Depth restrictions and noise can hide useful signals. A field
weak for churn classification may still be useful for customer segmentation.
No raw columns are deleted: a reduced model simply selects fewer inputs.

## 5. Build k-means from behavior

Clustering inputs are fixed before inspecting cluster outcomes: Tenure,
HourSpendOnApp, OrderAmountHikeFromlastYear, CouponUsed, OrderCount,
DaySinceLastOrder, and CashbackAmount. These cover lifecycle, engagement,
ordering, recency, and cashback. Cashback is not revenue or total spending.

CustomerID and Churn are excluded. Demographics, complaint flags, satisfaction
scores, category codes, and address/device counts are omitted from this
particular behavioral segmentation by design, not because they are proven
useless. K-means uses numeric distances; category codes should not be treated
as continuous measurements without justification.

Training medians fill missing values. StandardScaler puts the imputed inputs
on comparable scales; otherwise large numeric ranges would dominate distance.
Each candidate k from 2 through 8 uses 20 initializations with a fixed seed.
Choose the greatest training silhouette among candidates with every cluster
at least 5% of training rows, breaking ties toward smaller k. If no candidate
passes the size rule, use the greatest silhouette and flag the size limitation.
Silhouette uses the same seeded sample of up to 2,000 training records for
each k. Inertia is plotted as supporting context, not an extra selection rule.

Five additional seeds check whether the chosen solution is reproducible on
the same training data using adjusted Rand index (ARI). This does not check
stability under new samples or future population changes. Correlated inputs,
median imputation effects, and unusual values can influence k-means. No
outlier clipping, nonlinear transformation, or deletion was
performed. Standardization does not remove outlier influence.

Only after choosing k are recorded churn rates compared across clusters.
Training-fitted preprocessing and centroids assign the historical test rows.
Cluster numbers are arbitrary identifiers. Describe them by their measured
profiles rather than assigning unsupported personas or value labels.
Neither churn differences nor cluster membership establish causes of churn.

## 6. Read the outputs

All new artifacts are in `results/extended/`:

| Output | What it tells you |
|---|---|
| nested_cv_summary.csv / nested_cv_fold_metrics.csv | Main model comparison, fold means and SDs / individual scores |
| paired_f1_changes.csv | Reduced minus full F1 on each same outer fold |
| full_tuning.csv / reduced_tuning.csv | Final inner parameter search, not independent performance estimates |
| feature_review.csv / feature_review_folds.csv | Descriptive outer importance/removal evidence |
| final_selection_ranking.csv / final_selection_folds.csv | Inner evidence used for the final reduced subset |
| outer_selection_log.json | Fold-specific selected features and settings |
| historical_test_metrics.csv | Secondary results on the previously used test set |
| tree_complexity.csv / *_rules.txt | Actual tree size and complete fitted rules |
| *_tree_excerpt.png | First four levels of each tree; explicitly not the complete tree |
| *_confusion_matrix.csv / .png | Historical-test false alerts and missed positive labels |
| kmeans_k_selection.csv / .png | Training evidence for choosing k |
| kmeans_seed_stability.csv | Same-data initialization stability |
| cluster_training_medians.csv / means.csv | Original-scale observed profiles, ignoring missing entries |
| cluster_observed_counts.csv | Nonmissing denominators behind profiles |
| cluster_standardized_centers.csv / cluster_profiles.png | Centers from standardized, median-imputed training inputs |
| cluster_churn_rates.csv / .png | Post-clustering rates with counts and separate partitions |
| run_metadata.json | Source hash, versions, seeds, choices, and summary results |

Customer-level assignments and predictions stay local and are ignored by Git.
The original `first_model.py` and its results remain available as the historical
baseline. README and EXTENDED_RESULTS explain which stage to use now.

## Interpretation for your report

Use both methods to answer complementary questions: the tree identifies
predictive patterns in recorded churn, while k-means describes shopping
profiles without using churn to form groups. Report modest or weak clustering
separation honestly. Explain false alerts and missed cases as well as accuracy.
Feature importance is not statistical significance or a causal effect.
Churn timing and some measurement units still need clarification.

Record which methods were covered in your class, particularly nested validation,
permutation importance, balanced weights, silhouette, and adjusted Rand index.
Keep your own explanations and conclusions in the final report.
