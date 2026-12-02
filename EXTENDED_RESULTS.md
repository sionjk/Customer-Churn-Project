> A final multi-model comparison is now available in [FINAL_MODEL_RESULTS.md](FINAL_MODEL_RESULTS.md). This document preserves the earlier stage; its single-tree reduction is not the final ensemble feature set.

# Extended analysis: trees, reduction, and k-means

Verified run: December 1, 2026. The tree comparison improves average F1 over
the starter. A reduced-input procedure has a similar mean score, but its chosen
features vary substantially. K-means identifies two broad shopping profiles.
These are exploratory findings about recorded labels, not causal or future-risk
claims. Churn=1 remains the working positive-label interpretation.

## Main model comparison

| Procedure | Mean F1 | F1 fold SD | Precision | Recall | Accuracy |
| --- | --- | --- | --- | --- | --- |
| original_tree | 0.5910 | 0.0293 | 46.98% | 80.60% | 81.08% |
| tuned_full | 0.6288 | 0.0356 | 65.12% | 63.74% | 87.48% |
| tuned_reduced | 0.6279 | 0.0331 | 62.56% | 65.58% | 86.94% |
| majority_baseline | 0.0000 | 0.0000 | 0.00% | 0.00% | 83.17% |

These are five outer group-validation folds within the original 4,504 training
records. The tuned procedures choose settings and features inside three further
inner folds. Original-tree settings are fixed, and the majority model is a
baseline; neither baseline needs inner tuning. Fold SD is not a confidence
interval. Preprocessing is refitted inside each fitting sample.

The tuned full procedure raises average F1 from 0.5910 to 0.6288 and precision
from 46.98% to 65.12%, while recall falls from 80.60% to 63.74%. It improves the
precision/recall balance measured by F1, but does not improve every measure.
If missing positive cases is especially costly, the original tree's higher
validation recall is relevant. F1 alone does not encode outreach costs.

## What the reduced model actually changes

The final reduced model uses **15 rather than 18 inputs**.
It omits **PreferredLoginDevice, Gender, HourSpendOnApp**. It retains all other candidate
predictors. The raw workbook retains every column and row.

The final full tree selects depth 8, leaf minimum 10, and balanced weights.
The reduced tree selects depth 8, leaf minimum 10, and ordinary weights.
Thus this compares two tuned procedures: their differences cannot be attributed
only to dropping columns. The full tree has 85 leaves; the reduced tree has
86. Reduced inputs do not make this particular fitted tree smaller or easier
to read. Complete rules and explicitly truncated tree diagrams are included.

Both fitted trees start by splitting Tenure at 1.5, then use Complain on the
low-tenure branch. These are learned classification rules, not causal thresholds;
tenure units are still unconfirmed. Numeric rules use imputed values where
measurements were missing. Read the complete branch before claiming that one
threshold determines a prediction.

The reduced procedure's mean F1 is only 0.0008
below full. It passes the predefined practical recommendation rule: F1 within
0.01 of full and recall within 0.03. **This is a provisional reduced-input
candidate, not proof of equivalence or a clear winner.** It loses F1 to full
in 4 of five outer folds; one larger
gain offsets those losses. Paired-difference SD is
0.0376. Selected subsets vary from
3 to 15 inputs. Only Tenure and DaySinceLastOrder are selected in every outer
fold. Keep both models and report this instability rather than declaring a
universal minimal feature set.

## Variables: retain, question, or omit

The table below describes the tuned full trees on outer validation data.
A positive shuffle drop means worse F1 after scrambling a variable; a negative
removal change means worse F1 after refitting without it. Removal refits keep
the full tree's chosen settings fixed. These diagnostics do not choose the
fold's reduced subset. That selection uses inner data only.

| Feature | Shuffle F1 drop | Removal F1 change | Positive shuffle folds | Selected outer folds | Final reduced |
| --- | --- | --- | --- | --- | --- |
| Tenure | +0.3659 | -0.1681 | 5/5 | 5/5 | Keep |
| Complain | +0.1042 | -0.0226 | 5/5 | 4/5 | Keep |
| NumberOfAddress | +0.0462 | -0.0091 | 4/5 | 4/5 | Keep |
| DaySinceLastOrder | +0.0357 | -0.0043 | 4/5 | 5/5 | Keep |
| PreferedOrderCat | +0.0236 | +0.0014 | 3/5 | 2/5 | Keep |
| MaritalStatus | +0.0198 | -0.0123 | 4/5 | 3/5 | Keep |
| SatisfactionScore | +0.0134 | +0.0037 | 2/5 | 3/5 | Keep |
| OrderAmountHikeFromlastYear | +0.0129 | -0.0117 | 3/5 | 1/5 | Keep |
| CityTier | +0.0094 | -0.0043 | 3/5 | 3/5 | Keep |
| Gender | +0.0089 | -0.0075 | 3/5 | 1/5 | Omit |
| PreferredPaymentMode | +0.0086 | -0.0068 | 2/5 | 3/5 | Keep |
| CashbackAmount | +0.0085 | -0.0045 | 2/5 | 4/5 | Keep |
| WarehouseToHome | +0.0067 | -0.0010 | 4/5 | 2/5 | Keep |
| PreferredLoginDevice | +0.0026 | -0.0015 | 2/5 | 1/5 | Omit |
| NumberOfDeviceRegistered | +0.0013 | -0.0061 | 2/5 | 0/5 | Keep |
| CouponUsed | +0.0004 | -0.0002 | 1/5 | 2/5 | Keep |
| HourSpendOnApp | -0.0006 | +0.0008 | 0/5 | 0/5 | Omit |
| OrderCount | -0.0023 | +0.0049 | 0/5 | 1/5 | Keep |

**Strongest evidence:** Tenure by a large margin. Complain is next. NumberOfAddress
and DaySinceLastOrder also show useful signals in the expanded tree. Preferred
order category and MaritalStatus contribute smaller, more variable signals.
Several variables that appeared unused in the shallow tree become useful here.
For example, CityTier and WarehouseToHome no longer have zero mean importance.

**Clearest low-contribution candidate:** HourSpendOnApp has no positive outer
permutation effect in any fold, a tiny mean improvement on removal, and zero
importance in the final inner ranking. It is omitted from the reduced classifier.
PreferredLoginDevice is also weak and is omitted. Gender fails the final inner
screen, but has some positive outer importance and an average removal penalty;
do not call it completely uninformative. Its omission is a model-specific
choice, not proof that it has no association with the outcome.

**Mixed evidence:** OrderCount and CouponUsed have little or negative outer
permutation contribution, yet pass the final inner screen. NumberOfDeviceRegistered
also passes that final screen despite no outer-fold selection. These differences
show instability across fitting samples. Keep them provisionally rather than
changing the declared rule after seeing the results. OrderCount and CouponUsed
also help describe the behavior clusters, even if their classification evidence
is weak. A weak churn predictor is not automatically useless to the project.

There are no p-values here. No variable is established to have absolutely no
impact. Importance is specific to the model, sample, metric, and other inputs.
`feature_review.csv` includes fold variability; `final_selection_ranking.csv`
shows the separate inner evidence that chose the final 15 inputs.

## Historical test results: secondary context

| Model | F1 | Precision | Recall | Accuracy |
| --- | --- | --- | --- | --- |
| original_tree | 0.5250 | 39.07% | 80.00% | 75.58% |
| tuned_full | 0.6224 | 51.37% | 78.95% | 83.84% |
| tuned_reduced | 0.6233 | 64.25% | 60.53% | 87.66% |
| majority_baseline | 0.0000 | 0.00% | 0.00% | 83.13% |

This is the same 1,126-row test partition whose baseline results were previously
viewed. No new choices used its results; it is not a new untouched assessment.
All frozen final models are shown, including unfavorable tradeoffs.

- Original tree: catches 152 of 190 positives; misses 38; generates 237 false alerts.
- Tuned full tree: catches 150; misses 40; generates 142 false alerts.
- Tuned reduced tree: catches 115; misses 75; generates 64 false alerts.

The final reduced tree's precision improves, but its recall is much lower on
this partition (60.53% versus 78.95% for tuned full). Similar F1 does not mean
the models flag the same customers or have equivalent business consequences.
This recall difference also warrants caution when interpreting the procedure's
slightly higher mean outer recall. Do not keep tuning to this historical test.

## K-means: two broad shopping profiles

Seven numeric lifecycle/behavior inputs are median-imputed and standardized
using training data only: Tenure, HourSpendOnApp, OrderAmountHikeFromlastYear, CouponUsed, OrderCount, DaySinceLastOrder, CashbackAmount.
ID and Churn never enter clustering. k from 2 through 8 was evaluated by
training silhouette, subject to a minimum 5% training-cluster size.

Selected **k=2**, silhouette **0.2922**.
The score indicates overlapping rather than sharply separated profiles. Five
additional initializations have ARI at least **0.9944**
against the seed-42 solution: highly consistent on the same training data,
not proof of stability in future samples. k=8 fails the minimum-size criterion;
k=2 also has the greatest silhouette across all candidates.

| Observed training median | Cluster 0 | Cluster 1 |
| --- | --- | --- |
| Tenure | 7 | 15 |
| HourSpendOnApp | 3 | 3 |
| OrderAmountHikeFromlastYear | 15 | 14 |
| CouponUsed | 1 | 3 |
| OrderCount | 2 | 7 |
| DaySinceLastOrder | 3 | 8 |
| CashbackAmount | 153.9 | 211.33 |

These are original-scale medians among observed training values; missing-value
denominators are in `cluster_observed_counts.csv`. Cluster centers in the heatmap
instead use standardized, median-imputed values. Tenure units and cashback
currency are not documented, so avoid inventing units or labeling cashback
as spending. Both groups have median app hours of 3.

- **Cluster 0:** shorter tenure, fewer orders/coupons, and lower cashback.
- **Cluster 1:** longer tenure, more orders/coupons, and higher cashback.
  It also has MORE days since the last order (median 8 versus 3), so do not
  simply call this group more recent or uniformly more engaged.

Churn was attached only after choosing and fitting the clusters:

| Partition | Cluster | Records | Churn=1 | Rate |
| --- | --- | --- | --- | --- |
| historical_test | 0 | 856 | 154 | 17.99% |
| historical_test | 1 | 270 | 36 | 13.33% |
| train | 0 | 3333 | 640 | 19.20% |
| train | 1 | 1171 | 118 | 10.08% |

Cluster 0's recorded churn rate is higher in both partitions. The gap is about
9.13 percentage points in training but only 4.66 points in historical test.
This is a descriptive pattern, not proof of statistical significance or that
increasing coupons, orders, or cashback would reduce churn. Rows remain weighted
equally, including repeated profiles; effective independent sample sizes are
uncertain. Cluster IDs are arbitrary and have no intrinsic ranking.

## How the two methods connect

The tree finds strong predictive information in tenure and complaint history.
Clustering finds a shorter-tenure, lower-order profile with higher recorded
churn. Together these motivate investigating early customer experiences and
complaint resolution. Any retention intervention would still require a separate
test; these data do not establish that an action changes churn.

K-means was not added as a predictor to the classifier. That would be a separate
experiment requiring clustering inside each model-training fold. This project
currently uses clustering for interpretation and the tree for classification.

## Validation and project files

The script completed all five nested folds, final fits, feature diagnostics,
and k-means comparisons. It verified no exact-profile overlap at each split,
reproduced the original split and baseline test metrics, and verified the raw
workbook hash was unchanged. Counts and saved metric calculations were checked
against row-level outputs. Source SHA-256: `db70f1e34bc5326887ea3fb3d2a0854e82c577d55ef3a76fdfb25328631bd44d`.

Read `EXTENDED_GUIDE.md` alongside the commented `extended_analysis.py`.
Tables, tree diagrams, rules, and PNG figures are under `results/extended/`.
The original-tree comparison and personal notes remain available.
Review k-means alongside the final classifier in `final_analysis.ipynb`;
its saved results can be viewed without retraining.

No new library family was needed: NumPy, pandas, openpyxl, scikit-learn, and
matplotlib. Add nested validation, silhouette, and ARI to your methods disclosure
if they were not taught in class. The original notebook uses IPython display;
the new notebook uses print and matplotlib. Codex assisted with implementation
and this result explanation; write your final conclusions in your own words.
