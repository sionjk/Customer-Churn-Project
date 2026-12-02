# Final customer churn model and dataset analysis

Revised December 2, 2026 to follow the confirmed course requirements.
**Project methods: decision trees, random forests, and k-means only.**
**Selected classifier: Random forest**, with a
classification cutoff of **0.33**. It is the best tested
eligible procedure under the declared objective, mean outer-validation F1. It is not
proven best across every metric, all possible algorithms, or future datasets.

The main question is: which recorded customer characteristics help classify
churn, and how do shopping profiles help explain differences between customers?
The decision tree provides an interpretable classifier comparison; the random
forest supplies the final predictions; k-means answers the descriptive grouping
part. K-means is not an input to the forest or a classifier competing on F1.
This remains classification of a
recorded label, not a verified forecast over a known future period.

## 1. Dataset and preparation

The source contains 5,630 records, 20 columns, and unique nonmissing customer
IDs. There are 948 positive labels (16.84%) and 4,682 negative labels (83.16%).
Churn=1 is provisionally interpreted as churn; the workbook dictionary only
says “Churn Flag.” Seven columns contain missing values, affecting 1,856 rows
(32.97%). `data_audit.csv` lists exact column types, missing counts, and unique
values. The original workbook is unchanged.

The final classifier uses all 18 predictors after excluding CustomerID and the
target. Exact predictor matches form 5,074 groups, including 556 repeated rows
after the first occurrence. Groups stay together across training/validation/test
boundaries. Matching values do not prove identical customers, and this does not
catch near-duplicates or establish independence.

Numeric inputs use fitting-sample medians and missingness flags. Categories
use fitting-sample modes and one-hot encoding; CityTier is categorical. No
uncertain synonyms are merged, no outliers are removed, and no missing targets
are imputed. The supervised trees do not require scaling; the separate k-means
pipeline does. All preprocessing
is refitted inside each fold. The winning pipeline produces **43 encoded
inputs** from the 18 original variables; `encoded_feature_names.csv` lists them.

## 2. Why this model was selected

Two course-covered classifier families were each given three preset configurations. Their
settings and score cutoffs were selected with three inner group folds inside
each of five outer group folds. The outer folds use the original 4,504-row
training partition; the 1,126 historical test records do not choose the winner,
parameters, threshold, preprocessing, or variables. F1 was selected before the
experiment as the precision/recall tradeoff criterion.

| Procedure | F1 mean (SD) | Precision | Recall | Accuracy | ROC AUC | AP |
| --- | --- | --- | --- | --- | --- | --- |
| Random forest | 0.8159 (0.0221) | 79.88% | 83.51% | 93.65% | 0.9698 | 0.8960 |
| Threshold-tuned decision tree | 0.6679 (0.0380) | 62.70% | 71.91% | 87.90% | 0.8844 | 0.6852 |
| Original fixed tree | 0.5910 (0.0293) | 46.98% | 80.60% | 81.08% | 0.8641 | 0.6285 |
| Majority baseline | 0.0000 (0.0000) | 0.00% | 0.00% | 83.17% | 0.5000 | 0.1683 |

Random forest raises F1 from the original tree's 0.5910 to
0.8159; mean precision is
79.88% and recall is
83.51%. Unlike the previous single-tree tuning
stage, this improves both mean precision and mean recall over the original
tree. It still makes errors and is more complex to explain than one small tree.

The forest's mean F1 advantage over the tuned decision-tree procedure is
**0.1480**, with paired fold SD **0.0505**, and it wins in
5/5 folds. The choice follows the declared F1 objective
within the user-confirmed methods. The majority baseline is a benchmark, not
a fourth substantive analytical method. K-means has its own evaluation using
cluster separation and profiles, rather than classification F1.

These are procedure-level fold averages, not metrics of one model fitted five
times without tuning. The winner was selected from these outer results, so
some family-selection optimism remains. SD describes fold variability, not a
confidence interval. More data or an independent future evaluation would be
needed to make a stronger comparison.

The previous reduced-tree procedure averaged F1 0.6279, substantially below
this final candidate's 0.8159. Its original 15-variable subset was not imposed
on other algorithms. No new reduced version of the winning algorithm is
claimed to be equivalent; dropping its inputs would need its own evaluation.

## 3. Final fitted model specification

- Estimator: scikit-learn `RandomForestClassifier`.
- Training records: 4504; historical test records: 1,126.
- Number of trees: 300.
- Maximum depth: None (None means no explicit depth cap).
- Minimum samples per leaf: 1.
- Class weights: balanced_subsample (None means ordinary weights).
- Features considered per split: square root of the encoded input count.
- Bootstrap sampling enabled; fixed random seed: 42.
- Final cutoff: 0.325; scores greater than or equal to it are labeled 1.
- All 18 original predictors retained. Full estimator parameters are in
  `classifier_parameters.json`.

The forest fits many randomized decision trees and averages their predicted
class probabilities. This lets it use interactions while reducing dependence
on a single tree. Validation guides the choice but cannot guarantee future
performance. The earlier single-tree diagram illustrates the separate decision-
tree method; it is not an exact diagram of the whole random forest.

The cutoff was selected on inner out-of-fold training predictions across a
declared grid of 0.100–0.900 in 0.025 steps. It was frozen before historical
test scoring. The uncalibrated score is a model estimate, not a verified
individual probability of future churn. See the cutoff-selection plot and
calibration plot for the practical limits.

The serialized pipeline is fitted on the 4,504 original training records. It
has not been refitted on the test rows after reporting their results, so the
saved artifact reproduces the reported historical-test predictions.

## 4. Historical test statistics and actual mistakes

This is the previously viewed test partition, not a fresh untouched test.
The final frozen model's results are:

| Historical-test measure | Estimate | Approx. conditional 95% interval |
| --- | --- | --- |
| accuracy | 93.43% | 91.68% to 95.16% |
| balanced_accuracy | 89.13% | 85.54% to 92.46% |
| precision | 79.29% | 72.65% to 85.69% |
| recall | 82.63% | 75.65% to 89.13% |
| specificity | 95.62% | Not calculated |
| negative_predictive_value | 96.44% | Not calculated |
| f1 | 0.8093 | 0.7554 to 0.8583 |
| mcc | 0.7698 | Not calculated |
| roc_auc | 0.9762 | 0.9663 to 0.9852 |
| average_precision | 0.9031 | 0.8617 to 0.9374 |
| brier_score | 0.0527 | 0.0445 to 0.0622 |

The approximate intervals resample whole exact-profile groups 500 times with
the model fixed. They are conditional on this historical sample and fitted
model. They exclude uncertainty from model selection, retraining, test exposure,
and unrecognized related observations; they are not deployment guarantees.

Confusion matrix:

| Actual label | Predicted 0 | Predicted 1 |
|---|---:|---:|
| 0 | 895 | 41 |
| 1 | 33 | 157 |

The model catches **157 of 190 positives**, misses
**33**, and generates **41 false alerts**.
There are 198 flagged records and
928 unflagged records. The original fixed tree
caught 152, missed 38, and generated 237 false alerts on these same records.
The final model therefore catches 5 more positives with
196 fewer false alerts in this historical comparison.
Neither count measures the causal effect
of contacting customers or the financial value of a retention intervention.

At the default 0.50 cutoff, historical-test F1 would be 0.7605,
precision 88.19%, and recall 66.84%. This is
a secondary transparency check; it did not choose the final cutoff.

Training-fit F1 is 1.0000, versus outer mean
0.8159 and historical-test F1 0.8093.
The higher in-sample result is a reason to report validation/test scores rather
than training accuracy. Average precision is reported using the scikit-learn
definition, not trapezoidal PR-curve area. The majority-ranking AP reference
is approximately the 16.84% positive fraction.

## 5. Which variables actually help this final model?

The following measures shuffle ORIGINAL columns in each outer validation fold
five times, using that fold's fitted winner-family model and frozen cutoff.
The table shows means across folds. Shuffling is a reliance diagnostic, not
an estimate of the effect of permanently deleting and retraining a variable.

| Original variable | Mean F1 drop | Fold SD | Mean AP drop | Positive F1 folds |
| --- | --- | --- | --- | --- |
| Tenure | 0.3655 | 0.0227 | 0.3826 | 5/5 |
| Complain | 0.1069 | 0.0218 | 0.1162 | 5/5 |
| MaritalStatus | 0.0563 | 0.0284 | 0.0646 | 5/5 |
| PreferedOrderCat | 0.0505 | 0.0123 | 0.0416 | 5/5 |
| NumberOfAddress | 0.0452 | 0.0138 | 0.0450 | 5/5 |
| DaySinceLastOrder | 0.0324 | 0.0110 | 0.0396 | 5/5 |
| CityTier | 0.0286 | 0.0151 | 0.0331 | 5/5 |
| SatisfactionScore | 0.0283 | 0.0105 | 0.0376 | 5/5 |
| WarehouseToHome | 0.0272 | 0.0163 | 0.0300 | 5/5 |
| PreferredPaymentMode | 0.0260 | 0.0074 | 0.0357 | 5/5 |
| PreferredLoginDevice | 0.0216 | 0.0099 | 0.0230 | 5/5 |
| CashbackAmount | 0.0176 | 0.0138 | 0.0178 | 4/5 |
| Gender | 0.0144 | 0.0046 | 0.0173 | 5/5 |
| OrderAmountHikeFromlastYear | 0.0129 | 0.0072 | 0.0211 | 5/5 |
| NumberOfDeviceRegistered | 0.0108 | 0.0155 | 0.0172 | 3/5 |
| OrderCount | 0.0069 | 0.0088 | 0.0090 | 4/5 |
| HourSpendOnApp | 0.0020 | 0.0066 | 0.0053 | 3/5 |
| CouponUsed | 0.0014 | 0.0097 | 0.0023 | 4/5 |

The five largest mean F1 drops are for **Tenure, Complain, MaritalStatus, PreferedOrderCat, NumberOfAddress**. These are the strongest
reliance signals in the forest's outer validation review. Positive effects
across folds are not p-values or causal effects. Importance gives strength of
reliance, not direction of effect.

The smallest mean F1 drop is for **CouponUsed**: 0.0014
with fold SD 0.0097, positive in
4/5 folds. Consult the full table rather than
assuming the weakest variables in a single decision tree remain weakest in
the forest. No retrained reduced forest was validated in this run, so all
18 inputs are retained. Demographic predictive associations alone do not
establish that the fields should be used for operational targeting.

No variable is established to have zero impact in every setting. Correlations
and interactions can change rankings, and shuffling may create unrealistic
feature combinations. A further reduced model is an optional future experiment,
not part of the current final-model claim.

## 6. Descriptive patterns in the training data

The following associations are descriptive only, using the training partition.
Tenure bins are training quartiles; missing tenure receives its own group.
Tenure units and predictor timing remain unconfirmed.

| Training grouping | Level | Records | Churn=1 | Rate |
| --- | --- | --- | --- | --- |
| Tenure quartile | (-0.001, 2.0] | 1099 | 531 | 48.32% |
| Tenure quartile | (2.0, 9.0] | 1199 | 78 | 6.51% |
| Tenure quartile | (9.0, 16.0] | 1027 | 61 | 5.94% |
| Tenure quartile | (16.0, 61.0] | 982 | 36 | 3.67% |
| Tenure quartile | Missing | 197 | 52 | 26.40% |
| Complain | 0 | 3227 | 356 | 11.03% |
| Complain | 1 | 1277 | 402 | 31.48% |

Use the counts and denominators when discussing these patterns. They cannot
show whether complaints cause churn, whether variables were recorded before
churn, or whether changing a customer's behavior would change their outcome.
The model's strong feature reliance and observed group differences answer
different questions.

## 7. What a limited contact list could capture

Ranking the historical test records by model score gives:

| Top score fraction | Records | Positives captured | Precision | Share of all positives | Lift over prevalence |
| --- | --- | --- | --- | --- | --- |
| 10% | 113 | 105 | 92.92% | 55.26% | 5.51x |
| 20% | 226 | 168 | 74.34% | 88.42% | 4.41x |
| 30% | 338 | 184 | 54.44% | 96.84% | 3.23x |

For example, the top 20% contains **168 of 190** recorded
positives (88.42%) among 226 records, with
74.34% precision. This uses a contact-volume rule,
not the model's fixed 0.325 cutoff, so its counts differ from the confusion
matrix. Lift is relative to random selection at the observed prevalence;
it is not causal uplift, cost savings, or a proven intervention benefit.
Ties use stable row ordering, and no budget rule was used to tune the model.

## 8. Connect the final classifier with k-means

The preserved k-means analysis used seven standardized numeric lifecycle/
shopping inputs, excluding Churn and CustomerID. It selected two clusters
by training silhouette (0.2922), which suggests overlapping broad profiles.
Same-data seed stability was high (minimum ARI 0.9944), not a guarantee of
population stability.

Cluster 0 has shorter tenure, fewer orders/coupons, and lower cashback. Cluster
1 has higher values for those fields, but also MORE days since the last order
(training medians 8 versus 3). Do not label it uniformly more recent or more
engaged. Cashback is not total spending. Training churn rates were 19.20%
versus 10.08%; historical-test rates were 17.99% versus 13.33%.

Final-model performance within the pre-existing historical-test clusters:

| Cluster | Test records | Positives | Precision | Recall | F1 | False alerts | Missed positives |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 856 | 154 | 76.65% | 83.12% | 0.7975 | 39 | 26 |
| 1 | 270 | 36 | 93.55% | 80.56% | 0.8657 | 2 | 7 |

These are exploratory subgroup results with different, smaller denominators.
Cluster membership is not a classifier input and was not used to choose its
family or threshold. The two methods complement each other: segments describe
profiles, while the classifier ranks or flags records using all predictors.

Performance by whether any predictor was originally missing:

| Any input missing? | Test records | Precision | Recall | F1 |
| --- | --- | --- | --- | --- |
| False | 717 | 80.87% | 84.55% | 0.8267 |
| True | 409 | 77.11% | 80.00% | 0.7853 |

Differences here identify possible investigation areas; they do not establish
robustness to a future change in missingness patterns.

## 9. Limits and appropriate conclusions

- This is the best tested eligible F1 procedure. Search was limited to six
  configurations across decision trees and random forests. Different settings
  or business objectives could produce a different choice.
- The winning family was chosen from outer validation scores. Those scores
  can be optimistic for the selected winner; there is no fresh external sample.
- The old test set was already viewed in earlier stages. It supplies historical
  context, not a newly unbiased final verdict.
- Exact-profile grouping does not resolve near-duplicates, provenance, or
  generalization to other businesses. Raw records retain their original weights.
- The source does not establish a future churn horizon or predictor timing.
  Strong discrimination does not prove advance warning of future events.
- No probability calibrator was fitted. The calibration plot and Brier score
  should be considered before treating scores as individual risks.
- Associations, feature reliance, cluster rates, and ranking lift do not establish
  causation or the effectiveness of retention outreach.

The supported conclusion is that the supplied recorded churn labels can be
classified substantially better by the tested ensemble than by the original
shallow tree. Tenure and complaint history carry strong predictive information,
and the existing behavior clusters provide useful context. A fresh prospective
evaluation with known label timing is the most important next validation step.

## 10. Deliverables, reproduction, and verification

Start with **final_analysis.ipynb** for saved outputs and **FINAL_MODEL_GUIDE.md**
for the commented workflow. `final_model.py` reproduces the comparison and
final fit. `predict_churn.py` applies the saved bundle without retraining.
`results/final_model/final_model.joblib` contains preprocessing, the classifier,
the frozen cutoff, expected feature names, and metadata.

The implementation checked grouped splits, unchanged source hash, prediction
coverage, saved metrics, and serialization round-trip. Independent verification
recalculated fold/test metrics, checked the winner/cutoff selection, exercised
reordered inputs and float-valued CityTier codes, and rejected missing columns
and invalid numeric text. The notebook's result-display cells were executed.

Source SHA-256: `db70f1e34bc5326887ea3fb3d2a0854e82c577d55ef3a76fdfb25328631bd44d`. Evaluated versions:
python 3.14.7, numpy 2.5.5, pandas 3.0.1, sklearn 1.9.1, matplotlib 3.11.2, joblib 1.6.0.
The full dependency lock is preserved. New files are local until you commit
and push them; row-level prediction/cache files remain excluded from Git.
The downloadable project ZIP omits raw data and local customer-level files.

## 11. Libraries, methods, and assistance disclosure

Analysis libraries are NumPy, pandas, openpyxl, scikit-learn, matplotlib,
joblib, and threadpoolctl. They were already installed; joblib and threadpoolctl
are now explicit direct requirements because the new code imports them.
Joblib saves the fitted model; threadpoolctl bounds computational threads.

The user confirmed class coverage for **decision trees, random forests, and
k-means**. These are the final project's three analytical methods. Separately
disclose supporting techniques not taught in class, if any: nested group
validation, cutoff tuning, permutation importance, ROC AUC/AP, calibration,
and group-bootstrap intervals. These support evaluation and are not extra
classifier families. Codex assisted with the code and this explanation; write
your own final interpretation and record your contributions accurately.

Method references: [scikit-learn cutoff tuning](https://scikit-learn.org/stable/modules/classification_threshold.html),
[average precision definition](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html).
Dataset source: [Kaggle e-commerce customer churn](https://www.kaggle.com/datasets/ankitverma2010/ecommerce-customer-churn-analysis-and-prediction)
and the supplied workbook dictionary. Source definitions and event timing
remain to be confirmed; no additional dataset was substituted.
