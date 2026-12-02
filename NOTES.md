# My investigation notes

Fill in the blanks yourself. These are working notes, not a finished report.

## 1. Problem in my own words

- The business question I want to investigate:
- The decision this analysis might inform:
- What one row appears to represent:
- What this dataset cannot establish:

## 2. Source and definitions

- Dataset URL: https://www.kaggle.com/datasets/ankitverma2010/ecommerce-customer-churn-analysis-and-prediction
- My original download date (check your records):
- Workbook: `data/raw/E Commerce Dataset.xlsx`; customer sheet: `E Comm`.
- Does the source explicitly confirm what Churn=0 and Churn=1 mean? Evidence:
- What is the churn definition and observation/prediction period? Evidence or unknown:
- Tenure units, distance units, cashback currency, and app-hours time window:
- What evidence is available about collection and independent customers?

## 3. First observations

1. Dataset size and storage types:
2. Most incomplete columns and number of affected rows:
3. What I learned from repeated profiles:
4. Category labels I need to investigate:
5. One unusual numeric value and why I have not deleted it:
6. Target balance and what it means for later evaluation:

## 4. Decision log

Document changes before applying them. An unresolved question is a valid entry.
No transformations have been applied by the supplied starter.

| Date | Column / issue | Evidence | Decision and reason | Rows affected | Status |
|---|---|---|---|---|---|
| | Missing measurements | | | | Unresolved |
| | Repeated profiles under distinct IDs | | | | Unresolved |
| | Possible category synonyms | | | | Unresolved |
| | Unusual numeric values | | | | Unresolved |
| | Test-set design | | | | Not started |

## 5. My first independent code exercise

- Column I inspected:
- What each line of my code does:
- What the output shows:
- A plausible explanation:
- What evidence would change my interpretation:

## 6. Questions for later, after reserving test data

Choose two or three rather than every possible comparison.

- My first predictor-versus-churn question:
- What table or chart would answer it:
- Which group sizes / missing values need to accompany the comparison:

## 7. Sources and assistance record

- Workbook's `Data Dict` sheet: definitions, with unresolved gaps noted.
- Course materials I used:
- External documentation / code I used and where:
- AI assistance: Codex created the starter inspection code and explanatory
  guide on November 15, 2026. I completed: [describe your own contributions].

This record is for transparency and later citation; it does not establish
what assistance your course permits. Follow your instructor's actual policy.

## 8. First-model implementation record (November 30, 2026)

Codex implemented and evaluated the requested first decision-tree model. See
MODEL_GUIDE.md for the reasoning and MODEL_RESULTS.md for measured results.
The blank personal observation sections above remain for my own interpretation.

| Decision | Implemented approach |
|---|---|
| ID and outcome | Excluded CustomerID from predictors; Churn is the target |
| Records and features | Retained all 5,630 records and 18 candidate predictors |
| Repeated profiles | Grouped by exact predictor values, excluding ID and target |
| Evaluation | Seeded 80/20 group split; five group-validation folds inside training |
| Missing values | Training-median numeric imputation with indicators; categorical mode |
| Categories | One-hot encoding; preserved uncertain synonyms; CityTier categorical |
| Tree | Depth 4, minimum leaf size 20, balanced class weights; no tuning yet |
| Variable review | Validation permutation and single-column-removal comparisons |
| Test results | Recall 80.00%, precision 39.07%, F1 0.525; 237 false positives |

Strongest predictive evidence: Tenure. No variable was labeled statistically
significant, and no raw values were deleted or rewritten. Definitions, timing,
near-duplicate provenance, and category mappings remain unresolved.

My interpretation of these results:

My next justified experiment:

## 9. Extended analysis record (December 1, 2026)

Codex implemented the requested k-means and expanded tree analysis. The
original split/workbook were preserved. Tuning and variable selection use
nested group validation; the old test set is explicitly secondary context.
See EXTENDED_RESULTS.md for results, uncertainty, and full/reduced tradeoffs.
The reduced classifier omits PreferredLoginDevice, Gender, and HourSpendOnApp
as inputs, retaining the raw columns. k-means uses seven numeric behavior
variables and selects two clusters without using Churn for fitting/selection.

My interpretation of the precision/recall tradeoff:

Why the variable evidence does or does not justify omission:

What the clusters tell me, and what they cannot establish:

Methods/libraries outside my class that I need to disclose:

## 10. Superseded experiment (December 1, 2026; not the course submission)

Codex compared five model families with nested group validation and training-only
threshold tuning. Histogram gradient boosting was selected by mean outer F1
(0.8251 versus random forest 0.8159). Final settings: 200 iterations, 31 maximum
leaves, learning rate 0.05, L2=1, cutoff 0.35, and all 18 predictor columns.
The old test set remains historical context: F1 0.7969, 155 true positives,
35 missed positives, and 44 false alerts. The raw source and original split
were preserved. The saved pipeline supports scoring new CSV/Excel files.

My explanation of the choice and its tradeoffs:

Why the earlier reduced-tree subset is not automatically valid for this model:

Methods outside class to disclose:

My contribution and final interpretation:

## 11. Course-aligned final classifier (December 2, 2026)

The user confirmed decision trees, random forests, and k-means as the three
course-covered analytical methods. The prior final recommendation in section 10
is superseded. Codex restricted the active comparison to the two eligible
classifier families and refitted the random forest. K-means remains the
separate segmentation method. Mean validation F1: 0.8159;
historical-test F1: 0.8093; cutoff: 0.325.
The raw data, original split, and prior decision-tree/k-means stages remain intact.

My explanation of the choice and its tradeoffs:

Why the earlier reduced-tree subset is not automatically valid for this model:

Methods outside class to disclose:

My contribution and final interpretation:
