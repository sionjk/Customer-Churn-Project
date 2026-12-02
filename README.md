# E-commerce customer churn analysis

Investigate which customer characteristics help predict recorded churn and
describe customer behavior groups. The project uses decision trees, random
forests, and k-means. Random forest is the final classifier; k-means is a
separate customer segmentation analysis.

## Start here

1. Open [final_analysis.ipynb](final_analysis.ipynb) for saved results and charts.
   Its default `RUN_ANALYSIS=False` lets you review results without retraining.
2. Read [FINAL_MODEL_RESULTS.md](FINAL_MODEL_RESULTS.md) for the findings and
   [FINAL_MODEL_GUIDE.md](FINAL_MODEL_GUIDE.md) for methods and interpretation.
3. Use [starter_analysis.ipynb](starter_analysis.ipynb) for initial dataset
   inspection, [DATA_DICTIONARY.md](DATA_DICTIONARY.md) for column definitions,
   and [NOTES.md](NOTES.md) for personal observations and the work history.

## Install and supply the dataset

From this extracted project folder, using your chosen Python environment:

```powershell
python -m pip install -r requirements.txt
```

Select that environment as your notebook kernel. `requirements.txt` lists
direct dependencies; `requirements-lock.txt` records the complete environment.
These files serve different purposes and are both retained.

The workbook is intentionally separate from this ZIP. Follow
[data/raw/README.md](data/raw/README.md) and place `E Commerce Dataset.xlsx`
inside `data/raw/`. The expected worksheet is `E Comm`.
Saved results can be reviewed without the workbook; rerunning analysis needs it.

## Reproduce the analyses

```powershell
python extended_analysis.py
python final_model.py
```

The first command reproduces the decision-tree reduction experiment and
k-means clusters. The second compares decision trees and random forests and
fits the final classifier. Run them in this order to include cluster-specific
performance in the regenerated final results. These commands overwrite their
generated result folders; they do not change the source workbook.

`first_model.py` contains shared preprocessing and baseline helpers.
`extended_analysis.py` also supplies shared group-validation helpers.
Both are required imports of the final workflow, so keep these Python files.
You do not need to run the old baseline script separately.

## Final model and supporting evidence

- [results/final_model/](results/final_model/) holds the trained model, current
  comparisons, variable importance, metrics, charts, and evaluation audit.
- [results/extended/](results/extended/) holds k-means outputs and the earlier
  full-versus-reduced decision-tree experiment, including tree diagrams/rules.
- [EXTENDED_RESULTS.md](EXTENDED_RESULTS.md) and
  [EXTENDED_GUIDE.md](EXTENDED_GUIDE.md) explain that supporting experiment.
  Its reduced feature set is not the final random forest's feature set.

The final forest uses all 18 predictors and a 0.325 classification cutoff.
The split has 4,504 training rows and 1,126 historical test rows. Exact matching
predictor profiles stay together. Mean outer-validation F1 selected the forest;
the previously viewed historical test set is secondary evidence. See the final
report for the full results, limitations, and library/assistance disclosures.

## Score a new customer file

```powershell
python predict_churn.py --input "new_customers.csv"
```

Use the 18 original predictor column names. CustomerID is optional, and Churn
is ignored as an input. See the final guide for Excel input and output options.
Default predictions go in the Git-ignored `results/final_model/local/` folder.

## What was removed from this handoff

The older first-model notebook, guide, report, and `results/first_model/`
outputs were superseded by the extended/final analysis. The extended notebook
was also removed: the final notebook already presents the k-means results,
and the extended report, script, tables, and tree figures retain the reduction
experiment. Historical references in personal notes document earlier work.

The raw workbook, customer-level predictions, caches, and Git history are
excluded. Scripts, final results, reduced-tree evidence, k-means results, and
personal notes remain. This cleaned ZIP does not change the original Git
working folder automatically.
