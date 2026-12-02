"""First supervised model: a shallow decision tree with honest feature review.

Run: python first_model.py
Outputs: results/first_model/ (replaced on rerun). The source workbook is read-only.
Read EXTENDED_GUIDE.md for the baseline comparison and shared methodology.
"""
from pathlib import Path
import hashlib
import json
import platform
import re
import textwrap

import matplotlib
matplotlib.use('Agg')  # Save figures without requiring a desktop plotting window.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, balanced_accuracy_score, confusion_matrix,
                             ConfusionMatrixDisplay)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

PROJECT = Path(__file__).resolve().parent
DATA = PROJECT / 'data/raw/E Commerce Dataset.xlsx'
RESULTS = PROJECT / 'results/first_model'
SEED = 42
CATEGORICAL = ['PreferredLoginDevice', 'PreferredPaymentMode', 'Gender',
               'PreferedOrderCat', 'MaritalStatus', 'CityTier']


def make_model(columns):
    """Build a fresh preprocessing pipeline for each training fold.

    Median replacements and category vocabularies are learned only in fit().
    One-hot encoding avoids imposing a false order on payment modes/city tiers.
    Missing indicators let the tree use whether a measurement was recorded.
    Scaling is unnecessary for this tree; future k-means will need it.
    """
    categorical = [c for c in CATEGORICAL if c in columns]
    numeric = [c for c in columns if c not in categorical]
    prep = ColumnTransformer([
        ('numeric', SimpleImputer(strategy='median', add_indicator=True), numeric),
        ('category', Pipeline([
            ('fill', SimpleImputer(strategy='most_frequent')),
            ('encode', OneHotEncoder(handle_unknown='ignore', sparse_output=False)),
        ]), categorical),
    ])
    # Fixed starter settings, chosen BEFORE evaluating any outcomes.
    # Depth 4 limits complexity. Leaves need >=20 training rows.
    # Balanced weights emphasize the less common class; probabilities therefore
    # should not be read as calibrated real-world churn risk.
    return Pipeline([
        ('prepare', prep),
        ('tree', DecisionTreeClassifier(max_depth=4, min_samples_leaf=20,
                                        class_weight='balanced', random_state=SEED)),
    ])


def scores(y, prediction):
    """Class 1 is the positive label; its business meaning remains an assumption."""
    return {
        'accuracy': accuracy_score(y, prediction),
        'balanced_accuracy': balanced_accuracy_score(y, prediction),
        'precision': precision_score(y, prediction, zero_division=0),
        'recall': recall_score(y, prediction, zero_division=0),
        'f1': f1_score(y, prediction, zero_division=0),
    }


def save_tree_plot(model):
    """Wrap names to keep the full fitted tree readable without truncating it."""
    names = model.named_steps['prepare'].get_feature_names_out()
    readable = [textwrap.fill(re.sub(r'(?<=[a-z])(?=[A-Z])', ' ',
                                    name.split('__', 1)[-1]).replace('_', ' '), 22)
                for name in names]
    fig, ax = plt.subplots(figsize=(32, 14))
    plot_tree(model.named_steps['tree'], feature_names=readable,
              class_names=['0', '1'], filled=True, rounded=True,
              impurity=False, fontsize=8, ax=ax)
    ax.set_title('Fitted decision tree: recorded Churn labels 0/1\nValue entries reflect class weights; they are not raw customer counts')
    fig.tight_layout()
    fig.savefig(RESULTS/'fitted_tree.png', dpi=180)
    plt.close(fig)


def run():
    RESULTS.mkdir(parents=True, exist_ok=True)
    raw = pd.read_excel(DATA, sheet_name='E Comm', engine='openpyxl')
    source_hash = hashlib.sha256(DATA.read_bytes()).hexdigest()
    if raw['CustomerID'].isna().any() or raw['CustomerID'].duplicated().any():
        raise ValueError('Missing/repeated IDs require review before running this split.')
    if raw['Churn'].isna().any() or not raw['Churn'].isin([0, 1]).all():
        raise ValueError('Target must be nonmissing 0/1; never impute outcome labels.')

    # Exclude ID and outcome from the features, while retaining every customer.
    X = raw.drop(columns=['CustomerID', 'Churn']).copy()
    y = raw['Churn'].astype(int)
    # Match profiles WITHOUT using Churn. Even identical features with different
    # outcomes belong together. dropna=False treats matching missing positions
    # as part of a profile. This groups exact matches, not near-duplicates.
    groups = X.groupby(list(X.columns), dropna=False, sort=False).ngroup()
    for column in CATEGORICAL:
        # sklearn expects ordinary object strings / np.nan for these inputs.
        X[column] = X[column].astype('string').astype(object)
        X[column] = X[column].where(pd.notna(X[column]), np.nan)

    # Use the FIRST fold, not the best-scoring fold, as the approximately 20%
    # test partition. Stratification is approximate under the group constraint.
    split = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    train_idx, test_idx = next(split.split(X, y, groups))
    assert set(groups.iloc[train_idx]).isdisjoint(groups.iloc[test_idx])
    X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
    train_groups = groups.iloc[train_idx]
    X_test, y_test = X.iloc[test_idx], y.iloc[test_idx]
    assert set(y_train) == set(y_test) == {0, 1}
    assignment = pd.DataFrame({'CustomerID': raw.CustomerID, 'profile_group': groups,
                               'partition': 'train'})
    assignment.loc[test_idx, 'partition'] = 'test'

    # Cross-validation takes place ONLY inside the training partition.
    # Each fold rebuilds imputers, encoders, and the tree from scratch.
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED+1)
    cv_rows, importance_rows, removal_rows = [], [], []
    for fold, (fit_idx, val_idx) in enumerate(folds.split(X_train, y_train, train_groups), 1):
        assert set(train_groups.iloc[fit_idx]).isdisjoint(train_groups.iloc[val_idx])
        fit_X, val_X = X_train.iloc[fit_idx], X_train.iloc[val_idx]
        fit_y, val_y = y_train.iloc[fit_idx], y_train.iloc[val_idx]
        assert set(fit_y) == set(val_y) == {0, 1}
        model = make_model(X.columns).fit(fit_X, fit_y)
        base = DummyClassifier(strategy='most_frequent').fit(fit_X, fit_y)
        full_f1 = f1_score(val_y, model.predict(val_X), zero_division=0)
        for name, estimator in [('decision_tree', model), ('majority_baseline', base)]:
            cv_rows.append({'fold': fold, 'model': name, **scores(val_y, estimator.predict(val_X))})

        # Shuffle ORIGINAL columns, so a categorical variable is assessed as a
        # whole rather than being split into many one-hot importance scores.
        permutation = permutation_importance(model, val_X, val_y, scoring='f1',
                                             n_repeats=10, random_state=SEED+fold, n_jobs=1)
        for j, column in enumerate(X.columns):
            for repeat, delta in enumerate(permutation.importances[j]):
                importance_rows.append({'fold': fold, 'repeat': repeat+1,
                                        'feature': column, 'f1_drop': float(delta)})
            # Refit without ONE feature on the same fold. This tests whether
            # other variables can substitute for it. Never remove several
            # features simultaneously based on these individual comparisons.
            remaining = X.columns.drop(column)
            reduced = make_model(remaining).fit(fit_X[remaining], fit_y)
            without_f1 = f1_score(val_y, reduced.predict(val_X[remaining]), zero_division=0)
            removal_rows.append({'fold': fold, 'feature': column, 'full_f1': full_f1,
                                 'without_f1': without_f1, 'f1_change_if_removed': without_f1-full_f1})
        assignment.loc[train_idx[val_idx], 'validation_fold'] = fold
        print(f'Completed validation fold {fold}/5', flush=True)

    cv = pd.DataFrame(cv_rows)
    cv_summary = cv.groupby('model')[list(scores([0, 1], [0, 1]))].agg(['mean', 'std'])
    cv_summary.columns = ['_'.join(c) for c in cv_summary.columns]
    importance = pd.DataFrame(importance_rows)
    # SD below is across FIVE fold means, not a significance test or a 95% CI.
    fold_importance = importance.groupby(['feature', 'fold']).f1_drop.mean().reset_index()
    ranking = fold_importance.groupby('feature').f1_drop.agg(['mean', 'std']).rename(
        columns={'mean': 'mean_f1_drop', 'std': 'sd_across_folds'}).sort_values('mean_f1_drop', ascending=False)
    removal = pd.DataFrame(removal_rows)
    removal_summary = removal.groupby('feature').f1_change_if_removed.agg(['mean', 'std'])
    removal_summary.columns = ['mean_f1_change_if_removed', 'sd_removal_change']
    review = ranking.join(removal_summary)

    # Keep ALL features for this baseline. The feature review above is evidence
    # for later experiments, not a hidden feature-selection step.
    final_model = make_model(X.columns).fit(X_train, y_train)
    baseline = DummyClassifier(strategy='most_frequent').fit(X_train, y_train)
    test_rows = []
    for name, estimator in [('decision_tree', final_model), ('majority_baseline', baseline)]:
        test_rows.append({'model': name, **scores(y_test, estimator.predict(X_test))})
    test_metrics = pd.DataFrame(test_rows).set_index('model')
    prediction = final_model.predict(X_test)
    matrix = confusion_matrix(y_test, prediction, labels=[0, 1])
    # Save IDs and predictions locally for auditing, but keep them out of Git.
    pd.DataFrame({'CustomerID': raw.iloc[test_idx].CustomerID, 'actual': y_test,
                  'predicted': prediction}).to_csv(RESULTS/'test_predictions.csv', index=False)
    assignment.to_csv(RESULTS/'split_assignments.csv', index=False)
    cv.to_csv(RESULTS/'cv_fold_metrics.csv', index=False)
    cv_summary.to_csv(RESULTS/'cv_summary.csv')
    test_metrics.to_csv(RESULTS/'test_metrics.csv')
    importance.to_csv(RESULTS/'permutation_repeats.csv', index=False)
    removal.to_csv(RESULTS/'removal_fold_results.csv', index=False)
    review.to_csv(RESULTS/'feature_review.csv')
    pd.DataFrame(matrix, index=['actual_0', 'actual_1'], columns=['predicted_0', 'predicted_1']).to_csv(RESULTS/'confusion_matrix.csv')

    plt.rcParams.update({'font.size': 12, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, ax = plt.subplots(figsize=(7, 5))
    ConfusionMatrixDisplay(matrix, display_labels=['0', '1']).plot(ax=ax, cmap='Blues', colorbar=False)
    ax.set_title('Decision tree: held-out test results\nRecorded Churn labels')
    fig.tight_layout()
    fig.savefig(RESULTS/'confusion_matrix.png', dpi=200)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(11, 8))
    view = review.sort_values('mean_f1_drop')
    ax.barh(view.index, view.mean_f1_drop, xerr=view.sd_across_folds, color='#2867AC', capsize=3)
    ax.axvline(0, color='#333333', linewidth=0.8)
    ax.set_xlabel('Decrease in validation F1 after shuffling a feature')
    ax.set_title('Feature importance: training-validation folds only\nError bars: SD across five fold means, not confidence intervals')
    fig.tight_layout()
    fig.savefig(RESULTS/'feature_importance.png', dpi=200)
    plt.close(fig)
    names = final_model.named_steps['prepare'].get_feature_names_out().tolist()
    tree = final_model.named_steps['tree']
    (RESULTS/'tree_rules.txt').write_text(export_text(tree, feature_names=names), encoding='utf-8')
    save_tree_plot(final_model)

    metadata = {
        'source_sha256': source_hash, 'rows': len(raw), 'features': list(X.columns),
        'train_rows': len(train_idx), 'test_rows': len(test_idx),
        'train_positive_rate': float(y_train.mean()), 'test_positive_rate': float(y_test.mean()),
        'profile_groups': int(groups.nunique()), 'repeats_after_first': int(len(raw)-groups.nunique()),
        'group_overlap_train_test': 0, 'seed': SEED,
        'tree_settings': {'max_depth': 4, 'min_samples_leaf': 20, 'class_weight': 'balanced'},
        'python': platform.python_version(), 'pandas': pd.__version__,
        'scikit_learn': sklearn.__version__, 'matplotlib': matplotlib.__version__,
        'test_use': 'Final performance only; not used for feature ranking or removals.',
        'label_assumption': '1 is treated as the positive churn label; source dictionary only says Churn Flag.',
    }
    (RESULTS/'run_metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    assert hashlib.sha256(DATA.read_bytes()).hexdigest() == source_hash
    print('\nHeld-out performance:\n', test_metrics.round(4).to_string())
    print('\nFeature review:\n', review.round(4).to_string())
    return {'cv_summary': cv_summary, 'test_metrics': test_metrics, 'feature_review': review,
            'metadata': metadata, 'model': final_model}


if __name__ == '__main__':
    run()
