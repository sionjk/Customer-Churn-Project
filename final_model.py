"""Compare course-covered decision trees and random forests; save the winner.

Run: python final_model.py
All tuning, including the classification threshold, stays within training data.
The historical test split is evaluated only after the selection is frozen.
K-means in extended_analysis.py supplies the separate segmentation method.

Reading order: prepare_inputs -> candidates -> select_inside_training -> run.
X means predictor columns; y means the recorded 0/1 churn outcome. A fold is
a temporary training/validation split. OOF means out-of-fold: each score was
produced by a model that did not train on that customer's validation fold.
Outputs include the fitted model, comparison tables, and diagnostic charts.
"""
from datetime import datetime, timezone
import hashlib
import json
import platform
import time

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             brier_score_loss, confusion_matrix, ConfusionMatrixDisplay,
                             f1_score, matthews_corrcoef, precision_score, recall_score,
                             roc_auc_score, roc_curve, precision_recall_curve)
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

from first_model import DATA, PROJECT, SEED, CATEGORICAL, make_model
from extended_analysis import group_folds

OUT = PROJECT / 'results/final_model'
LOCAL = OUT / 'local'
THRESHOLDS = np.round(np.arange(.10, .901, .025), 3)


def json_write(path, obj):
    """Write a JSON-compatible object as readable metadata at the given path."""
    path.write_text(json.dumps(obj, indent=2), encoding='utf-8')


def prepare_inputs(frame, features):
    """Return a copy of the required predictors in their saved column order.

    frame is a customer table; features is the required list of column names.
    Validate numeric values and normalize category types, leaving missing
    cells for the pipeline. Medians and category encodings are learned during
    fitting, never here. Extra columns such as CustomerID and Churn are omitted.
    This helper is also used by predict_churn.py for consistent new inputs.
    """
    missing = [c for c in features if c not in frame.columns]
    if missing:
        raise ValueError(f'Missing required input columns: {missing}')
    X = frame[features].copy()
    for c in features:
        if c in CATEGORICAL:
            if c == 'CityTier':
                # Normalize integer-valued numeric codes consistently, including CSV floats.
                numeric = pd.to_numeric(X[c], errors='raise')
                if not np.allclose(numeric.dropna(), np.round(numeric.dropna())):
                    raise ValueError('CityTier must contain integer-valued codes or missing values.')
                X[c] = numeric.astype('Int64')
            X[c] = X[c].astype('string').astype(object)
            X[c] = X[c].where(pd.notna(X[c]), np.nan)
        else:
            X[c] = pd.to_numeric(X[c], errors='raise')
            if np.isinf(X[c].dropna().to_numpy(dtype=float)).any():
                raise ValueError(f'Infinite values found in {c}.')
    return X


def candidates(columns):
    """Return three unfitted pipelines for each eligible classifier family.

    columns specifies the input features. Each candidate pairs its settings
    with a pipeline that learns preprocessing and then fits a classifier.
    Only decision trees and random forests compete here; k-means is separate.
    """
    preprocess = make_model(columns).named_steps['prepare']
    families = {}
    def add(family, setting, estimator):
        """Attach an independent preprocessor and register this candidate."""
        steps = [('prepare', clone(preprocess))]
        steps.append(('classifier', estimator))
        families.setdefault(family, []).append((setting, Pipeline(steps)))
    # Depth limits tree complexity; minimum leaf size limits very small groups.
    # Class weights give the minority outcome more influence during fitting.
    for depth, leaf, weight in [(4, 20, 'balanced'), (8, 10, 'balanced'), (8, 10, None)]:
        setting = {'max_depth': depth, 'min_samples_leaf': leaf, 'class_weight': weight}
        add('decision_tree', setting, DecisionTreeClassifier(**setting, random_state=SEED))
    # Each forest averages 300 trees. sqrt restricts the features considered
    # at each split; balanced_subsample recomputes weights per bootstrap sample.
    for depth, leaf, weight in [(None, 1, 'balanced_subsample'), (None, 2, None), (12, 3, 'balanced_subsample')]:
        setting = {'max_depth': depth, 'min_samples_leaf': leaf, 'class_weight': weight, 'n_estimators': 300}
        add('random_forest', setting, RandomForestClassifier(**setting, max_features='sqrt', random_state=SEED, n_jobs=2))
    return families


def evaluate(y, probability, threshold, sample_weight=None):
    """Return classification and score-quality metrics for known outcomes.

    y contains actual labels and probability contains Churn=1 scores in the
    same row order. threshold converts scores to labels. Optional row weights
    represent repeated group draws in the bootstrap uncertainty calculation.
    F1 balances precision and recall; AUC/AP assess ranking across cutoffs.
    """
    pred = (np.asarray(probability) >= threshold).astype(int)
    # TN = correct non-churn, FP = false alert, FN = missed churn, TP = caught churn.
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1], sample_weight=sample_weight).ravel()
    return {'accuracy': accuracy_score(y, pred, sample_weight=sample_weight),
            'balanced_accuracy': balanced_accuracy_score(y, pred, sample_weight=sample_weight),
            'precision': precision_score(y, pred, zero_division=0, sample_weight=sample_weight),
            'recall': recall_score(y, pred, zero_division=0, sample_weight=sample_weight),
            'specificity': tn / (tn + fp), 'negative_predictive_value': tn / (tn + fn) if tn + fn else 0.,
            'f1': f1_score(y, pred, zero_division=0, sample_weight=sample_weight),
            'mcc': matthews_corrcoef(y, pred, sample_weight=sample_weight),
            'roc_auc': roc_auc_score(y, probability, sample_weight=sample_weight),
            'average_precision': average_precision_score(y, probability, sample_weight=sample_weight),
            'brier_score': brier_score_loss(y, probability, sample_weight=sample_weight),
            'tn': float(tn), 'fp': float(fp), 'fn': float(fn), 'tp': float(tp)}


def threshold_table(y, p):
    """Return F1, precision, recall, and alert share for each preset cutoff.

    The caller supplies training OOF scores p and matching labels y. The grid
    runs from 0.100 to 0.900 in steps of 0.025. A lower cutoff flags more rows,
    generally trading greater recall for more false alerts.
    """
    rows = []
    for t in THRESHOLDS:
        pred = p >= t
        rows.append({'threshold': float(t), 'f1': f1_score(y, pred),
                     'precision': precision_score(y, pred, zero_division=0),
                     'recall': recall_score(y, pred), 'flagged_fraction': float(pred.mean())})
    return pd.DataFrame(rows)


def select_inside_training(X, y, groups, variants, seed):
    """Choose a candidate and cutoff using only the supplied training portion.

    X/y are predictors/outcomes; groups keeps identical profiles together.
    variants contains the settings and unfitted pipelines for one family.
    Three inner folds supply OOF scores for each candidate. Return the best
    candidate's template, scores, and cutoff curve, plus all trial summaries.
    Because these scores drive selection, a separate outer fold is needed
    to evaluate the chosen procedure; inner scores are optimistic diagnostics.
    """
    folds = group_folds(X, y, groups, 3, seed)
    trials = []
    best = None
    for candidate, (settings, template) in enumerate(variants):
        # Fill each position once with a score from its held-out inner fold.
        p = np.full(len(y), np.nan)
        for fit, val in folds:
            # clone starts fresh, so learned medians/encodings cannot cross folds.
            model = clone(template).fit(X.iloc[fit], y.iloc[fit])
            p[val] = model.predict_proba(X.iloc[val])[:, 1]
        assert np.isfinite(p).all()
        curve = threshold_table(y, p)
        # Resolve exact ties with the cutoff closest to .50, then the lower cutoff.
        picked = curve.assign(distance=(curve.threshold - .5).abs()).sort_values(
            ['f1', 'distance', 'threshold'], ascending=[False, True, True]).iloc[0]
        ap = average_precision_score(y, p)
        record = {'candidate': candidate, 'settings': settings, 'threshold': float(picked.threshold),
                  'inner_f1': float(picked.f1), 'inner_average_precision': float(ap)}
        trials.append(record)
        # Maximize F1, then average precision; prefer the earlier candidate on ties.
        key = (picked.f1, ap, -candidate)
        if best is None or key > best['key']:
            best = {'key': key, 'record': record, 'template': template, 'oof_probability': p, 'curve': curve}
    return best, trials


def audit_data(raw):
    """Save column missingness/types and return overall dataset counts.

    raw is the unmodified workbook table. This is a descriptive audit, not
    a cleaning step or a measure of prediction quality.
    """
    audit = pd.DataFrame({'dtype': raw.dtypes.astype(str), 'missing_count': raw.isna().sum(),
                          'missing_percent': 100 * raw.isna().mean(), 'distinct_observed': raw.nunique()})
    audit.to_csv(OUT / 'data_audit.csv')
    return {'rows': len(raw), 'columns': len(raw.columns),
            'positive_count': int(raw.Churn.sum()), 'positive_fraction': float(raw.Churn.mean()),
            'rows_with_missing': int(raw.isna().any(axis=1).sum()),
            'columns_with_missing': int(raw.isna().any().sum())}


def permutation_review(fold_models, X, y, folds, family):
    """Measure how the selected family's held-out scores depend on each input.

    Use saved outer-fold models and their frozen cutoffs. Shuffle each original
    column five times per validation fold and record the drop in F1 and AP.
    Save individual repeats and return a summary across fold means. Positive
    drops suggest predictive reliance, not causation or statistical significance.
    This review does not remove features or refit the selected model.
    """
    rows = []
    for fold, (_, val) in enumerate(folds, 1):
        entry = fold_models[(fold, family)]
        model, threshold = entry['model'], entry['threshold']
        vx, vy = X.iloc[val], y.iloc[val]
        original = model.predict_proba(vx)[:, 1]
        base_f1 = f1_score(vy, original >= threshold)
        base_ap = average_precision_score(vy, original)
        rng = np.random.default_rng(SEED + fold)
        for feature in X.columns:
            for repeat in range(5):
                changed = vx.copy()
                # Shuffle before encoding, so all levels of one category move together.
                changed[feature] = rng.permutation(changed[feature].to_numpy())
                p = model.predict_proba(changed)[:, 1]
                rows.append({'fold': fold, 'feature': feature, 'repeat': repeat + 1,
                             'f1_drop': base_f1 - f1_score(vy, p >= threshold),
                             'ap_drop': base_ap - average_precision_score(vy, p)})
        print(f'Winner feature review: fold {fold}/5 complete.', flush=True)
    detail = pd.DataFrame(rows)
    # Average repeats within each fold first; SD then describes variation across folds.
    by_fold = detail.groupby(['feature', 'fold'])[['f1_drop', 'ap_drop']].mean().reset_index()
    review = by_fold.groupby('feature').agg(f1_drop_mean=('f1_drop', 'mean'), f1_drop_sd=('f1_drop', 'std'),
                                           ap_drop_mean=('ap_drop', 'mean'), ap_drop_sd=('ap_drop', 'std'))
    review['positive_f1_folds'] = by_fold.assign(positive=by_fold.f1_drop > 0).groupby('feature').positive.sum()
    review = review.sort_values('f1_drop_mean', ascending=False)
    detail.to_csv(OUT / 'feature_permutation_repeats.csv', index=False)
    review.to_csv(OUT / 'feature_importance.csv')
    return review


def group_bootstrap(y, p, threshold, groups):
    """Conditional uncertainty for a frozen model on the historical test records.

    Resample whole original-profile groups. This does not account for retraining,
    family selection, near-duplicate dependence, or historical test exposure.
    Inputs are labels, fixed scores/cutoff, and aligned group IDs. Save the
    2.5th/97.5th percentiles of valid draws as approximate 95% intervals.
    """
    codes, unique = pd.factorize(groups)
    rng = np.random.default_rng(SEED)
    records = []
    for _ in range(500):
        # Give every row in a group the same multiplicity instead of copying rows.
        weights = np.bincount(rng.integers(0, len(unique), len(unique)), minlength=len(unique))[codes]
        # ROC AUC requires both outcomes to be represented in a draw.
        if len(np.unique(np.asarray(y)[weights > 0])) < 2:
            continue
        records.append(evaluate(y, p, threshold, weights))
    values = pd.DataFrame(records)
    metrics = ['f1', 'precision', 'recall', 'accuracy', 'balanced_accuracy', 'roc_auc', 'average_precision', 'brier_score']
    intervals = values[metrics].quantile([.025, .975]).T
    intervals.columns = ['lower_95', 'upper_95']
    intervals.to_csv(OUT / 'historical_test_bootstrap_intervals.csv')


def save_final_diagnostics(y, p, threshold, oof_y, oof_p, inner_curve, review, summary, groups):
    """Save interpretation tables/plots and return historical-test metrics.

    y/p/groups describe historical test rows. oof_y/oof_p describe outer
    validation predictions, and inner_curve records training cutoff selection.
    review and summary supply feature and model comparisons. These sources
    stay distinct in the charts: test results do not choose the final cutoff.
    """
    historical = evaluate(y, p, threshold)
    pd.Series(historical, name='value').to_csv(OUT / 'historical_test_metrics.csv', index_label='metric')
    # The conventional 0.50 cutoff is a comparison only, not a new selection step.
    pd.Series(evaluate(y, p, .5), name='value').to_csv(OUT / 'historical_test_default_cutoff.csv', index_label='metric')
    matrix = confusion_matrix(y, p >= threshold, labels=[0, 1])
    pd.DataFrame(matrix, index=['actual_0', 'actual_1'], columns=['predicted_0', 'predicted_1']).to_csv(OUT / 'confusion_matrix.csv')
    group_bootstrap(y, p, threshold, groups)
    fig, ax = plt.subplots(figsize=(7, 5))
    ConfusionMatrixDisplay(matrix).plot(ax=ax, cmap='Blues', colorbar=False)
    ax.set_title(f'Final classifier: historical test\nCutoff {threshold:.3f}; this test was previously viewed')
    fig.tight_layout(); fig.savefig(OUT / 'confusion_matrix.png', dpi=180); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for label, target, probability in [('Outer OOF', oof_y, oof_p), ('Historical test', y, p)]:
        precision, recall, _ = precision_recall_curve(target, probability)
        fpr, tpr, _ = roc_curve(target, probability)
        axes[0].plot(recall, precision, label=f'{label}: AP {average_precision_score(target, probability):.3f}')
        axes[1].plot(fpr, tpr, label=f'{label}: AUC {roc_auc_score(target, probability):.3f}')
    axes[0].axhline(float(np.mean(y)), color='gray', linestyle='--', label='Historical positive fraction')
    axes[0].set(xlabel='Recall', ylabel='Precision', title='Precision–recall curve', xlim=(0, 1), ylim=(0, 1.02))
    axes[1].plot([0, 1], [0, 1], '--', color='gray')
    axes[1].set(xlabel='False positive rate', ylabel='True positive rate', title='ROC curve', xlim=(0, 1), ylim=(0, 1.02))
    for ax in axes: ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / 'ranking_curves.png', dpi=180); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 5))
    for metric in ['f1', 'precision', 'recall']:
        ax.plot(inner_curve.threshold, inner_curve[metric], label=metric)
    ax.axvline(threshold, color='black', linestyle='--', label=f'Selected {threshold:.3f}')
    ax.set(xlabel='Score cutoff', ylabel='Score', title='Final cutoff chosen using inner OOF predictions only', ylim=(0, 1.02))
    ax.legend(); fig.tight_layout(); fig.savefig(OUT / 'threshold_selection.png', dpi=180); plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 8))
    view = review.sort_values('f1_drop_mean')
    ax.barh(view.index, view.f1_drop_mean, xerr=view.f1_drop_sd, capsize=3, color='#28749b')
    ax.axvline(0, color='gray', linewidth=.8)
    ax.set(xlabel='F1 decrease after shuffling an original variable', title='Selected family: outer-validation feature reliance\nError bars show SD across five fold means')
    fig.tight_layout(); fig.savefig(OUT / 'feature_importance.png', dpi=180); plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 5))
    view = summary.sort_values('f1_mean')
    ax.barh(view.index, view.f1_mean, xerr=view.f1_std, capsize=3, color='#31875b')
    ax.set(xlim=(0, 1), xlabel='Mean outer-validation F1', title='Nested group comparison; error bars are fold SD')
    fig.tight_layout(); fig.savefig(OUT / 'model_comparison.png', dpi=180); plt.close(fig)
    # Quantile bins reveal calibration limitations; no calibrator is fitted here.
    bins = pd.DataFrame({'score': p, 'actual': np.asarray(y)})
    bins['bin'] = pd.qcut(bins.score, q=10, duplicates='drop')
    calibration = bins.groupby('bin', observed=True).agg(records=('actual', 'size'),
                  mean_score=('score', 'mean'), observed_fraction=('actual', 'mean'))
    calibration.to_csv(OUT / 'historical_test_calibration.csv')
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(calibration.mean_score, calibration.observed_fraction, 'o-', label='Historical test bins')
    ax.plot([0, 1], [0, 1], '--', color='gray', label='Perfect calibration')
    ax.set(xlabel='Mean model score', ylabel='Observed positive fraction', xlim=(0, 1), ylim=(0, 1),
           title='Calibration check; probabilities are not guaranteed risks')
    ax.legend(); fig.tight_layout(); fig.savefig(OUT / 'calibration.png', dpi=180); plt.close(fig)
    # Ranking utility, not causal uplift or financial return.
    ranked = pd.DataFrame({'actual': np.asarray(y), 'score': p}).sort_values('score', ascending=False, kind='stable')
    # Estimate how many recorded positives appear in the top 10%, 20%, and 30%.
    rows = []
    for fraction in [.1, .2, .3]:
        n = int(np.ceil(len(y) * fraction)); positives = int(ranked.iloc[:n].actual.sum())
        rows.append({'target_fraction': fraction, 'records': n, 'positive_labels': positives,
                     'precision': positives / n, 'positive_capture': positives / np.sum(y),
                     'lift_over_prevalence': (positives / n) / np.mean(y)})
    pd.DataFrame(rows).to_csv(OUT / 'historical_test_ranking_capture.csv', index=False)
    return historical


def run():
    """Run the full comparison from the local workbook and return the final choice.

    Reproduce the original split, evaluate candidate procedures within training,
    fit the selected family, then report historical-test results. Write model,
    plots, and aggregate tables under results/final_model/; customer-level
    predictions and fold-model caches stay in its Git-ignored local/ folder.
    Reruns replace generated files. The source workbook is never edited.
    """
    # 1. Read and validate the source. The hash identifies the exact input file.
    OUT.mkdir(parents=True, exist_ok=True); LOCAL.mkdir(exist_ok=True)
    source_hash = hashlib.sha256(DATA.read_bytes()).hexdigest()
    raw = pd.read_excel(DATA, sheet_name='E Comm', engine='openpyxl')
    assert raw.CustomerID.is_unique and raw.CustomerID.notna().all()
    assert raw.Churn.notna().all() and raw.Churn.isin([0, 1]).all()
    features = raw.columns.drop(['CustomerID', 'Churn']).tolist()
    # Exact matches on all predictors stay together, even if their labels differ.
    # Grouping does not delete rows and does not detect near-duplicate customers.
    groups = raw[features].groupby(features, dropna=False, sort=False).ngroup()
    X = prepare_inputs(raw, features); y = raw.Churn.astype(int)
    # Always take the first seeded fold as test, not whichever split scores best.
    train_idx, test_idx = group_folds(X, y, groups, 5, SEED)[0]
    Xtr, ytr, gtr = X.iloc[train_idx], y.iloc[train_idx], groups.iloc[train_idx]
    Xte, yte = X.iloc[test_idx], y.iloc[test_idx]
    split_path = PROJECT / 'results/first_model/split_assignments.csv'
    if split_path.exists():
        saved_split = pd.read_csv(split_path)
        assert np.array_equal(saved_split.partition.eq('train').to_numpy(), np.isin(np.arange(len(raw)), train_idx))
    audit = audit_data(raw)
    variants = candidates(features)
    outer = group_folds(Xtr, ytr, gtr, 5, SEED + 1)
    metric_rows, tuning_rows, oof_rows, selections = [], [], [], []
    fold_models = {}
    start = time.perf_counter()
    # Save the search specification BEFORE any new scores are examined.
    spec = {'course_methods': ['decision_tree', 'random_forest', 'k_means'],
            'segmentation': 'K-means describes behavior; it is not a competing churn classifier.',
            'family_selection': 'Highest mean outer F1 among course-covered classifiers; exact ties broken by average precision then family name.',
            'candidate_selection': 'Highest pooled inner OOF F1 at a threshold in the declared grid; AP breaks candidate ties.',
            'thresholds': THRESHOLDS.tolist(), 'families': {k: [s for s, _ in v] for k, v in variants.items()},
            'features': features, 'source_sha256': source_hash, 'seed': SEED}
    json_write(OUT / 'search_specification.json', spec)
    # 2. Outer folds evaluate choices made exclusively inside their training rows.
    # The historical test rows are not involved in these tuning/comparison loops.
    for fold, (fit, val) in enumerate(outer, 1):
        for family, family_variants in variants.items():
            chosen, trials = select_inside_training(Xtr.iloc[fit], ytr.iloc[fit], gtr.iloc[fit],
                                                    family_variants, SEED + 100 + fold)
            model = clone(chosen['template']).fit(Xtr.iloc[fit], ytr.iloc[fit])
            threshold = chosen['record']['threshold']
            p = model.predict_proba(Xtr.iloc[val])[:, 1]
            metrics = evaluate(ytr.iloc[val], p, threshold)
            metric_rows.append({'fold': fold, 'model': family, 'threshold': threshold, **metrics})
            for row in trials: tuning_rows.append({'outer_fold': fold, 'family': family, **row})
            selections.append({'fold': fold, 'family': family, **chosen['record']})
            fold_models[(fold, family)] = {'model': model, 'threshold': threshold}
            oof_rows.extend({'row_index': int(Xtr.index[val[i]]), 'CustomerID': int(raw.loc[Xtr.index[val[i]], 'CustomerID']),
                             'fold': fold, 'model': family, 'actual': int(ytr.iloc[val[i]]),
                             'score': float(p[i]), 'threshold': threshold, 'predicted': int(p[i] >= threshold)}
                            for i in range(len(val)))
            pd.DataFrame(metric_rows).to_csv(OUT / 'nested_cv_fold_metrics.csv', index=False)
            print(f'Fold {fold}/5 {family}: F1={metrics["f1"]:.3f}, AP={metrics["average_precision"]:.3f}, cutoff={threshold:.3f}', flush=True)
        # One fixed original tree and a majority baseline on the identical folds.
        fixed = make_model(features).fit(Xtr.iloc[fit], ytr.iloc[fit])
        for name, p, threshold in [('original_tree', fixed.predict_proba(Xtr.iloc[val])[:, 1], .5),
                                    ('majority_baseline', np.full(len(val), float(ytr.iloc[fit].mean())), 1.)]:
            metric_rows.append({'fold': fold, 'model': name, 'threshold': threshold, **evaluate(ytr.iloc[val], p, threshold)})

    metric_names = list(evaluate([0, 1], [.1, .9], .5))
    metrics = pd.DataFrame(metric_rows)
    summary = metrics.groupby('model')[metric_names].agg(['mean', 'std'])
    summary.columns = ['_'.join(c) for c in summary.columns]
    summary = summary.sort_values(['f1_mean', 'average_precision_mean'], ascending=False)
    # Only the two eligible families can win; fixed baselines provide context.
    winner = summary.loc[list(variants)].reset_index().sort_values(
        ['f1_mean', 'average_precision_mean', 'model'], ascending=[False, False, True]).iloc[0]['model']
    summary.to_csv(OUT / 'nested_cv_summary.csv')
    metrics.to_csv(OUT / 'nested_cv_fold_metrics.csv', index=False)
    pd.DataFrame(tuning_rows).to_csv(OUT / 'inner_search_results.csv', index=False)
    json_write(OUT / 'outer_selection_log.json', selections)
    oof = pd.DataFrame(oof_rows)
    oof.to_csv(LOCAL / 'oof_predictions.csv', index=False)
    joblib.dump(fold_models, LOCAL / 'outer_models.joblib', compress=3)
    # Freeze the winner before opening historical test outcomes for scoring.
    # 3. Repeat inner selection on all training rows, then fit once on those rows.
    print(f'Selected family from training-validation: {winner}', flush=True)
    chosen, trials = select_inside_training(Xtr, ytr, gtr, variants[winner], SEED + 200)
    final = clone(chosen['template']).fit(Xtr, ytr)
    threshold = chosen['record']['threshold']
    frozen = {'family': winner, 'features': features, 'settings': chosen['record']['settings'],
              'threshold': threshold, 'fit_rows': len(Xtr), 'source_sha256': source_hash,
              'selection': spec['family_selection'], 'selected_at_utc': datetime.now(timezone.utc).isoformat()}
    json_write(OUT / 'frozen_model_choice.json', frozen)
    chosen['curve'].to_csv(OUT / 'final_inner_threshold_curve.csv', index=False)
    pd.DataFrame(trials).to_csv(OUT / 'final_inner_search.csv', index=False)
    pd.DataFrame({'CustomerID': raw.iloc[train_idx].CustomerID, 'actual': ytr,
                  'score': chosen['oof_probability']}).to_csv(LOCAL / 'final_inner_oof.csv', index=False)
    bundle = {'pipeline': final, 'threshold': threshold, 'features': features,
              'categorical': CATEGORICAL, 'metadata': frozen, 'sklearn_version': sklearn.__version__}
    joblib.dump(bundle, OUT / 'final_model.joblib', compress=3)
    # Save preprocessing together with the classifier, then check reload consistency.
    restored = joblib.load(OUT / 'final_model.joblib')
    assert np.allclose(final.predict_proba(Xte), restored['pipeline'].predict_proba(Xte))

    # 4. Explain the chosen procedure and evaluate the frozen historical-test model.
    # This test was viewed in earlier stages; it is not a fresh external evaluation.
    review = permutation_review(fold_models, Xtr, ytr, outer, winner)
    winner_oof = oof[oof.model == winner].sort_values('row_index')
    ptest = final.predict_proba(Xte)[:, 1]
    historical = save_final_diagnostics(yte, ptest, threshold, winner_oof.actual, winner_oof.score,
                                       chosen['curve'], review, summary, groups.iloc[test_idx])
    test_rows = pd.DataFrame({'CustomerID': raw.iloc[test_idx].CustomerID, 'profile_group': groups.iloc[test_idx],
                             'actual': yte, 'score': ptest, 'predicted': (ptest >= threshold).astype(int)})
    test_rows.to_csv(LOCAL / 'test_predictions.csv', index=False)
    # Connect the classifier with the PREVIOUS behavior clusters; clusters are not inputs.
    cluster_path = PROJECT / 'results/extended/cluster_assignments.csv'
    if cluster_path.exists():
        by_cluster = test_rows.merge(pd.read_csv(cluster_path)[['CustomerID', 'cluster']], on='CustomerID', validate='one_to_one')
        rows = []
        for c, part in by_cluster.groupby('cluster'):
            rows.append({'cluster': int(c), 'records': len(part), 'positives': int(part.actual.sum()),
                         **evaluate(part.actual, part.score, threshold)})
        pd.DataFrame(rows).to_csv(OUT / 'historical_test_cluster_metrics.csv', index=False)
    # Compare records with/without missing inputs to look for uneven performance.
    missing = raw.iloc[test_idx][features].isna().any(axis=1).to_numpy()
    rows = []
    for value in [False, True]:
        mask = missing == value
        rows.append({'any_input_missing': value, 'records': int(mask.sum()),
                     **evaluate(yte.iloc[np.flatnonzero(mask)], ptest[mask], threshold)})
    pd.DataFrame(rows).to_csv(OUT / 'historical_test_missingness_metrics.csv', index=False)
    # Training-fit scores help reveal overfitting; they are not generalization scores.
    train_scores = evaluate(ytr, final.predict_proba(Xtr)[:, 1], threshold)
    json_write(OUT / 'run_metadata.json', {'analysis_version_date': '2026-12-02',
        'course_methods': ['decision_tree', 'random_forest', 'k_means'],
        'run_timestamp_utc': datetime.now(timezone.utc).isoformat(), 'source_sha256': source_hash,
        'audit': audit, 'train_rows': len(train_idx), 'historical_test_rows': len(test_idx),
        'profile_groups': int(groups.nunique()), 'outer_folds': 5, 'inner_folds': 3,
        'winner': frozen, 'historical_test': historical, 'training_fit_metrics': train_scores,
        'elapsed_seconds': time.perf_counter() - start,
        'versions': {'python': platform.python_version(), 'numpy': np.__version__, 'pandas': pd.__version__,
                     'sklearn': sklearn.__version__, 'matplotlib': matplotlib.__version__, 'joblib': joblib.__version__},
        'limitations': ['Historical test already viewed in earlier stages.',
                       'Best among tested candidates under F1; not best possible model.',
                       'Outer scores compare procedures; selecting the winning family can add selection optimism.',
                       'Exact matches grouped; near-duplicates and provenance remain unresolved.',
                       'Churn=1 is the provisional positive-label interpretation; future timing unknown.',
                       'No probability calibrator fitted; scores are not verified individual risks.']})
    assert hashlib.sha256(DATA.read_bytes()).hexdigest() == source_hash
    print('Final frozen choice:', frozen, flush=True)
    print('Historical-test metrics:', historical, flush=True)
    return frozen


if __name__ == '__main__':
    # Avoid excessive BLAS/OpenMP threads on a small dataset.
    with threadpool_limits(limits=2):
        run()
