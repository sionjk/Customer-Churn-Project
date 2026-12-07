"""Compare tuned full/reduced trees and describe customers with k-means.

Run: python extended_analysis.py
Read EXTENDED_GUIDE.md for a plain-language walkthrough. The original workbook
and first_model results are preserved. Only results/extended/ is refreshed.

This script has two separate jobs: compare full/reduced decision trees, and
describe behavior groups with k-means. Clusters are not predictor inputs to
the trees or the final forest. X means predictors; y means the churn label.
run() loads the data and calls run_trees() followed by run_clusters().
"""
import hashlib
import json
import platform
from datetime import datetime, timezone

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.cluster import KMeans
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (confusion_matrix, ConfusionMatrixDisplay,
                             silhouette_score, adjusted_rand_score)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import export_text, plot_tree

from first_model import DATA, PROJECT, SEED, CATEGORICAL, make_model, scores

OUT = PROJECT / 'results/extended'
# A small, fixed grid, chosen before looking at this experiment's results.
GRID = {'tree__max_depth': [3, 4, 6, 8],
        'tree__min_samples_leaf': [10, 20, 40],
        'tree__class_weight': [None, 'balanced']}
# A practical screening rule, not a statistical significance cutoff.
MIN_IMPORTANCE = 0.003
# Lifecycle and shopping behavior, selected before examining clusters or churn.
CLUSTER_FEATURES = ['Tenure', 'HourSpendOnApp', 'OrderAmountHikeFromlastYear',
                    'CouponUsed', 'OrderCount', 'DaySinceLastOrder', 'CashbackAmount']


def save_csv(frame, name, index=False):
    """Save a table under results/extended/, optionally preserving row labels."""
    frame.to_csv(OUT / name, index=index)


def group_folds(X, y, groups, count, seed):
    """Return repeatable (fit, validation) row-position pairs for all folds.

    X/y contain aligned predictors/outcomes; groups identifies exact matching
    predictor profiles. Keep each group on one side while approximately
    balancing churn proportions. count is the number of folds, and seed makes
    the shuffle reproducible. All competing models can reuse these same pairs.
    """
    folds = list(StratifiedGroupKFold(n_splits=count, shuffle=True,
                                    random_state=seed).split(X, y, groups))
    for fit, val in folds:
        # Fail early if profiles cross partitions or either outcome is absent.
        assert set(groups.iloc[fit]).isdisjoint(groups.iloc[val])
        assert set(y.iloc[fit]) == set(y.iloc[val]) == {0, 1}
    return folds


def tune(X, y, folds):
    """Return a fitted grid search for the supplied features and training rows.

    Try the preset depth, leaf-size, and class-weight combinations on folds.
    Choose the highest mean validation F1, then refit on all supplied X/y.
    Each fold fits its own preprocessing; the caller controls which rows may
    participate. best_estimator_ holds the selected fitted pipeline.
    """
    search = GridSearchCV(make_model(X.columns), GRID, scoring='f1', cv=folds,
                          refit=True, n_jobs=1, error_score='raise')
    search.fit(X, y)
    return search


def rank_features(X, y, folds, settings):
    """Return retained columns, an importance summary, and per-fold details.

    Fit the given tree settings on each training fold. On its validation fold,
    shuffle each original column five times and measure the F1 decrease.
    Shuffling before encoding treats all levels/missing flags as one input.
    The screening rule suggests a reduced tree to evaluate; low importance
    does not establish that a variable is universally useless or noncausal.
    """
    rows = []
    for fold, (fit, val) in enumerate(folds, 1):
        model = make_model(X.columns).set_params(**settings).fit(X.iloc[fit], y.iloc[fit])
        importance = permutation_importance(model, X.iloc[val], y.iloc[val],
                                             scoring='f1', n_repeats=5,
                                             random_state=SEED + fold, n_jobs=1)
        for feature, drops in zip(X.columns, importance.importances):
            rows.append({'fold': fold, 'feature': feature,
                         'f1_drop': float(drops.mean())})
    detail = pd.DataFrame(rows)
    summary = detail.groupby('feature').f1_drop.agg(['mean', 'std'])
    summary['positive_folds'] = detail.assign(positive=detail.f1_drop > 0).groupby('feature').positive.sum()
    summary = summary.sort_values('mean', ascending=False)
    # Keep repeatable, nontrivial signals; retain at least two for a useful tree.
    keep = summary.index[(summary['mean'] >= MIN_IMPORTANCE) &
                         (summary.positive_folds >= 2)].tolist()
    if len(keep) < 2:
        keep = summary.head(2).index.tolist()
    # Restore original order for deterministic one-hot/tree tie handling.
    keep = [c for c in X.columns if c in keep]
    return keep, summary, detail


def fit_choices(X, y, groups, seed):
    """All tuning AND reduction happen within the caller's training data.

    Inner scores are used for selection, so they are optimistic diagnostics.
    The separate outer folds evaluate this complete selection procedure.
    X/y/groups must contain only the current training portion. Return fitted
    full and reduced grid searches, retained columns, and ranking summaries.
    """
    inner = group_folds(X, y, groups, 3, seed)
    full = tune(X, y, inner)
    keep, rank, detail = rank_features(X, y, inner, full.best_params_)
    # Removing predictors changes the learning problem, so tune the smaller tree too.
    reduced = tune(X[keep], y, inner)
    return full, reduced, keep, rank, detail


def grid_table(search):
    """Extract a compact, ranked settings/F1 table from a fitted GridSearchCV."""
    result = pd.DataFrame(search.cv_results_)
    cols = ['param_tree__max_depth', 'param_tree__min_samples_leaf',
            'param_tree__class_weight', 'mean_test_score', 'std_test_score', 'rank_test_score']
    return result[cols].sort_values('rank_test_score')


def run_trees(X, y, groups, train_idx, test_idx, raw):
    """Compare baseline, full, and reduced trees using the supplied fixed split.

    X/y/groups are aligned predictor, outcome, and profile-group data; train_idx
    and test_idx are positional indices into them. raw supplies customer IDs.
    Five outer folds evaluate tuning/reduction done inside their training rows.
    Save comparisons, feature diagnostics, rules, and diagrams; return a result
    dictionary for metadata. Historical test scores do not choose the tree.
    The recommendation applies to this tree experiment, not the final forest.
    """
    Xtr, ytr, gtr = X.iloc[train_idx], y.iloc[train_idx], groups.iloc[train_idx]
    Xte, yte = X.iloc[test_idx], y.iloc[test_idx]
    outer = group_folds(Xtr, ytr, gtr, 5, SEED + 1)
    metrics, selections, diagnostics, predictions = [], [], [], []
    oof = pd.DataFrame(index=Xtr.index)
    oof['CustomerID'] = raw.loc[Xtr.index, 'CustomerID']
    oof['actual'] = ytr
    # 1. Every outer validation fold stays outside tuning and feature selection.
    for fold, (fit, val) in enumerate(outer, 1):
        fx, fy, fg = Xtr.iloc[fit], ytr.iloc[fit], gtr.iloc[fit]
        vx, vy = Xtr.iloc[val], ytr.iloc[val]
        full, reduced, keep, _, _ = fit_choices(fx, fy, fg, SEED + 100 + fold)
        fixed = make_model(X.columns).fit(fx, fy)
        dummy = DummyClassifier(strategy='most_frequent').fit(fx, fy)
        # Compare all methods on identical validation customers for a fair comparison.
        # The majority baseline shows what happens when every prediction is non-churn.
        for name, model, cols in [('original_tree', fixed, list(X.columns)),
                                  ('tuned_full', full.best_estimator_, list(X.columns)),
                                  ('tuned_reduced', reduced.best_estimator_, keep),
                                  ('majority_baseline', dummy, list(X.columns))]:
            pred = model.predict(vx[cols])
            oof.loc[vx.index, name] = pred
            metrics.append({'fold': fold, 'model': name, 'features': len(cols),
                            **scores(vy, pred)})
        selections.append({'fold': fold, 'selected_features': keep,
                           'full_settings': full.best_params_, 'reduced_settings': reduced.best_params_})

        # Outer validation provides a separate descriptive feature review.
        # These diagnostics do NOT decide which features enter this fold's model.
        imp = permutation_importance(full.best_estimator_, vx, vy, scoring='f1',
                                     n_repeats=10, random_state=SEED + fold, n_jobs=1)
        full_f1 = scores(vy, full.predict(vx))['f1']
        for j, feature in enumerate(X.columns):
            # Shuffling tests reliance; refitting without a column tests substitution
            # by the remaining inputs. These descriptive results do not retune the tree.
            remaining = X.columns.drop(feature)
            without = make_model(remaining).set_params(**full.best_params_).fit(fx[remaining], fy)
            change = scores(vy, without.predict(vx[remaining]))['f1'] - full_f1
            diagnostics.append({'fold': fold, 'feature': feature,
                                'permutation_f1_drop': float(imp.importances[j].mean()),
                                'removal_f1_change': change,
                                'selected_in_reduced': feature in keep})
        print(f'Completed nested tree fold {fold}/5; reduced uses {len(keep)} features.', flush=True)

    cv = pd.DataFrame(metrics)
    metric_names = list(scores([0, 1], [0, 1]))
    summary = cv.groupby('model')[metric_names].agg(['mean', 'std'])
    summary.columns = ['_'.join(c) for c in summary.columns]
    f1_pairs = cv.pivot(index='fold', columns='model', values='f1')
    delta = f1_pairs.tuned_reduced - f1_pairs.tuned_full
    # Positive paired differences favor the reduced tree on the same outer folds.
    recall_delta = summary.loc['tuned_reduced', 'recall_mean'] - summary.loc['tuned_full', 'recall_mean']
    # Predetermined practical tolerances, not equivalence/significance tests.
    recommend_reduced = bool(delta.mean() >= -0.01 and recall_delta >= -0.03)
    recommendation = 'tuned_reduced' if recommend_reduced else 'tuned_full'
    # 2. Fit both final tree alternatives using the full training partition only.
    print('Final tuning/feature selection on the training partition only...', flush=True)
    full, reduced, keep, final_rank, rank_detail = fit_choices(Xtr, ytr, gtr, SEED + 200)

    detail = pd.DataFrame(diagnostics)
    review = detail.groupby('feature').agg(
        permutation_mean=('permutation_f1_drop', 'mean'),
        permutation_sd=('permutation_f1_drop', 'std'),
        removal_change_mean=('removal_f1_change', 'mean'),
        removal_change_sd=('removal_f1_change', 'std'),
        selected_outer_folds=('selected_in_reduced', 'sum'))
    review['positive_permutation_folds'] = detail.assign(positive=detail.permutation_f1_drop > 0).groupby('feature').positive.sum()
    review['kept_in_final_reduced'] = review.index.isin(keep)
    review = review.sort_values('permutation_mean', ascending=False)
    save_csv(cv, 'nested_cv_fold_metrics.csv')
    save_csv(summary, 'nested_cv_summary.csv', True)
    save_csv(pd.DataFrame({'fold': delta.index, 'reduced_minus_full_f1': delta.values}), 'paired_f1_changes.csv')
    save_csv(detail, 'feature_review_folds.csv')
    save_csv(review, 'feature_review.csv', True)
    save_csv(final_rank, 'final_selection_ranking.csv', True)
    save_csv(rank_detail, 'final_selection_folds.csv')
    save_csv(grid_table(full), 'full_tuning.csv')
    save_csv(grid_table(reduced), 'reduced_tuning.csv')
    save_csv(oof, 'oof_predictions.csv')
    (OUT / 'outer_selection_log.json').write_text(json.dumps(selections, indent=2))

    # This historical test set was already seen during the baseline project.
    # Evaluate both frozen final choices for context, never to choose between them.
    # 3. Export test diagnostics and tree explanations after the recommendation.
    models = {'original_tree': make_model(X.columns).fit(Xtr, ytr),
              'tuned_full': full.best_estimator_, 'tuned_reduced': reduced.best_estimator_,
              'majority_baseline': DummyClassifier(strategy='most_frequent').fit(Xtr, ytr)}
    test_rows, complexity = [], []
    for name, model in models.items():
        cols = keep if name == 'tuned_reduced' else list(X.columns)
        pred = model.predict(Xte[cols])
        test_rows.append({'model': name, **scores(yte, pred)})
        predictions.extend({'CustomerID': int(raw.iloc[test_idx[i]].CustomerID),
                            'model': name, 'actual': int(yte.iloc[i]), 'predicted': int(p)}
                           for i, p in enumerate(pred))
        if name == 'majority_baseline':
            continue
        tree = model.named_steps['tree']
        complexity.append({'model': name, 'input_features': len(cols), 'depth': tree.get_depth(),
                           'leaves': tree.get_n_leaves(), 'nodes': tree.tree_.node_count})
        names = model.named_steps['prepare'].get_feature_names_out().tolist()
        (OUT / f'{name}_rules.txt').write_text(export_text(tree, feature_names=names, max_depth=20), encoding='utf-8')
        # Full rules are in text. The figure is explicitly an excerpt for readability.
        fig, ax = plt.subplots(figsize=(22, 10))
        plot_tree(tree, max_depth=3, feature_names=[s.split('__', 1)[-1] for s in names],
                  class_names=['0', '1'], filled=True, rounded=True, impurity=False, fontsize=9, ax=ax)
        ax.set_title(f'{name}: first four levels only (deeper branches omitted)\nNode values reflect class weights; see rules.txt for complete rules')
        fig.tight_layout()
        fig.savefig(OUT / f'{name}_tree_excerpt.png', dpi=150)
        plt.close(fig)
        matrix = confusion_matrix(yte, pred, labels=[0, 1])
        save_csv(pd.DataFrame(matrix, index=['actual_0', 'actual_1'], columns=['predicted_0', 'predicted_1']), f'{name}_confusion_matrix.csv', True)
        fig, ax = plt.subplots(figsize=(6, 5))
        ConfusionMatrixDisplay(matrix).plot(ax=ax, cmap='Blues', colorbar=False)
        ax.set_title(f'{name}\nPreviously used test partition')
        fig.tight_layout()
        fig.savefig(OUT / f'{name}_confusion_matrix.png', dpi=160)
        plt.close(fig)
    test = pd.DataFrame(test_rows).set_index('model')
    save_csv(test, 'historical_test_metrics.csv', True)
    save_csv(pd.DataFrame(predictions), 'test_predictions.csv')
    save_csv(pd.DataFrame(complexity), 'tree_complexity.csv')
    previous_path = PROJECT / 'results/first_model/test_metrics.csv'
    if previous_path.exists():
        previous = pd.read_csv(previous_path, index_col=0)
        assert np.allclose(test.loc['original_tree', metric_names], previous.loc['decision_tree', metric_names])

    fig, ax = plt.subplots(figsize=(10, 5))
    display_order = ['majority_baseline', 'original_tree', 'tuned_full', 'tuned_reduced']
    ax.bar(display_order, summary.loc[display_order, 'f1_mean'],
           yerr=summary.loc[display_order, 'f1_std'], capsize=4, color=['#999999', '#7b9ec2', '#22679a', '#31875b'])
    ax.set(ylim=(0, 1), ylabel='Outer-validation F1', title='Tree comparison: nested group validation\nError bars are fold SD, not confidence intervals')
    fig.tight_layout()
    fig.savefig(OUT / 'model_comparison.png', dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 8))
    view = review.sort_values('permutation_mean')
    ax.barh(view.index, view.permutation_mean, xerr=view.permutation_sd, capsize=3,
            color=['#31875b' if k else '#89939e' for k in view.kept_in_final_reduced])
    ax.axvline(0, color='black', linewidth=0.6)
    ax.set(xlabel='F1 decrease after shuffling an original feature',
           title='Tuned full-tree importance on outer validation folds\nGreen: kept in final reduced model; bars: fold SD')
    fig.tight_layout()
    fig.savefig(OUT / 'feature_importance.png', dpi=180)
    plt.close(fig)
    return {'recommended_model': recommendation, 'selected_features': keep,
            'dropped_features': [c for c in X.columns if c not in keep],
            'full_settings': full.best_params_, 'reduced_settings': reduced.best_params_,
            'paired_reduced_minus_full_f1_mean': float(delta.mean()),
            'paired_reduced_minus_full_f1_sd': float(delta.std()),
            'reduced_minus_full_recall_mean': float(recall_delta),
            'recommendation_rule': 'Reduced if outer mean F1 is within 0.01 and recall within 0.03 of full; pragmatic, not an equivalence test.',
            'selection_rule': 'Inner mean permutation F1 drop >=0.003, positive in >=2 of 3 folds; minimum two features.',
            'nested_cv_summary': summary.reset_index().to_dict(orient='records'),
            'historical_test_metrics': test.reset_index().to_dict(orient='records')}


def run_clusters(raw, train_idx, test_idx):
    """Group customers by numeric behavior and return a segmentation summary.

    raw is the original customer table; train_idx/test_idx specify the same
    split used for the trees. Fit imputation, scaling, and k-means on training
    behavior only. Compare k=2..8, assign test customers to the fitted centers,
    then describe churn rates within groups. Save selection scores, profiles,
    assignments, and figures. Churn does not choose features, centers, or k.
    """
    train = raw.iloc[train_idx]
    # 1. Fill missing values with training medians and standardize numeric scales.
    # K-means uses distances: without scaling, large-unit fields could dominate.
    prep = Pipeline([('impute', SimpleImputer(strategy='median')),
                     ('scale', StandardScaler())])
    Z = prep.fit_transform(train[CLUSTER_FEATURES])
    # Reuse training medians/means/scales on test customers; do not fit again.
    Ztest = prep.transform(raw.iloc[test_idx][CLUSTER_FEATURES])
    rows, candidates = [], {}
    for k in range(2, 9):
        # n_init tries 20 starting arrangements and keeps the lowest-inertia result.
        # Inertia measures within-group distances; silhouette measures separation
        # relative to within-group similarity. Higher silhouette is preferable.
        model = KMeans(n_clusters=k, n_init=20, random_state=SEED).fit(Z)
        sizes = np.bincount(model.labels_, minlength=k)
        rows.append({'k': k, 'inertia': model.inertia_,
                     'silhouette': silhouette_score(Z, model.labels_, sample_size=min(2000, len(Z)), random_state=SEED),
                     'smallest_cluster_fraction': sizes.min() / len(Z)})
        candidates[k] = model
    choices = pd.DataFrame(rows)
    # Avoid interpreting a tiny isolated group as a broad customer segment.
    eligible = choices[choices.smallest_cluster_fraction >= 0.05]
    if eligible.empty:
        eligible = choices
    best_k = int(eligible.sort_values(['silhouette', 'k'], ascending=[False, True]).iloc[0].k)
    best = candidates[best_k]
    # Stability across initializations is not evidence of external validity.
    stability = []
    for seed in [11, 22, 33, 44, 55]:
        # Adjusted Rand index compares group membership despite arbitrary label IDs.
        # An ARI of 1 means identical grouping, even if cluster numbers are swapped.
        labels = KMeans(n_clusters=best_k, n_init=20, random_state=seed).fit_predict(Z)
        stability.append({'seed': seed, 'adjusted_rand_vs_seed42': adjusted_rand_score(best.labels_, labels)})
    # 2. Assign each customer; test rows go to the nearest training-fitted center.
    assignments = pd.DataFrame({'CustomerID': raw.CustomerID, 'partition': 'train',
                                'cluster': -1, 'Churn': raw.Churn.astype(int)})
    assignments.loc[train_idx, 'cluster'] = best.labels_
    assignments.loc[test_idx, 'cluster'] = best.predict(Ztest)
    assignments.loc[test_idx, 'partition'] = 'historical_test'
    assert (assignments.cluster >= 0).all()
    # Only now attach outcomes to describe, not select, the behavior clusters.
    # 3. Churn differences describe these groups; they do not prove why churn occurs.
    rates = assignments.groupby(['partition', 'cluster']).agg(
        records=('Churn', 'size'), positive_labels=('Churn', 'sum'), churn_rate=('Churn', 'mean')).reset_index()
    profiles = train[CLUSTER_FEATURES].copy()
    # Report observed values in original units for interpretation. The center
    # heatmap instead uses standardized, imputed values used during fitting.
    profiles['cluster'] = best.labels_
    medians = profiles.groupby('cluster').median()  # Observed values, missing skipped.
    observed = profiles.groupby('cluster').count()
    means = profiles.groupby('cluster').mean()
    centers = pd.DataFrame(best.cluster_centers_, columns=CLUSTER_FEATURES)
    centers.index.name = 'cluster'
    save_csv(choices, 'kmeans_k_selection.csv')
    save_csv(pd.DataFrame(stability), 'kmeans_seed_stability.csv')
    save_csv(rates, 'cluster_churn_rates.csv')
    save_csv(medians, 'cluster_training_medians.csv', True)
    save_csv(means, 'cluster_training_means.csv', True)
    save_csv(observed, 'cluster_observed_counts.csv', True)
    save_csv(centers, 'cluster_standardized_centers.csv', True)
    save_csv(assignments, 'cluster_assignments.csv')

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(choices.k, choices.inertia, marker='o')
    axes[0].set(xlabel='k', ylabel='Within-cluster sum of squares', title='Training inertia')
    axes[1].plot(choices.k, choices.silhouette, marker='o')
    axes[1].axvline(best_k, color='#31875b', linestyle='--', label=f'Selected k = {best_k}')
    axes[1].set(xlabel='k', ylabel='Silhouette (sample of 2,000)', title='Training separation')
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(OUT / 'kmeans_k_selection.png', dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(11, max(3.5, best_k * .8)))
    lim = max(1, float(np.abs(centers.to_numpy()).max()))
    im = ax.imshow(centers, cmap='RdBu_r', vmin=-lim, vmax=lim, aspect='auto')
    ax.set_xticks(range(len(CLUSTER_FEATURES)), CLUSTER_FEATURES, rotation=30, ha='right')
    ax.set_yticks(range(best_k), [f'Cluster {i}' for i in range(best_k)])
    for i in range(best_k):
        for j in range(len(CLUSTER_FEATURES)):
            ax.text(j, i, f'{centers.iloc[i, j]:.2f}', ha='center', va='center', fontsize=9,
                    color='white' if abs(centers.iloc[i, j]) > .65 * lim else 'black')
    ax.set_title('Behavior profiles: standardized training cluster centers')
    fig.colorbar(im, ax=ax, label='Standardized mean (z)')
    fig.tight_layout()
    fig.savefig(OUT / 'cluster_profiles.png', dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 5))
    for offset, partition, color in [(-.18, 'train', '#22679a'), (.18, 'historical_test', '#b37d2c')]:
        sub = rates[rates.partition == partition].set_index('cluster').reindex(range(best_k))
        ax.bar(np.arange(best_k) + offset, sub.churn_rate, width=.36, label=partition, color=color)
        for c, row in sub.iterrows():
            if pd.notna(row.records):
                ax.text(c + offset, row.churn_rate + .01,
                        f'{int(row.positive_labels)}/{int(row.records)}', ha='center', fontsize=9)
    ax.set_xticks(range(best_k), [f'Cluster {i}' for i in range(best_k)])
    ax.set(ylabel='Recorded Churn=1 fraction', title='Churn described after clustering\nLabels show positive records / total records', ylim=(0, min(1, rates.churn_rate.max() + .15)))
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / 'cluster_churn_rates.png', dpi=180)
    plt.close(fig)
    print(f'K-means selected k={best_k}, silhouette={choices.set_index("k").loc[best_k, "silhouette"]:.4f}', flush=True)
    return {'features': CLUSTER_FEATURES, 'selected_k': best_k,
            'silhouette': float(choices.set_index('k').loc[best_k, 'silhouette']),
            'minimum_seed_ari': float(min(s['adjusted_rand_vs_seed42'] for s in stability)),
            'k_rule': 'Maximum training silhouette among k=2..8 with all training clusters >=5%, smaller k breaks ties; if none eligible, maximize silhouette.',
            'rates': rates.to_dict(orient='records')}


def run():
    """Load the workbook, reproduce the split, and run both analyses.

    Save generated outputs under results/extended/ and return their metadata.
    Customer IDs and row-level predictions/assignments are local audit files
    excluded from the shareable ZIP and Git. Source data is left unchanged.
    """
    OUT.mkdir(parents=True, exist_ok=True)
    if not DATA.exists():
        raise FileNotFoundError(f'Place E Commerce Dataset.xlsx in {DATA.parent}; see data/raw/README.md')
    source_hash = hashlib.sha256(DATA.read_bytes()).hexdigest()
    raw = pd.read_excel(DATA, sheet_name='E Comm', engine='openpyxl')
    assert raw.CustomerID.notna().all() and raw.CustomerID.is_unique
    assert raw.Churn.notna().all() and raw.Churn.isin([0, 1]).all()
    X = raw.drop(columns=['CustomerID', 'Churn']).copy()
    # IDs identify customers; using the outcome as a predictor would leak the answer.
    y = raw.Churn.astype(int)
    # Keep original full-profile groups even when the reduced model omits columns.
    groups = X.groupby(list(X.columns), dropna=False, sort=False).ngroup()
    for column in CATEGORICAL:
        X[column] = X[column].astype('string').astype(object)
        X[column] = X[column].where(pd.notna(X[column]), np.nan)
    train_idx, test_idx = group_folds(X, y, groups, 5, SEED)[0]
    # Keep the first seeded split, matching earlier stages; never pick by test scores.
    assignment = pd.DataFrame({'CustomerID': raw.CustomerID, 'profile_group': groups, 'partition': 'train'})
    assignment.loc[test_idx, 'partition'] = 'test'
    saved_split = PROJECT / 'results/first_model/split_assignments.csv'
    if saved_split.exists():
        pd.testing.assert_frame_equal(assignment, pd.read_csv(saved_split)[assignment.columns])
    save_csv(assignment, 'split_assignments.csv')
    print(f'Using original split: {len(train_idx)} train / {len(test_idx)} historical test.', flush=True)
    trees = run_trees(X, y, groups, train_idx, test_idx, raw)
    # Share the split for comparability, but fit the clustering workflow separately.
    clusters = run_clusters(raw, train_idx, test_idx)
    metadata = {'analysis_version_date': '2026-12-01',
                'run_timestamp_utc': datetime.now(timezone.utc).isoformat(),
                'source_sha256': source_hash,
                'rows': len(raw), 'train_rows': len(train_idx), 'test_rows': len(test_idx),
                'profile_groups': int(groups.nunique()), 'seed': SEED,
                'grid': GRID, 'outer_folds': 5, 'inner_folds': 3,
                'python': platform.python_version(), 'numpy': np.__version__,
                'pandas': pd.__version__, 'sklearn': sklearn.__version__, 'matplotlib': matplotlib.__version__,
                'test_status': 'Reused historical baseline test; not a new untouched evaluation. Choices use training-validation only.',
                'trees': trees, 'clustering': clusters}
    (OUT / 'run_metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    # Confirm that none of the analysis steps changed the original workbook bytes.
    assert hashlib.sha256(DATA.read_bytes()).hexdigest() == source_hash
    print('\nRecommended from nested CV:', trees['recommended_model'])
    print('Final reduced features:', trees['selected_features'])
    print('Results saved to', OUT)
    return metadata


if __name__ == '__main__':
    run()
