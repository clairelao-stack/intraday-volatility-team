"""Fit real classification companions and attach probabilities to P5 regression rows."""
import argparse
import hashlib
from itertools import product
import json
import os
from pathlib import Path
import warnings

for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                 'VECLIB_MAXIMUM_THREADS', 'INTRADAY_N_JOBS'):
    os.environ.setdefault(variable, '2')

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
import p3_linear as linear
import p4_tree as tree
import p5_validation_evaluation as p5

ROOT = Path(__file__).resolve().parent
CS = [0.01, 0.1, 1, 10]
IDENTITY = ['model', 'fold', 'split', *linear.KEY]


def threshold_context(train):
    """Fit event cutoffs using training targets only, once per training fold."""
    rv = train.y_log.map(p5.volatility)
    asset_values = {asset: p5.quantile(rv.loc[group.index].tolist(), .9)
                    for asset, group in train.groupby('asset')}
    pooled = p5.quantile(rv.tolist(), .9)
    return rv, asset_values, pooled


def thresholds(train, data, context=None):
    """Match P5's asset-training quantile and unseen-asset pooled fallback exactly."""
    _, asset_values, pooled = context if context is not None else threshold_context(train)
    return data.asset.map(asset_values).fillna(pooled).to_numpy()


def labels(train, data, context=None):
    rv = context[0] if context is not None and data is train else data.y_log.map(p5.volatility)
    return (rv.to_numpy() > thresholds(train, data, context)).astype(int)


def candidates(family):
    if family == 'xgboost':
        keys = list(tree.PARAM_GRID)
        return [dict(zip(keys, values)) for values in product(*tree.PARAM_GRID.values())]
    return [{'C': c} for c in CS]


def fit_probability(family, params, x, y, evaluation):
    if len(np.unique(y)) == 1:
        return np.full(len(evaluation), float(y[0]))
    if family == 'xgboost':
        model = tree.create_classifier(params)
    else:
        model = LogisticRegression(C=params['C'], solver='liblinear', max_iter=10000, random_state=42)
        # scikit-learn 1.8+ uses l1_ratio. Older versions still require penalty.
        if getattr(model, 'penalty', 'deprecated') == 'deprecated':
            model.set_params(l1_ratio=0 if family == 'ridge' else 1)
        else:
            model.set_params(penalty='l2' if family == 'ridge' else 'l1')
    with warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        model.fit(x, y)
    return model.predict_proba(evaluation)[:, list(model.classes_).index(1)]


def train_probabilities(train, evaluation, features, mode, families, outer_context=None):
    """Share fold preprocessing and labels across classifiers with identical inputs."""
    fixed = linear.fixed_pooled_profile()
    grids = {family: ([tree.FIXED_XGB.copy() if family == 'xgboost' else {'C': 0.1}]
                      if fixed else candidates(family)) for family in families}
    scores = {family: [[] for _ in grid] for family, grid in grids.items()}
    for inner_train, inner_val in ([] if fixed else linear.temporal_cv(train)):
        prep = linear.Preprocessor(features, mode).fit(inner_train)
        x, v = prep.transform(inner_train), prep.transform(inner_val)
        context = threshold_context(inner_train)
        y, truth = labels(inner_train, inner_train, context), labels(inner_train, inner_val, context)
        for family, grid in grids.items():
            for i, params in enumerate(grid):
                probability = fit_probability(family, params, x, y, v)
                scores[family][i].append(log_loss(truth, probability, labels=[0, 1]))
    if not fixed and any(not family_scores[0] for family_scores in scores.values()):
        raise ValueError('No usable inner folds for classification')
    prep = linear.Preprocessor(features, mode).fit(train)
    context = outer_context if outer_context is not None else threshold_context(train)
    y = labels(train, train, context)
    x, v = prep.transform(train), prep.transform(evaluation)
    outputs = {}
    for family, grid in grids.items():
        family_scores = scores[family]
        best = min(range(len(grid)), key=lambda i: np.mean(family_scores[i])) if family_scores[0] else 0
        probability = fit_probability(family, grid[best], x, y, v)
        if not (np.isfinite(probability).all() and ((probability >= 0) & (probability <= 1)).all()):
            raise ValueError('Invalid classifier probabilities')
        outputs[family] = probability, {
            'parameters': json.dumps(grid[best], sort_keys=True),
            'inner_log_loss': float(np.mean(family_scores[best])) if family_scores[best] else None,
            'inner_folds': len(family_scores[best]), 'n_train': len(train),
            'n_validation': len(evaluation), 'train_positives': int(y.sum()),
            'constant_single_class': len(np.unique(y)) == 1}
    return outputs


def train_probability(train, evaluation, features, mode, family):
    return train_probabilities(train, evaluation, features, mode, (family,))[family]


def attach_probabilities(regression, probabilities):
    result = regression.merge(probabilities, on=IDENTITY, how='outer',
                              validate='one_to_one', indicator=True)
    if not result._merge.eq('both').all() or result.p_high.isna().any():
        raise ValueError('Classification and regression keys differ')
    return result.drop(columns='_merge')


def train_files(root, scenario, splits, families=('linear', 'tree'), no_quotes=False,
                *, final_test=False, loaded=None, skip_logistic=False):
    """Keep baseline probabilities and all regressions when skipping logistic fits."""
    if not families or len(set(families)) != len(families) or set(families) - {'linear', 'tree'}:
        raise ValueError('Classification families must be distinct linear or tree models')
    names = ('ridge', 'lasso') if 'linear' in families and not skip_logistic else ()
    if 'tree' in families:
        names += ('xgboost',)
    split_name = 'test' if final_test else 'validation'
    evaluation_role = 'test' if final_test else 'val'
    variant = 'no_quotes' if no_quotes else 'all_features'
    directory = root / scenario / variant
    regressions = {}
    for family in families:
        regression = pd.read_csv(directory / f'predictions_{family}.csv')
        if regression.empty or not regression['split'].eq(split_name).all():
            raise ValueError(f'Classification only permits {split_name} predictions in this mode')
        regression['timestamp'] = pd.to_datetime(regression.timestamp, utc=True)
        regressions[family] = regression
    data, features, _ = loaded if loaded is not None else linear.load_data(root / 'features.csv', root / splits)
    july = pd.Timestamp('2021-07-01', tz=p5.NY)
    if final_test:
        if (any(not regression['fold'].eq('final_test').all() for regression in regressions.values())
                or not data['fold'].eq('final_test').all()
                or set(data['split']) != {'train', 'test'}):
            raise ValueError('Final classification requires only final_test train/test rows')
        start = pd.Timestamp('2021-01-01', tz=p5.NY)
        end = pd.Timestamp('2021-08-01', tz=p5.NY)
        train, test = data.loc[data._role == 'train'], data.loc[data._role == 'test']
        if (train.timestamp.min() < start or train.target_end.max() >= july
                or test.timestamp.min() < july or test.target_end.max() >= end):
            raise ValueError('Final classification requires January–June training and July testing')
    elif (data._role.eq("test").any() or data["fold"].eq("final_test").any()
          or data.target_end.ge(july).any()):
        raise ValueError("Classification development runner requires a split file without test rows")
    features = linear.select_features(features, no_quotes)
    outputs, fitted = {family: [] for family in families}, {family: [] for family in families}
    for (fold, horizon), subset in data.groupby(['fold', 'horizon'], sort=True):
        tr = subset.loc[subset._role == 'train']
        ev = subset.loc[subset._role == evaluation_role]
        loao = linear.is_loao_split(tr, ev, {"fold": fold})
        linear.check_split(tr, ev, int(horizon), loao)
        current_features = features
        if loao:
            subset, current_features = linear.prepare_loao_features(
                subset, features, next(iter(set(ev.asset))), root / 'loao_features')
            tr, ev = subset.loc[subset._role == 'train'], subset.loc[subset._role == evaluation_role]
        if 'linear' in families:
            baseline = ev[linear.KEY].copy()
            baseline['model'], baseline['fold'], baseline['split'] = 'historical_baseline', fold, split_name
            # Empirical prevalence of the exact event used for each evaluation asset.
            context = threshold_context(tr)
            rv = context[0]
            prevalence = {}
            for asset in ev.asset.unique():
                relevant = tr.loc[tr.asset == asset] if asset in set(tr.asset) else tr
                cutoff = thresholds(tr, ev.loc[ev.asset == asset], context)[0]
                prevalence[asset] = float((rv.loc[relevant.index] > cutoff).mean())
            baseline['p_high'] = ev.asset.map(prevalence)
            baseline['classifier'] = 'training_prevalence'
            baseline['high_vol_threshold'] = thresholds(tr, ev, context)
            outputs['linear'].append(baseline)
        if not names:
            continue
        for mode in linear.training_modes():
            if loao and mode == 'per_asset':
                continue
            tasks = [(asset, tr.loc[tr.asset == asset], group)
                     for asset, group in ev.groupby('asset')] if mode == 'per_asset' else [('ALL', tr, ev)]
            for asset, training, validation in tasks:
                print(f'{scenario}/{variant}: {fold} H={horizon} {"/".join(names)}_{mode} {asset}',
                      flush=True)
                context = threshold_context(training)
                trained = train_probabilities(training, validation, current_features, mode,
                                              names, context)
                cutoff = thresholds(training, validation, context)
                for name in names:
                    probability, metadata = trained[name]
                    result = validation[linear.KEY].copy()
                    if final_test:
                        metadata['n_test'] = metadata.pop('n_validation')
                    result['model'], result['fold'], result['split'] = f'{name}_{mode}', fold, split_name
                    result['p_high'] = probability
                    result['classifier'] = {'ridge': 'logistic_l2', 'lasso': 'logistic_l1',
                                            'xgboost': 'xgboost_classifier'}[name]
                    result['high_vol_threshold'] = cutoff
                    owner = 'tree' if name == 'xgboost' else 'linear'
                    outputs[owner].append(result)
                    fitted[owner].append(dict(metadata, model=f'{name}_{mode}', fold=fold,
                                              horizon=int(horizon), asset=asset))
    destinations = {}
    for family in families:
        regression = regressions[family]
        probabilities = pd.concat(outputs[family], ignore_index=True)
        if family == 'linear' and skip_logistic:
            # Only the baseline has probabilities. Keep Ridge and Lasso predictions intact.
            baseline = regression.model.eq('historical_baseline')
            classified = attach_probabilities(regression.loc[baseline], probabilities)
            result = pd.concat([classified, regression.loc[~baseline]], ignore_index=True)
        else:
            result = attach_probabilities(regression, probabilities)
        result.timestamp = result.timestamp.dt.strftime('%Y-%m-%dT%H:%M:%S+00:00')
        if no_quotes:
            result = result.loc[result.model != 'historical_baseline'].copy()
            result['model'] += '__no_quotes'
        destination = directory / f'predictions_{family}_classified.csv'
        result.to_csv(destination, index=False)
        if fitted[family]:
            pd.DataFrame(fitted[family]).to_csv(directory / f'classification_{family}_parameters.csv', index=False)
        destinations[family] = destination
    return destinations


def train_file(root, scenario, splits, family, no_quotes=False, *, final_test=False,
               loaded=None):
    """Fit one classifier family for callers that only have one regression file."""
    return train_files(root, scenario, splits, (family,), no_quotes, final_test=final_test,
                       loaded=loaded)[family]


def run(root):
    from p5_workflow import evaluate
    results = {}
    for scenario, splits in [('expanding', 'development_splits.csv'),
                             ('loao', 'loao_splits.csv'), ('inner', 'inner_splits.csv')]:
        paths = []
        loaded = linear.load_data(root / 'features.csv', root / splits)
        for no_quotes in ([False, True] if scenario == 'expanding' else [False]):
            trained = train_files(root, scenario, splits, no_quotes=no_quotes, loaded=loaded)
            paths.extend(trained.values())
        del loaded
        output = root / scenario / 'evaluation_classified'
        evaluate(root / 'features.csv', root / splits, paths, output)
        metadata = json.loads((output / 'metadata.json').read_text())
        audit = pd.read_csv(output / 'comparison_audit.csv')
        metrics = pd.read_csv(output / 'classification_metrics.csv')
        if metadata['classification_models_missing_probabilities'] or metadata['test_unlocked']:
            raise ValueError('Incomplete or unlocked classification evaluation')
        if not (audit.common_n.eq(audit.eligible_n).all() and audit.dropped_n.eq(0).all()):
            raise ValueError('Incomplete classification sample coverage')
        results[scenario] = {'predictions': metadata['evaluated_n'], 'models': int(audit.model.nunique()),
                             'classification_groups': len(metrics), 'test_unlocked': False}
    manifest = {'scope': 'Three-asset development run; not the full 17-asset final study',
                'probabilities': 'Fitted L1/L2 logistic and XGBoost classifiers; training-prevalence baseline',
                'selection': 'Unweighted mean inner-fold log loss; thresholds and preprocessing fit inside each fold',
                'model_names': 'Regression bundle names retained; classifier column identifies the probability model',
                'calibration': 'Raw model probabilities; no post-hoc calibration fitted on validation data',
                'results': results,
                'source_sha256': {name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in
                                  ['p5_classification.py', 'p3_linear.py', 'p4_tree.py', 'p5_validation_evaluation.py']}}
    (root / 'classification_summary.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print('Real classification evaluation complete.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'results/p5_real')
    run(parser.parse_args().output.resolve())
