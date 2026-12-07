"""Fit real classification companions and attach probabilities to P5 regression rows."""
import argparse
from concurrent.futures import ThreadPoolExecutor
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
from sklearn.metrics import log_loss
import p3_linear as linear
import p4_tree as tree
import p5_validation_evaluation as p5

ROOT = Path(__file__).resolve().parent
CS = [0.01, 0.1, 1, 10]
IDENTITY = ['model', 'fold', 'split', *linear.KEY]


def thresholds(train, data):
    """Match P5's asset-training quantile and unseen-asset pooled fallback exactly."""
    rv = train.y_log.map(p5.volatility)
    asset_values = {asset: p5.quantile(rv.loc[group.index].tolist(), .9)
                    for asset, group in train.groupby('asset')}
    pooled = p5.quantile(rv.tolist(), .9)
    return data.asset.map(asset_values).fillna(pooled).to_numpy()


def labels(train, data):
    return (data.y_log.map(p5.volatility).to_numpy() > thresholds(train, data)).astype(int)


def candidates(family):
    if family == 'xgboost':
        keys = list(tree.PARAM_GRID)
        return [dict(zip(keys, values)) for values in product(*tree.PARAM_GRID.values())]
    return [{'C': c} for c in CS]


def fit_probability(family, params, x, y, evaluation):
    if len(np.unique(y)) == 1:
        return np.full(len(evaluation), float(y[0]))
    model = (tree.create_classifier(params) if family == 'xgboost' else
             linear.create_classifier('l2' if family == 'ridge' else 'l1', params['C']))
    with warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        model.fit(x, y)
    return model.predict_proba(evaluation)[:, list(model.classes_).index(1)]


def train_probability(train, evaluation, features, mode, family):
    grid = candidates(family)
    if linear.fixed_pooled_profile():
        grid = [tree.FIXED_XGB.copy() if family == "xgboost" else {"C": 0.1}]
    scores = [[] for _ in grid]
    for inner_train, inner_val in ([] if linear.fixed_pooled_profile() else linear.temporal_cv(train)):
        prep = linear.Preprocessor(features, mode).fit(inner_train)
        x, v = prep.transform(inner_train), prep.transform(inner_val)
        y, truth = labels(inner_train, inner_train), labels(inner_train, inner_val)
        for i, params in enumerate(grid):
            probability = fit_probability(family, params, x, y, v)
            scores[i].append(log_loss(truth, probability, labels=[0, 1]))
    if not scores[0] and not linear.fixed_pooled_profile():
        raise ValueError('No usable inner folds for classification')
    best = min(range(len(grid)), key=lambda i: np.mean(scores[i])) if scores[0] else 0
    prep = linear.Preprocessor(features, mode).fit(train)
    y = labels(train, train)
    probability = fit_probability(family, grid[best], prep.transform(train), y,
                                  prep.transform(evaluation))
    if not (np.isfinite(probability).all() and ((probability >= 0) & (probability <= 1)).all()):
        raise ValueError('Invalid classifier probabilities')
    return probability, {'parameters': json.dumps(grid[best], sort_keys=True),
                         'inner_log_loss': float(np.mean(scores[best])) if scores[best] else None,
                         'inner_folds': len(scores[best]), 'n_train': len(train),
                         'n_validation': len(evaluation), 'train_positives': int(y.sum()),
                         'constant_single_class': len(np.unique(y)) == 1}


def attach_probabilities(regression, probabilities):
    result = regression.merge(probabilities, on=IDENTITY, how='outer',
                              validate='one_to_one', indicator=True)
    if not result._merge.eq('both').all() or result.p_high.isna().any():
        raise ValueError('Classification and regression keys differ')
    return result.drop(columns='_merge')


def train_file(root, scenario, splits, family, no_quotes=False, *, final_test=False):
    """Attach probabilities to validation predictions, or to an explicit July-only test."""
    split_name = 'test' if final_test else 'validation'
    evaluation_role = 'test' if final_test else 'val'
    variant = 'no_quotes' if no_quotes else 'all_features'
    directory = root / scenario / variant
    source = directory / f'predictions_{family}.csv'
    regression = pd.read_csv(source)
    if regression.empty or not regression['split'].eq(split_name).all():
        raise ValueError(f'Classification only permits {split_name} predictions in this mode')
    regression['timestamp'] = pd.to_datetime(regression.timestamp, utc=True)
    data, features, _ = linear.load_data(root / 'features.csv', root / splits)
    july = pd.Timestamp('2021-07-01', tz=p5.NY)
    if final_test:
        if (not regression['fold'].eq('final_test').all() or not data['fold'].eq('final_test').all()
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
    outputs, fitted = [], []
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
        if family == 'linear':
            baseline = ev[linear.KEY].copy()
            baseline['model'], baseline['fold'], baseline['split'] = 'historical_baseline', fold, split_name
            # Empirical prevalence of the exact event used for each evaluation asset.
            rv = tr.y_log.map(p5.volatility)
            prevalence = {}
            for asset in ev.asset.unique():
                relevant = tr.loc[tr.asset == asset] if asset in set(tr.asset) else tr
                cutoff = thresholds(tr, ev.loc[ev.asset == asset])[0]
                prevalence[asset] = float((rv.loc[relevant.index] > cutoff).mean())
            baseline['p_high'] = ev.asset.map(prevalence)
            baseline['classifier'] = 'training_prevalence'
            baseline['high_vol_threshold'] = thresholds(tr, ev)
            outputs.append(baseline)
        for mode in linear.training_modes():
            if loao and mode == 'per_asset':
                continue
            tasks = [(asset, tr.loc[tr.asset == asset], group)
                     for asset, group in ev.groupby('asset')] if mode == 'per_asset' else [('ALL', tr, ev)]
            for asset, training, validation in tasks:
                for name in (['ridge', 'lasso'] if family == 'linear' else ['xgboost']):
                    print(f'{scenario}/{variant}: {fold} H={horizon} {name}_{mode} {asset}', flush=True)
                    probability, metadata = train_probability(training, validation, current_features, mode, name)
                    result = validation[linear.KEY].copy()
                    if final_test:
                        metadata['n_test'] = metadata.pop('n_validation')
                    result['model'], result['fold'], result['split'] = f'{name}_{mode}', fold, split_name
                    result['p_high'] = probability
                    result['classifier'] = {'ridge': 'logistic_l2', 'lasso': 'logistic_l1',
                                            'xgboost': 'xgboost_classifier'}[name]
                    result['high_vol_threshold'] = thresholds(training, validation)
                    outputs.append(result)
                    fitted.append(dict(metadata, model=f'{name}_{mode}', fold=fold, horizon=int(horizon), asset=asset))
    result = attach_probabilities(regression, pd.concat(outputs, ignore_index=True))
    result.timestamp = result.timestamp.dt.strftime('%Y-%m-%dT%H:%M:%S+00:00')
    if no_quotes:
        result = result.loc[result.model != 'historical_baseline'].copy()
        result['model'] += '__no_quotes'
    destination = directory / f'predictions_{family}_classified.csv'
    result.to_csv(destination, index=False)
    pd.DataFrame(fitted).to_csv(directory / f'classification_{family}_parameters.csv', index=False)
    return destination


def run(root):
    from p5_workflow import evaluate
    results = {}
    for scenario, splits in [('expanding', 'development_splits.csv'),
                             ('loao', 'loao_splits.csv'), ('inner', 'inner_splits.csv')]:
        paths = []
        for no_quotes in ([False, True] if scenario == 'expanding' else [False]):
            with ThreadPoolExecutor(max_workers=2) as pool:
                jobs = [pool.submit(train_file, root, scenario, splits, family, no_quotes)
                        for family in ('linear', 'tree')]
                paths.extend(job.result() for job in jobs)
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
