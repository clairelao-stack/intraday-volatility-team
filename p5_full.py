"""Run the all-asset P1–P5 development study in fold/horizon batches."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from p5_real import ROOT, train_one

import pandas as pd

import p1_data
import p2_features
import p3_linear
from p5_workflow import evaluate

KEY = ['asset', 'timestamp', 'horizon']
WINDOWS = {'may': ('2021-05-01', '2021-06-01'), 'june': ('2021-06-01', '2021-07-01')}
POLICIES = {'strict': 0, 'relaxed': -1}


def digest(path):
    result = sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(chunk)
    return result.hexdigest()


def time_rows(rows, window, horizon):
    """Keep the same time boundaries for ordinary validation and LOAO."""
    start, end = [pd.Timestamp(date, tz='America/New_York') for date in WINDOWS[window]]
    rows = rows.loc[rows.horizon.eq(horizon)]
    timestamp = pd.to_datetime(rows.timestamp, utc=True)
    target_end = pd.to_datetime(rows.target_end, utc=True)
    train = rows.loc[(timestamp <= start - pd.Timedelta(minutes=30)) & (target_end < start)]
    validation = rows.loc[(timestamp >= start) & (timestamp < end) & (target_end < end)]
    return train, validation


def split_batch(rows, window, horizon, held=None, train_stride=1):
    train, validation = time_rows(rows, window, horizon)
    coverage = []
    for asset in sorted(rows.asset.unique()):
        asset_train = train.loc[train.asset.eq(asset)].copy()
        asset_train.timestamp = pd.to_datetime(asset_train.timestamp, utc=True)
        asset_train.target_end = pd.to_datetime(asset_train.target_end, utc=True)
        n_val = int(validation.asset.eq(asset).sum())
        # Require at least one usable purged CV fold for the separate asset model.
        usable = asset_train.timestamp.nunique() >= 4 and next(
            p3_linear.temporal_cv(asset_train), None) is not None
        coverage.append({'asset': asset, 'train_rows': len(asset_train),
                         'validation_rows': n_val, 'per_asset_cv_eligible': usable})
    coverage = pd.DataFrame(coverage)
    if held is None:
        # All three modes must be able to score the same assets.
        eligible = coverage.loc[coverage.per_asset_cv_eligible, 'asset']
        validation = validation.loc[validation.asset.isin(eligible)]
    else:
        # LOAO learns from other assets. The held asset only needs validation rows.
        train = train.loc[train.asset.ne(held)]
        validation = validation.loc[validation.asset.eq(held)]
    coverage['included_in_comparison'] = coverage.asset.isin(validation.asset)
    if train_stride > 1:
        minutes = pd.to_datetime(train.timestamp, utc=True).dt.minute
        sampled = train.loc[minutes.mod(train_stride).eq(0)]
        if held is not None:
            # Keep thin assets represented in the remaining training universe.
            missing = train.loc[~train.asset.isin(sampled.asset)]
            sampled = pd.concat([sampled, missing.sort_values('timestamp').drop_duplicates('asset')])
        train = sampled
    coverage['selected_train_rows'] = coverage.asset.map(train.groupby('asset').size()).fillna(0).astype(int)
    if train.empty or validation.empty:
        raise ValueError(f'No eligible comparison rows for {window}, H={horizon}, held={held}')
    fold = window if held is None else f'{window}__loao_{held}'
    split = pd.concat([train[KEY].assign(split='train'),
                       validation[KEY].assign(split='validation')], ignore_index=True)
    if split.duplicated(KEY).any():
        raise ValueError('Duplicate asset/minute/horizon within a batch')
    return split.assign(fold=fold), coverage


def horizon_files(source, directory, horizons, columns=None):
    paths = {h: directory / f'features_h{h}.csv' for h in horizons}
    cutoff = pd.Timestamp(WINDOWS['june'][1], tz='America/New_York')
    for chunk in pd.read_csv(source, chunksize=25000, usecols=columns):
        chunk = chunk.loc[pd.to_datetime(chunk.timestamp, utc=True) < cutoff]
        for h, path in paths.items():
            chunk.loc[chunk.horizon.eq(h)].to_csv(path, mode='a', index=False, header=not path.exists())
    return paths


def run_batch(output, feature_file, split, scenario, coverage, peer_file=None, held=None):
    from p5_classification import train_file

    output.mkdir(parents=True, exist_ok=True)
    (output / 'complete.json').unlink(missing_ok=True)
    coverage.to_csv(output / 'coverage.csv', index=False)
    split_path = output / 'splits.csv'
    split.to_csv(split_path, index=False)
    with TemporaryDirectory(dir=output) as directory:
        work = Path(directory)
        (work / 'features.csv').symlink_to(feature_file)
        (work / 'splits.csv').symlink_to(split_path)
        if held is not None and peer_file is not None:
            peers = work / 'loao_features'
            peers.mkdir()
            (peers / f'features_exclude_{held}.csv').symlink_to(peer_file)
        (work / scenario).symlink_to(output, target_is_directory=True)
        predictions = []
        for no_quotes in ([False, True] if scenario == 'expanding' else [False]):
            for family in ('linear', 'tree'):
                train_one(work, scenario, 'splits.csv', family, no_quotes)
                predictions.append(train_file(work, scenario, 'splits.csv', family, no_quotes))
        evaluate(feature_file, split_path, predictions, output / 'evaluation')
    audit = pd.read_csv(output / 'evaluation/comparison_audit.csv')
    metadata = json.loads((output / 'evaluation/metadata.json').read_text())
    if (metadata['test_unlocked'] or metadata['synthetic_only']
            or metadata['classification_models_missing_probabilities']
            or not (audit.common_n.eq(audit.eligible_n) & audit.dropped_n.eq(0)).all()):
        raise ValueError(f'P5 failed the probability or coverage audit: {output}')
    (output / 'complete.json').write_text(json.dumps(metadata, indent=2) + '\n')


def summarize(output):
    """Read one experiment folder. One row = one fold, horizon and model."""
    manifest = output / 'inputs.json'
    if not manifest.is_file():
        raise ValueError(f'No study found in {output}. Check --output and --policy.')
    settings = json.loads(manifest.read_text())
    tables = []
    keys = ['fold', 'horizon', 'model', 'split', 'n']
    # Only run_batch writes complete.json, after checking coverage and probabilities.
    markers = list(output.glob('expanding/*/h*/complete.json'))
    markers.extend(output.glob('loao/*/h*/*/complete.json'))
    for marker in sorted(markers):
        batch = marker.parent
        scenario = batch.relative_to(output).parts[0]
        status = json.loads(marker.read_text())
        if status['test_unlocked'] or status['synthetic_only'] or status['classification_models_missing_probabilities']:
            raise ValueError(f'Expected real, complete validation results in {batch}')

        # Keep overall metrics. Asset and time-of-day breakdowns stay in their own files.
        metrics = pd.read_csv(batch / 'evaluation/metrics.csv')
        classes = pd.read_csv(batch / 'evaluation/classification_metrics.csv')
        reg = metrics.loc[metrics.group_by.eq('overall')]
        cls = classes.loc[classes.group_by.eq('overall')]
        scores = reg.merge(cls, on=keys, how='outer', validate='one_to_one', indicator=True)
        if scores.empty or not scores._merge.eq('both').all() or not scores.split.eq('validation').all():
            raise ValueError(f'Regression and classification must match on validation rows in {batch}')
        scores['scenario'] = scenario
        tables.append(scores)

    if not tables:
        raise ValueError(f'No completed validation batches in {output}')
    summary = pd.concat(tables, ignore_index=True)
    summary['policy'] = settings['policy']
    summary['profile'] = settings.get('profile', 'full')
    summary['train_stride'] = settings.get('train_stride', 1)
    # Rank within each comparable group. Do not average different months or held assets.
    group = ['scenario', 'fold', 'horizon']
    if summary.duplicated(group + ['model']).any() or summary.groupby(group).n.nunique().gt(1).any():
        raise ValueError('Duplicate models or inconsistent sample counts within a batch')
    summary['rmse_rank'] = summary.groupby(group).rmse_log.rank(method='min').astype(int)
    columns = ['policy', 'profile', 'train_stride', *group, 'model', 'n', 'rmse_rank',
               'rmse_log', 'mae_log', 'r2_oos', 'qlike', 'spearman',
               'pr_auc_ap', 'recall', 'probability_threshold', 'brier', 'ece']
    summary = summary[columns].sort_values(group + ['rmse_rank', 'model'])
    summary.to_csv(output / 'summary.csv', index=False)
    print(f"Summarized {len(tables)} completed batches in {output / 'summary.csv'}")
    for window in WINDOWS:
        missing = [h for h in p1_data.HORIZONS
                   if not (output / 'expanding' / window / f'h{h}' / 'complete.json').exists()]
        if missing:
            print(f'No completed expanding batch for {window}, H={missing}')


def run(args):
    if args.stage == 'summary':
        summarize(args.output.resolve() / args.policy)
        return
    os.environ["INTRADAY_PROFILE"] = args.profile
    output = args.output.resolve() / args.policy
    output.mkdir(parents=True, exist_ok=True)
    panel = output / 'panel.csv'
    features = output / 'features.csv'
    if args.features:
        if not args.panel:
            raise ValueError('Pass --panel with an existing --features file')
        panel, features = args.panel.resolve(), args.features.resolve()
    else:
        if features.exists() or (panel.exists() and not args.panel):
            raise ValueError('Prepared files already exist; pass them explicitly or change --output')
        if args.panel:
            panel = args.panel.resolve()
        else:
            p1_data.run(out_path=panel, max_missing=0 if args.policy == 'strict' else None)
        p2_features.run(panel, features, model_ready=True)
    manifest = {'policy': args.policy, 'max_missing': POLICIES[args.policy],
                'panel': str(panel), 'panel_sha256': digest(panel),
                'features': str(features), 'features_sha256': digest(features),
                'windows': args.windows, 'horizons': args.horizons, 'stage': args.stage,
                'profile': args.profile, 'train_stride': args.train_stride,
                'held_assets': args.held_assets,
                'final_test_locked': True}
    manifest_path = output / 'inputs.json'
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text())
        for key in ('panel_sha256', 'features_sha256', 'profile', 'train_stride'):
            if previous.get(key, 1 if key == "train_stride" else "full") != manifest[key]:
                raise ValueError('Input versions changed; choose a separate --output directory')
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
    columns = None if args.stage == 'run' else [*KEY, 'target_end']
    with TemporaryDirectory(dir=output) as directory:
        scratch = Path(directory)
        base = horizon_files(features, scratch, args.horizons, columns)
        held_tasks = {}
        for h, path in base.items():
            rows = pd.read_csv(path, usecols=[*KEY, 'target_end'])
            if rows.asset.nunique() != 17:
                raise ValueError(f'Full study requires 17 input assets at H={h}')
            for window in args.windows:
                if args.stage == 'coverage' or 'expanding' in args.scenarios:
                    splits, coverage = split_batch(rows, window, h, train_stride=args.train_stride)
                    target = output / 'expanding' / window / f'h{h}'
                    if args.stage == 'coverage':
                        target.mkdir(parents=True, exist_ok=True)
                        coverage.to_csv(target / 'coverage.csv', index=False)
                    else:
                        run_batch(target, path, splits, 'expanding', coverage)
                if args.stage == 'run' and 'loao' in args.scenarios:
                    _, validation = time_rows(rows, window, h)
                    for asset in sorted(validation.asset.unique()):
                        if not args.held_assets or asset in args.held_assets:
                            held_tasks.setdefault(asset, []).append((window, h))
        if args.held_assets and set(args.held_assets) - held_tasks.keys():
            raise ValueError(f'Ineligible held-out assets: {sorted(set(args.held_assets) - held_tasks.keys())}')
        peer_panel = scratch / 'peer_panel.csv'
        if held_tasks:
            cutoff = pd.Timestamp(WINDOWS['june'][1], tz='America/New_York')
            for chunk in pd.read_csv(panel, chunksize=50000, dtype={'target_end': 'string'}):
                selected = chunk.horizon.isin(args.horizons) & (pd.to_datetime(chunk.timestamp, utc=True) < cutoff)
                chunk.loc[selected].to_csv(peer_panel, index=False, mode='a', header=not peer_panel.exists())
        for asset, tasks in held_tasks.items():
            with TemporaryDirectory(dir=scratch) as directory:
                peer_dir = Path(directory)
                peer = peer_dir / 'peers.csv'
                p2_features.run(peer_panel, peer, model_ready=True, exclude_peer=asset)
                by_horizon = horizon_files(peer, peer_dir, sorted({h for _, h in tasks}))
                for window, h in tasks:
                    rows = pd.read_csv(base[h], usecols=[*KEY, 'target_end'])
                    splits, coverage = split_batch(rows, window, h, asset, args.train_stride)
                    run_batch(output / 'loao' / window / f'h{h}' / asset,
                              base[h], splits, 'loao', coverage, by_horizon[h], asset)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['coverage', 'run', 'summary'])
    parser.add_argument('--train-stride', type=int, choices=[1, 2, 5, 10, 15], default=1)
    parser.add_argument('--profile', choices=['full', 'fixed-pooled'], default='full')
    parser.add_argument('--policy', choices=POLICIES, required=True)
    parser.add_argument('--output', type=Path, default=ROOT / 'results/p5_full')
    parser.add_argument('--panel', type=Path)
    parser.add_argument('--features', type=Path)
    parser.add_argument('--scenarios', nargs='+', choices=['expanding', 'loao'],
                        default=['expanding', 'loao'])
    parser.add_argument('--held-assets', nargs='+', help='Restrict LOAO to these held-out assets')
    parser.add_argument('--windows', nargs='+', choices=WINDOWS, default=list(WINDOWS))
    parser.add_argument('--horizons', nargs='+', type=int, choices=p1_data.HORIZONS,
                        default=list(p1_data.HORIZONS))
    args = parser.parse_args()
    if args.train_stride != 1 and args.profile != "fixed-pooled":
        parser.error("--train-stride requires --profile fixed-pooled")
    if args.held_assets and (args.stage != 'run' or 'loao' not in args.scenarios):
        parser.error('--held-assets requires a LOAO run')
    run(args)
