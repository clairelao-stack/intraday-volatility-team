"""Run the all-asset P1–P5 study in batches. July requires the separate final --frozen command."""
import argparse
from hashlib import sha256
import json
import os
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

from p5_real import ROOT, train_one

import pandas as pd

import p1_data
import p2_features
import p3_linear
from p5_workflow import evaluate

KEY = ['asset', 'timestamp', 'horizon']
WINDOWS = {'march': ('2021-03-01', '2021-04-01'), 'april': ('2021-04-01', '2021-05-01'),
           'may': ('2021-05-01', '2021-06-01'), 'june': ('2021-06-01', '2021-07-01')}
FINAL = ('2021-07-01', '2021-08-01')
# Keep relaxed as an alias for the same five-minute limit used by P1.
POLICIES = {
    'gap5': {'max_missing': None, 'max_gap_run': 5},
    'relaxed': {'max_missing': None, 'max_gap_run': 5},
    'strict': {'max_missing': 0, 'max_gap_run': 0},
}


CLASSIFICATION_SCOPE = {
    'expanding': 'full',
    'loao': 'loao_xgb_classification_only_v1',
    'final_test': 'july_xgb_classification_only_v1',
}


def digest(path):
    result = sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(chunk)
    return result.hexdigest()


def time_rows(rows, window, horizon):
    """Keep the same time boundaries for ordinary validation and LOAO."""
    dates = FINAL if window == 'final_test' else WINDOWS[window]
    start, end = [pd.Timestamp(date, tz='America/New_York') for date in dates]
    rows = rows.loc[rows.horizon.eq(horizon)]
    timestamp = pd.to_datetime(rows.timestamp, utc=True)
    target_end = pd.to_datetime(rows.target_end, utc=True)
    begin = pd.Timestamp('2021-01-01', tz='America/New_York')
    train = rows.loc[(timestamp >= begin) & (timestamp <= start - pd.Timedelta(minutes=30)) & (target_end < start)]
    validation = rows.loc[(timestamp >= start) & (timestamp < end) & (target_end < end)]
    return train, validation


def split_batch(rows, window, horizon, held=None, train_stride=1):
    if window == 'final_test' and (held is not None or train_stride != 1):
        raise ValueError('Final testing requires all training minutes and no held asset')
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
    # A sparse asset may be predictable using peers even when it cannot fit its own model.
    present = set(train.asset)
    coverage['loao_train_assets'] = [len(present - {a}) for a in coverage.asset]
    coverage['loao_eligible'] = coverage.loao_train_assets.eq(16) & coverage.validation_rows.gt(0)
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
                       validation[KEY].assign(split='test' if window == 'final_test' else 'validation')], ignore_index=True)
    if split.duplicated(KEY).any():
        raise ValueError('Duplicate asset/minute/horizon within a batch')
    return split.assign(fold=fold), coverage


def _study_cutoff(final):
    return pd.Timestamp(FINAL[1] if final else FINAL[0], tz='America/New_York')


def prepare_panel(archive, destination, policy, *, final=False):
    """Apply the study cutoff before P1 constructs any forward labels."""
    cutoff = _study_cutoff(final)
    label_options = POLICIES[policy]
    with zipfile.ZipFile(archive) as zf:
        assets = sorted(name[:-4] for name in zf.namelist() if name.endswith('.csv'))
        for i, asset in enumerate(assets):
            bars, _ = p1_data.clean_asset(zf, asset)
            bars = bars.loc[(bars.index < cutoff) & (bars.index.dayofweek < 5)]
            rows, _ = p1_data.to_panel_rows(bars, **label_options)
            rows.to_csv(destination, mode='a' if i else 'w', header=(i == 0),
                        index=False, float_format='%.12g')
            print(f'Prepared {asset}: {len(rows):,} panel rows', flush=True)


def check_policy(panel, features, policy, horizons, *, final=False):
    """Check external P1 labels and the matching model-ready P2 rows."""
    cutoff = _study_cutoff(final)

    def read(path, extra=()):
        rows = pd.read_csv(path, usecols=[*KEY, *p2_features.LABELS, *extra])
        for col in ('timestamp', 'target_end'):
            rows[col] = pd.to_datetime(rows[col], utc=True)
        rows = rows.loc[rows.horizon.isin(horizons) & (rows.timestamp < cutoff)]
        return rows.sort_values(KEY).reset_index(drop=True)

    rows = read(panel, ['trade_close'])
    if set(rows.horizon) != set(horizons) or rows.duplicated(KEY).any():
        raise ValueError('Check P1 panel for missing horizons or duplicate asset/minute/horizon keys')
    for h, bars in rows.groupby('horizon'):
        day = bars.timestamp.dt.tz_convert('America/New_York').dt.normalize()
        sessions = bars.groupby([bars.asset, day])
        end = bars.timestamp + pd.Timedelta(minutes=h)
        # The row H steps ahead must be exactly H minutes later in the same session.
        valid = sessions.timestamp.shift(-h).eq(end)
        # A price must already be available that day. A gap touching the
        # window is measured over its entire run, even across t or t+H.
        valid &= sessions.trade_close.ffill().notna()
        absent = bars.trade_close.isna()
        new_run = (bars.asset.ne(bars.asset.shift()) | day.ne(day.shift())
                   | absent.ne(absent.shift())
                   | bars.timestamp.diff().ne(pd.Timedelta(minutes=1)))
        run_length = absent.groupby(new_run.cumsum(), sort=False).transform('sum')
        # valid above already confines the complete H+1 rows to one asset/day.
        longest = run_length.rolling(h + 1).max().shift(-h)
        valid &= longest.le(POLICIES[policy]['max_gap_run'])
        labels_match = (bars.target_end.equals(end.where(valid))
                        and bars.rv.notna().equals(valid)
                        and bars.y_log.notna().equals(valid))
        if not labels_match:
            raise ValueError(f'P1 panel does not match --policy {policy} at H={h}. Rebuild P1 and P2.')

    if features is None:
        return

    labels = p2_features.LABELS
    expected = rows.dropna(subset=labels).set_index(KEY)[labels]
    actual = read(features).set_index(KEY)[labels]
    try:
        pd.testing.assert_frame_equal(expected, actual, check_dtype=False, check_exact=False,
                                      rtol=1e-8, atol=1e-10)
    except AssertionError:
        raise ValueError('P2 features do not match the selected P1 panel. Rebuild P2.') from None


def horizon_files(source, directory, horizons, columns=None, *, final=False):
    paths = {h: directory / f'features_h{h}.csv' for h in horizons}
    cutoff = _study_cutoff(final)
    for chunk in pd.read_csv(source, chunksize=25000, usecols=columns):
        chunk = chunk.loc[pd.to_datetime(chunk.timestamp, utc=True) < cutoff]
        for h, path in paths.items():
            chunk.loc[chunk.horizon.eq(h)].to_csv(path, mode='a', index=False, header=not path.exists())
    return paths


def run_batch(output, feature_file, split, scenario, coverage, peer_file=None, held=None, *, history):
    from p5_classification import train_files

    final = scenario == 'final_test'
    scope = CLASSIFICATION_SCOPE[scenario]
    if (output / 'complete.json').exists():
        print(f'Already audited, skipping {output}', flush=True)
        return
    print(f'Running {output}', flush=True)
    output.mkdir(parents=True, exist_ok=True)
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
        variants = [False, True] if scenario == 'expanding' else [False]
        for no_quotes in variants:
            for family in ('linear', 'tree'):
                train_one(work, scenario, 'splits.csv', family, no_quotes)
        loaded = p3_linear.load_data(work / 'features.csv', work / 'splits.csv')
        for no_quotes in variants:
            trained = train_files(work, scenario, 'splits.csv', no_quotes=no_quotes,
                                  final_test=final, loaded=loaded, skip_logistic=scope != 'full')
            predictions.extend(trained.values())
        del loaded
        evaluate(feature_file, split_path, predictions, output / 'evaluation',
                 include_test=final, panel=history)
    metadata = json.loads((output / 'evaluation/metadata.json').read_text())
    metadata['classification_scope'] = scope
    profile = 'fixed-pooled' if p3_linear.fixed_pooled_profile() else 'full'
    scores = batch_scores(output, scenario, profile, metadata)
    metadata['intentionally_skipped_classification'] = sorted(
        scores.loc[scores.classification_status.eq('not_run_logistic'), 'model'])
    (output / 'complete.json').write_text(json.dumps(metadata, indent=2) + '\n')


def batch_scores(batch, scenario, profile, status):
    """Verify regression coverage and allow only the planned classification omissions."""
    final = scenario == 'final_test'
    split = 'test' if final else 'validation'
    scope = CLASSIFICATION_SCOPE[scenario]
    modes = ['pooled'] if profile == 'fixed-pooled' else p3_linear.MODES
    if scenario == 'loao':
        modes = [mode for mode in modes if mode != 'per_asset']
    linear = {f'{name}_{mode}' for name in ('ridge', 'lasso') for mode in modes}
    fitted = linear | {f'xgboost_{mode}' for mode in modes}
    models = {'historical_baseline'} | fitted
    if scenario == 'expanding':
        models.update(f'{name}__no_quotes' for name in fitted)
    skipped = linear if scope != 'full' else set()
    audit = pd.read_csv(batch / 'evaluation/comparison_audit.csv')
    if (status['test_unlocked'] != final or status['synthetic_only']
            or status.get('classification_scope', 'full') != scope
            or set(status['classification_models_missing_probabilities']) != skipped
            or len(audit) != len(models) or set(audit.model) != models
            or not audit.split.eq(split).all()
            or not (audit.input_n.eq(audit.eligible_n) & audit.common_n.eq(audit.eligible_n)
                    & audit.dropped_n.eq(0)).all()):
        raise ValueError(f'P5 failed the probability or coverage audit: {batch}')

    reg = pd.read_csv(batch / 'evaluation/metrics.csv')
    cls = pd.read_csv(batch / 'evaluation/classification_metrics.csv')
    reg = reg.loc[reg.group_by.eq('overall')]
    cls = cls.loc[cls.group_by.eq('overall')]
    keys = ['fold', 'horizon', 'model', 'split', 'n']
    scores = reg.merge(cls, on=keys, how='outer', validate='one_to_one', indicator=True)
    if (len(scores) != len(models) or set(reg.model) != models or set(cls.model) != models - skipped
            or not scores.split.eq(split).all() or scores.n.nunique() != 1
            or scores._merge.eq('right_only').any()
            or set(scores.loc[scores._merge.eq('left_only'), 'model']) != skipped):
        raise ValueError(f'Unexpected regression or classification coverage in {batch}')
    scores['classification_status'] = 'available'
    scores.loc[scores._merge.eq('left_only'), 'classification_status'] = 'not_run_logistic'
    scores['classification_scope'] = scope
    return scores.drop(columns='_merge')


def summarize(output, *, final=False):
    """Read one experiment folder. One row = one fold, horizon and model."""
    manifest = output / ('frozen.json' if final else 'inputs.json')
    if not manifest.is_file():
        raise ValueError(f'No study found in {output}. Check --output and --policy.')
    settings = json.loads(manifest.read_text())
    tables = []
    # Only run_batch writes complete.json, after checking coverage and probabilities.
    markers = list(output.glob('expanding/*/h*/complete.json'))
    markers.extend(output.glob('loao/*/h*/*/complete.json'))
    if final:
        markers = list(output.glob('h*/complete.json'))
    expected_split = 'test' if final else 'validation'
    for marker in sorted(markers):
        batch = marker.parent
        scenario = 'final_test' if final else batch.relative_to(output).parts[0]
        status = json.loads(marker.read_text())
        scores = batch_scores(batch, scenario, settings.get('profile', 'full'), status)
        scores['scenario'] = scenario
        tables.append(scores)

    if not tables:
        raise ValueError(f'No completed {expected_split} batches in {output}')
    summary = pd.concat(tables, ignore_index=True)
    if final and (set(summary.horizon) != set(p1_data.HORIZONS)
                  or not summary.fold.eq('final_test').all()
                  or not summary.groupby('horizon').model.nunique().eq(10).all()):
        raise ValueError('Final test requires all three horizons and 10 models per horizon.')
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
               'pr_auc_ap', 'recall', 'probability_threshold', 'brier', 'ece',
               'classification_status', 'classification_scope']
    if final:
        columns.remove('scenario')
        columns.insert(0, 'scenario')
    if 'mae_rv' in summary:
        columns.insert(columns.index('mae_log') + 1, 'mae_rv')
    summary = summary[columns].sort_values(group + ['rmse_rank', 'model'])
    summary.to_csv(output / 'summary.csv', index=False)
    print(f"Summarized {len(tables)} completed batches in {output / 'summary.csv'}")
    if final:
        return
    for window in WINDOWS:
        missing = [h for h in p1_data.HORIZONS
                   if not (output / 'expanding' / window / f'h{h}' / 'complete.json').exists()]
        if missing:
            print(f'No completed expanding batch for {window}, H={missing}')


def run(args):
    final = args.stage == 'final'
    if final and (not args.frozen or args.profile != 'full' or args.policy != 'gap5'
                  or args.train_stride != 1 or args.held_assets
                  or sorted(args.horizons) != sorted(p1_data.HORIZONS)
                  or args.windows != list(WINDOWS) or args.scenarios != ['expanding', 'loao']):
        raise ValueError('Use final --frozen only after locking the full gap5 protocol, all horizons.')
    if not final and args.frozen:
        raise ValueError('--frozen is only for final')
    if args.stage == 'summary':
        summarize(args.output.resolve() / args.policy)
        return
    os.environ["INTRADAY_PROFILE"] = args.profile
    output = args.output.resolve() / args.policy
    if final:
        output = output / 'final_test'
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / ('frozen.json' if final else 'inputs.json')
    previous = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    if args.features and not args.panel:
        raise ValueError('Pass --panel with an existing --features file')
    panel = args.panel.resolve() if args.panel else output / 'panel.csv'
    features = args.features.resolve() if args.features else output / 'features.csv'
    # Reuse a previous preparation only after verifying its file hashes below.
    raw = ROOT / 'data/intraday.zip'
    external = bool(args.panel)
    if previous and not external:
        panel, features = Path(previous['panel']), Path(previous['features'])
        external = previous.get('external', False)
        if external and not set(args.horizons).issubset(previous['horizons']):
            check_policy(panel, features, args.policy, args.horizons, final=final)
    else:
        if (not args.features and features.exists()) or (not args.panel and panel.exists()):
            raise ValueError('Prepared files already exist; pass them explicitly or change --output')
        if args.panel:
            check_policy(panel, args.features, args.policy, args.horizons, final=final)
        else:
            prepare_panel(raw, panel, args.policy, final=final)
        if not args.features:
            p2_features.run(panel, features, model_ready=True)
    manifest = {'policy': args.policy, **POLICIES[args.policy],
                'panel': str(panel), 'panel_sha256': digest(panel),
                'features': str(features), 'features_sha256': digest(features),
                'external': external, 'raw_sha256': None if external else digest(raw),
                'code': {f.name: digest(f) for f in sorted(ROOT.glob('p[1-5]_*.py'))},
                'windows': ['final_test'] if final else args.windows,
                'horizons': args.horizons, 'stage': args.stage,
                'profile': args.profile, 'train_stride': args.train_stride,
                'held_assets': args.held_assets,
                'final_test_locked': not final}
    if previous:
        for key in ('policy', 'max_missing', 'max_gap_run', 'panel_sha256', 'features_sha256', 'raw_sha256', 'code', 'profile', 'train_stride'):
            if previous.get(key) != manifest[key]:
                raise ValueError(f'{key} changed. Keep old results and choose a separate --output directory.')
    if not previous or not final:
        manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
    columns = [*KEY, 'target_end'] if args.stage == 'coverage' else None
    with TemporaryDirectory(dir=output) as directory:
        scratch = Path(directory)
        base = horizon_files(features, scratch, args.horizons, columns, final=final)
        if args.stage != 'coverage':
            # Read P1 just once for all ordinary and held-out batches.
            history_dir = scratch / 'history'
            history_dir.mkdir()
            history = horizon_files(panel, history_dir, args.horizons, [*KEY, 'baseline_pred_log'], final=final)
        held_tasks = {}
        for h, path in base.items():
            rows = pd.read_csv(path, usecols=[*KEY, 'target_end'])
            if rows.asset.nunique() != 17:
                raise ValueError(f'Full study requires 17 input assets at H={h}')
            if final:
                splits, coverage = split_batch(rows, 'final_test', h)
                run_batch(output / f'h{h}', path, splits, 'final_test', coverage, history=history[h])
                continue
            for window in args.windows:
                if args.stage == 'coverage' or 'expanding' in args.scenarios:
                    splits, coverage = split_batch(rows, window, h, train_stride=args.train_stride)
                    target = output / 'expanding' / window / f'h{h}'
                    if args.stage == 'coverage':
                        target.mkdir(parents=True, exist_ok=True)
                        coverage.to_csv(target / 'coverage.csv', index=False)
                    else:
                        run_batch(target, path, splits, 'expanding', coverage, history=history[h])
                if args.stage == 'run' and 'loao' in args.scenarios:
                    # Only label a run LOAO when all 16 other assets have usable training data.
                    train, validation = time_rows(rows, window, h)
                    train_assets = set(train.asset)
                    for asset in sorted(validation.asset.unique()):
                        if args.held_assets and asset not in args.held_assets:
                            continue
                        if len(train_assets - {asset}) != 16:
                            print(f'Skip {window} H={h} LOAO {asset}: fewer than 16 training assets')
                            continue
                        held_tasks.setdefault(asset, []).append((window, h))
        if args.held_assets and set(args.held_assets) - held_tasks.keys():
            raise ValueError(f'Ineligible held-out assets: {sorted(set(args.held_assets) - held_tasks.keys())}')
        if (args.stage == 'run' and args.scenarios == ['loao'] and not held_tasks):
            raise ValueError('No eligible 16-to-1 LOAO folds in this selection. Check coverage.csv.')
        held_tasks = {a: [(w, h) for w, h in tasks
                          if not (output / 'loao' / w / f'h{h}' / a / 'complete.json').exists()]
                      for a, tasks in held_tasks.items()}
        held_tasks = {a: tasks for a, tasks in held_tasks.items() if tasks}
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
                              base[h], splits, 'loao', coverage, by_horizon[h], asset, history=history[h])
    if args.stage == 'coverage':
        print(f'Coverage tables saved in {output / "expanding"}')
    else:
        summarize(output, final=final)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['coverage', 'run', 'summary', 'final'])
    parser.add_argument('--frozen', action='store_true', help='Confirm methods are frozen for July testing')
    parser.add_argument('--train-stride', type=int, choices=[1, 2, 5, 10, 15], default=1)
    parser.add_argument('--profile', choices=['full', 'fixed-pooled'], default='full')
    parser.add_argument('--policy', choices=POLICIES, default='gap5',
                        help='Default: gap5. Exclude windows touching more than five consecutive no-trade minutes.')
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
