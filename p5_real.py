"""Train real P3/P4 regression and classification models on the development fixture."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                 'VECLIB_MAXIMUM_THREADS', 'INTRADAY_N_JOBS'):
    os.environ.setdefault(variable, '2')
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / 'results/.matplotlib'))
os.environ.setdefault('XDG_CACHE_HOME', str(ROOT / 'results/.cache'))


def prepare(output):
    import pandas as pd
    import p2_features
    from p5_workflow import prepare as prepare_fixture
    prepare_fixture(output)
    splits = pd.read_csv(output / 'splits.csv')
    splits = splits.loc[splits['fold'] != 'final_test']
    splits.to_csv(output / 'development_splits.csv', index=False)
    # Keep all 17 observable peers when reconstructing the three LOAO inputs.
    # Rolling price features reset daily; volume normalization is refit by P3/P4.
    parts = []
    for chunk in pd.read_csv(ROOT / 'data/panel.csv', chunksize=100000, dtype={'target_end': 'string'}):
        parts.append(chunk.loc[chunk.timestamp.ge('2021-05-17') & chunk.timestamp.lt('2021-06-03')])
    panel = output / 'panel_window.csv'
    pd.concat(parts, ignore_index=True).to_csv(panel, index=False)
    keys = pd.read_csv(output / 'features.csv', usecols=p2_features.KEY)
    directory = output / 'loao_features'
    directory.mkdir(exist_ok=True)
    for asset in ('TSLA', 'NVDA', 'AMZN'):
        path = directory / f'features_exclude_{asset}.csv'
        p2_features.run(panel, path, model_ready=True, exclude_peer=asset)
        reconstructed = pd.read_csv(path)
        reconstructed = keys.merge(reconstructed, on=p2_features.KEY, validate='one_to_one')
        if len(reconstructed) != len(keys):
            raise ValueError('LOAO feature reconstruction lost fixture keys')
        reconstructed.to_csv(path, index=False)
    panel.unlink()
    fixture_path = output / 'fixture.json'
    fixture = json.loads(fixture_path.read_text())
    fixture['purpose'] = 'Real-model development validation; not the final research experiment'
    fixture['loao_note'] = 'Train on two fixture assets and evaluate the third; P2 peers exclude the held-out asset.'
    fixture_path.write_text(json.dumps(fixture, indent=2) + '\n')
    print('Real-model inputs ready; final-test fold excluded from training jobs.', flush=True)


def train_one(output, scenario, split_name, family, no_quotes=False):
    directory = output / scenario / ('no_quotes' if no_quotes else 'all_features')
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / f'predictions_{family}.csv'
    script = 'p3_linear.py' if family == 'linear' else 'p4_tree.py'
    args = [sys.executable, '-u', str(ROOT / script), '--features', str(output / 'features.csv'),
            '--splits', str(output / split_name), '--out', str(destination)]
    if no_quotes:
        args.append('--no-quotes')
    if scenario == 'loao':
        args.extend(['--loao-features-dir', str(output / 'loao_features')])
    print(f'Training {scenario}/{directory.name}/{family}', flush=True)
    with (directory / f'train_{family}.log').open('w') as log:
        subprocess.run(args, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
    return destination


def run(output):
    import pandas as pd
    from p5_workflow import evaluate
    summary = {}
    for scenario, splits in [('expanding', 'development_splits.csv'),
                             ('loao', 'loao_splits.csv'), ('inner', 'inner_splits.csv')]:
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = [pool.submit(train_one, output, scenario, splits, family) for family in ('linear', 'tree')]
            predictions = [job.result() for job in jobs]
        if scenario == 'expanding':
            with ThreadPoolExecutor(max_workers=2) as pool:
                jobs = [pool.submit(train_one, output, scenario, splits, family, True)
                        for family in ('linear', 'tree')]
                for job in jobs:
                    source = job.result()
                    ablation = pd.read_csv(source)
                    ablation = ablation.loc[ablation.model != 'historical_baseline'].copy()
                    ablation['model'] += '__no_quotes'
                    path = source.with_name(source.stem + '_named.csv')
                    ablation.to_csv(path, index=False)
                    predictions.append(path)
        evaluation = output / scenario / 'evaluation'
        # Inputs may never contain fabricated probabilities or DEMO model names.
        for path in predictions:
            rows = pd.read_csv(path)
            assert not rows.model.str.startswith('DEMO_').any()
            assert set(rows['split']) == {'validation'}
            assert 'p_high' not in rows
        evaluate(output / 'features.csv', output / splits, predictions, evaluation)
        metadata = json.loads((evaluation / 'metadata.json').read_text())
        assert not metadata['synthetic_only'] and not metadata['test_unlocked']
        audit = pd.read_csv(evaluation / 'comparison_audit.csv')
        assert (audit.dropped_n == 0).all() and (audit.common_n == audit.eligible_n).all()
        summary[scenario] = {'evaluated_predictions': metadata['evaluated_n'],
                             'models': sorted(audit.model.unique()),
                             'classification': 'See classification_summary.json for the separate classification run',
                             'test_unlocked': False}
    manifest = {'scope': 'Three-asset development fixture, not the full 17-asset final experiment',
                'assets': ['TSLA', 'NVDA', 'AMZN'], 'horizons': [5, 15, 30],
                'volume_tod_normalization': 'fit on each inner/outer training fold, frozen for evaluation',
                'source_sha256': {name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
                                  for name in ['p3_linear.py', 'p4_tree.py', 'p5_validation_evaluation.py']},
                'results': summary}
    (output / 'real_summary.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print('Real regression evaluation complete; classification runs next.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('step', choices=['prepare', 'run', 'classify', 'all'], default='all', nargs='?')
    parser.add_argument('--output', type=Path, default=ROOT / 'results/p5_real')
    args = parser.parse_args()
    destination = args.output.resolve()
    if args.step in ('prepare', 'all'):
        prepare(destination)
    if args.step in ('run', 'all'):
        run(destination)
    if args.step in ('classify', 'run', 'all'):
        from p5_classification import run as classify
        classify(destination)
