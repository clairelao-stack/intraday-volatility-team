"""P5 end-to-end contract exercise, then the same evaluator for real predictions."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / 'results/.matplotlib'))
os.environ.setdefault('XDG_CACHE_HOME', str(ROOT / 'results/.cache'))
os.environ.setdefault('MPLBACKEND', 'Agg')
DEFAULT = ROOT / 'results/p5_integration'


def command(*args):
    subprocess.run([sys.executable, *map(str, args)], check=True, cwd=ROOT)


def _fixture_history(output, panel, splits):
    import p5_validation_evaluation as p5

    panel = Path(panel).resolve()
    if not panel.is_file():
        raise FileNotFoundError(f'P5 fixture requires the P1 panel: {panel}')
    history = output / 'panel_history.csv'
    columns = ['asset', 'timestamp', 'horizon', 'baseline_pred_log']
    with history.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in p5.market_history(panel, splits):
            writer.writerow({column: row[column] for column in columns})
    return history, {'source_panel': str(panel), 'file': history.name,
                     'sha256': p5.file_sha256(history)}


def prepare(output, panel=ROOT / 'data/panel.csv'):
    import pandas as pd
    import p5_validation_evaluation as p5
    output.mkdir(parents=True, exist_ok=True)
    parts = []
    for chunk in pd.read_csv(ROOT / 'data/features.csv', chunksize=100000):
        selected = (chunk.asset.isin(['TSLA', 'NVDA', 'AMZN']) &
                    chunk.timestamp.ge('2021-05-17') & chunk.timestamp.lt('2021-06-03'))
        parts.append(chunk.loc[selected])
    features = pd.concat(parts, ignore_index=True)
    if set(features.asset) != {'TSLA', 'NVDA', 'AMZN'} or set(features.horizon) != {5, 15, 30}:
        raise ValueError('Integration fixture requires TSLA/NVDA/AMZN and H=5/15/30')
    features.to_csv(output / 'features.csv', index=False)
    rows = p5.check_features(p5.read_csv(output / 'features.csv', p5.FEATURE_INPUT_COLUMNS))
    windows = [('2021-05-24T00:00:00-04:00', '2021-05-25T00:00:00-04:00'),
               ('2021-06-01T00:00:00-04:00', '2021-06-02T00:00:00-04:00')]
    final_test = ('2021-06-02T00:00:00-04:00', '2021-06-03T00:00:00-04:00')
    outer = p5.make_expanding_splits(rows, windows, 30, final_test)
    p5.write_csv(output / 'splits.csv', outer, p5.SPLIT_COLUMNS)
    development = [r for r in outer if r['fold'] != 'final_test']
    inner = p5.make_inner_splits(rows, development, n_splits=1, gap_minutes=30)
    loao = p5.make_loao_splits(development)
    p5.validate_splits(rows, inner)
    p5.validate_splits(rows, loao)
    p5.write_csv(output / 'inner_splits.csv', inner, p5.SPLIT_COLUMNS)
    p5.write_csv(output / 'loao_splits.csv', loao, p5.SPLIT_COLUMNS)
    history, provenance = _fixture_history(output, panel, outer + inner + loao)
    context = p5.training_context(rows, outer + inner + loao, panel=history)
    p5.write_training_context(output, context)
    (output / 'fixture.json').write_text(json.dumps({
        'purpose': 'P5 integration only; not a frozen research experiment',
        'assets': ['TSLA', 'NVDA', 'AMZN'], 'horizons': [5, 15, 30],
        'validation_windows': windows, 'final_test': final_test,
        'gap_minutes': 30, 'final_test_predictions_generated': False,
        'market_history': provenance,
        'loao_note': 'Tests P5 split/threshold contracts only. Real LOAO models must rebuild P2 peers with --exclude-peer.',
    }, indent=2) + '\n')
    print(f'Prepared {len(features):,} fixture rows; two expanding folds, inner folds, LOAO and locked test.', flush=True)


def evaluate(features, splits, predictions, output, plots=True, include_test=False, panel=None):
    args = [ROOT / 'p5_validation_evaluation.py', 'evaluate', '--features', features,
            '--splits', splits, '--predictions', *predictions, '--output', output]
    if panel is None and (Path(features).parent / 'fixture.json').is_file():
        from p5_validation_evaluation import file_sha256

        fixture_dir = Path(features).parent
        provenance = json.loads((fixture_dir / 'fixture.json').read_text()).get('market_history')
        if provenance is None:
            raise ValueError('Fixture has no pinned market history; rebuild it with placeholder.')
        panel = fixture_dir / provenance['file']
        if not panel.is_file() or file_sha256(panel) != provenance['sha256']:
            raise ValueError('Fixture market history is missing or changed; rebuild it with placeholder.')
    if panel is not None:
        args.extend(['--panel', panel])
    if plots:
        args.append('--plots')
    if include_test:
        args.append('--include-test')
    command(*args)


def placeholder(output, panel=ROOT / 'data/panel.csv'):
    import p5_validation_evaluation as p5
    prepare(output, panel)
    summary = {}
    for name, split_name in [('expanding', 'splits.csv'), ('loao', 'loao_splits.csv'),
                             ('inner', 'inner_splits.csv')]:
        directory = output / name
        files = [directory / 'predictions_linear.csv', directory / 'predictions_tree.csv']
        for script, path in zip(['p3_linear.py', 'p4_tree.py'], files):
            command(ROOT / script, '--placeholder', '--features', output / 'features.csv',
                    '--splits', output / split_name, '--out', path)
        evaluate(output / 'features.csv', output / split_name, files, directory / 'evaluation')
        metadata = json.loads((directory / 'evaluation/metadata.json').read_text())
        assert metadata['synthetic_only'] and not metadata['test_unlocked']
        assert not metadata['classification_models_missing_probabilities']
        audit = p5.read_csv(directory / 'evaluation/comparison_audit.csv')
        metrics = p5.read_csv(directory / 'evaluation/metrics.csv')
        classification = p5.read_csv(directory / 'evaluation/classification_metrics.csv')
        assert len({r['model'] for r in audit}) == 10
        assert all(int(r['dropped_n']) == 0 and r['eligible_n'] == r['common_n'] for r in audit)
        assert {r['horizon'] for r in metrics} == {'5', '15', '30'}
        assert len(classification) == len(metrics)
        summary[name] = {'evaluated_predictions': metadata['evaluated_n'], 'models': 10,
                         'regression_groups': len(metrics), 'classification_groups': len(classification),
                         'test_unlocked': False, 'placeholder_only': True}
    (output / 'integration_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print('P5 integration complete. All predictions are placeholders; no final test was evaluated.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='step', required=True)
    demo = sub.add_parser('placeholder', help='build real-data fixture and run all placeholder contracts')
    demo.add_argument('--output', type=Path, default=DEFAULT)
    demo.add_argument('--panel', type=Path, default=ROOT / 'data/panel.csv',
                      help='P1 panel used to pin fixture market history')
    real = sub.add_parser('evaluate', help='evaluate provided files without generating or replacing predictions')
    real.add_argument('--features', type=Path, required=True)
    real.add_argument('--panel', type=Path, help='Full P1 panel for market regimes')
    real.add_argument('--splits', type=Path, required=True)
    real.add_argument('--predictions', type=Path, nargs='+', required=True)
    real.add_argument('--output', type=Path, required=True)
    real.add_argument('--no-plots', action='store_true')
    real.add_argument('--include-test', action='store_true')
    args = parser.parse_args()
    if args.step == 'placeholder':
        placeholder(args.output.resolve(), args.panel.resolve())
    else:
        evaluate(args.features.resolve(), args.splits.resolve(), [p.resolve() for p in args.predictions],
                 args.output.resolve(), not args.no_plots, args.include_test,
                 panel=args.panel.resolve() if args.panel else None)
