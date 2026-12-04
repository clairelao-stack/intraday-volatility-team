"""Local P5 development setup; uses existing P5 checks and metrics unchanged."""
import argparse
import csv
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / 'results/.matplotlib'))
os.environ.setdefault('XDG_CACHE_HOME', str(ROOT / 'results/.cache'))
os.environ.setdefault('MPLBACKEND', 'Agg')
HORIZONS = (5, 15, 30)


def prepare():
    import numpy as np
    import pandas as pd
    import p5_validation_evaluation as p5
    output = ROOT / 'data/p5'
    output.mkdir(parents=True, exist_ok=True)
    columns = pd.read_csv(ROOT / 'data/features.csv', nrows=0).columns
    metadata = [c for c in p5.FEATURE_INPUT_COLUMNS if c in columns]
    first = {h: True for h in HORIZONS}
    counts = {h: 0 for h in HORIZONS}
    for chunk in pd.read_csv(ROOT / 'data/features.csv', chunksize=100000):
        xcols = [c for c in chunk if c.startswith('x_')]
        if np.isinf(chunk[xcols].to_numpy()).any():
            raise ValueError('Features contain infinity')
        if not chunk[['target_end', 'rv', 'y_log', 'baseline_pred_log']].notna().all().all():
            raise ValueError('Rebuild features with --model-ready')
        for h in HORIZONS:
            rows = chunk.loc[chunk.horizon == h, metadata]
            if rows.empty:
                continue
            rows.to_csv(output / f'features_h{h}.csv', mode='w' if first[h] else 'a',
                        header=first[h], index=False)
            first[h] = False
            counts[h] += len(rows)
    if not all(counts.values()):
        raise ValueError('Missing horizon')
    print(f'Prepared P5 metadata (all 17 assets, without model feature columns): {counts}', flush=True)


def splits(start, end):
    # Process one horizon at a time to bound memory on a laptop.
    for h in HORIZONS:
        subprocess.run([sys.executable, str(ROOT / 'p5_validation_evaluation.py'),
                        'splits', '--features', str(ROOT / f'data/p5/features_h{h}.csv'),
                        '--window', start, end, '--gap', '30',
                        '--output', str(ROOT / f'results/p5_local/h{h}')], check=True, cwd=ROOT)
    # Standard handoff paths, for teammates' model loaders.
    for name in ('splits.csv', 'split_counts.csv', 'training_thresholds.csv', 'market_regime_cutoffs.csv'):
        with (ROOT / 'results' / name).open('w', newline='') as target:
            writer = None
            for h in HORIZONS:
                with (ROOT / f'results/p5_local/h{h}' / name).open(newline='') as source:
                    reader = csv.DictReader(source)
                    if writer is None:
                        writer = csv.DictWriter(target, fieldnames=reader.fieldnames)
                        writer.writeheader()
                    writer.writerows(reader)
    print('Development splits ready. No final test configured or evaluated.', flush=True)


def smoke(start, end):
    import p5_validation_evaluation as p5
    output = ROOT / 'results/p5_smoke'
    features = p5.check_features(p5.read_csv(ROOT / 'data/p5/features_h5.csv',
                                predicate=lambda r: r['asset'] == 'TSLA'))
    split_rows = p5.make_expanding_splits(features, [(start, end)], gap_minutes=30)
    lookup = {p5.row_key(r): r for r in features}
    predictions = []
    for split in split_rows:
        if split['split'] != 'validation':
            continue
        row = lookup[p5.row_key(split)]
        predictions.append({'model': 'historical_baseline_smoke', 'fold': split['fold'],
                            'split': split['split'], **{c: row[c] for c in
                            [*p5.KEY, 'target_end', 'y_log', 'baseline_pred_log']},
                            'y_pred_log': row['baseline_pred_log']})
    p5.write_csv(output / 'predictions.csv', predictions, p5.PRED_COLUMNS)
    p5.write_csv(output / 'splits.csv', split_rows, p5.SPLIT_COLUMNS)
    result = p5.evaluate(predictions, features, split_rows, output, plots=True)
    overall = [r for r in result['regression'] if r['group_by'] == 'overall']
    assert overall and all(abs(r['r2_oos']) < 1e-12 for r in overall)
    print(f'Real baseline smoke test passed: {len(predictions):,} TSLA H5 validation predictions.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('step', choices=['prepare', 'splits', 'smoke', 'all'])
    parser.add_argument('--start', default='2021-05-01T00:00:00-04:00')
    parser.add_argument('--end', default='2021-06-01T00:00:00-04:00')
    args = parser.parse_args()
    if args.step in ('prepare', 'all'):
        prepare()
    if args.step in ('splits', 'all'):
        splits(args.start, args.end)
    if args.step in ('smoke', 'all'):
        smoke(args.start, args.end)
