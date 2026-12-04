"""Compare strict and relaxed predictions on the same validation keys."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

KEY = ['fold', 'split', 'asset', 'timestamp', 'horizon']
FIELDS = [*KEY, 'model', 'y_log', 'y_pred_log', 'p_high', 'high_vol_threshold']
EPSILON = 1e-8


def predictions(batch):
    files = sorted(batch.glob('*/*_classified.csv'))
    if not files or not (batch / 'complete.json').exists():
        raise ValueError(f'Missing audited results: {batch}')
    rows = pd.concat([pd.read_csv(path, usecols=FIELDS) for path in files], ignore_index=True)
    if not rows.split.eq('validation').all() or not rows.p_high.between(0, 1).all():
        raise ValueError('Expected validation rows with complete probabilities')
    if rows.duplicated([*KEY, 'model']).any():
        raise ValueError('Duplicate prediction keys')
    return rows


def compare(strict, relaxed):
    if set(strict.model) != set(relaxed.model):
        raise ValueError('Strict and relaxed model configurations differ')
    common = strict.merge(relaxed, on=[*KEY, 'model'], suffixes=('_strict', '_relaxed'),
                          validate='one_to_one')
    if common.empty or not np.allclose(common.y_log_strict, common.y_log_relaxed, rtol=1e-9, atol=1e-9):
        raise ValueError('No common validation rows or realized labels differ on matched rows')
    result = []
    for model, rows in common.groupby('model'):
        rv = (np.exp(rows.y_log_strict) - EPSILON).clip(lower=0)
        # Compare both classifiers against the same strict-training event definition.
        event = rv > rows.high_vol_threshold_strict
        record = {'model': model, 'common_rows': len(rows), 'common_assets': rows.asset.nunique(),
                  'strict_rows': int(strict.model.eq(model).sum()),
                  'relaxed_rows': int(relaxed.model.eq(model).sum()),
                  'strict_event_rate': event.mean()}
        for policy in ('strict', 'relaxed'):
            record[f'{policy}_rmse_log'] = np.sqrt(np.mean((rows[f'y_pred_log_{policy}'] - rows.y_log_strict)**2))
            record[f'{policy}_ap_at_strict_event'] = (
                average_precision_score(event, rows[f'p_high_{policy}']) if event.any() else np.nan)
        result.append(record)
    return pd.DataFrame(result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--strict', required=True, type=Path)
    parser.add_argument('--relaxed', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    table = compare(predictions(args.strict), predictions(args.relaxed))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False)
    print(table.round(5).to_string(index=False))
