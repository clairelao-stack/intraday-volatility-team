"""Synthetic model outputs on real or synthetic inputs, solely for P5 integration.

Never fits Ridge/Lasso/XGBoost. Never uses validation/test labels to predict.
DEMO_ names intentionally activate the existing P5 synthetic-result warnings.
"""
import csv
import math
from pathlib import Path
import p5_validation_evaluation as p5

MODES = ('per_asset', 'pooled', 'pooled_id_normalized')
MODELS = {
    'linear': [('DEMO_BASELINE', 0.0)] +
              [(f'DEMO_{family}_{mode}', shift + i * .015)
               for family, shift in [('RIDGE', .03), ('LASSO', -.03)]
               for i, mode in enumerate(MODES)],
    'tree': [(f'DEMO_XGBOOST_{mode}', -.06 + i * .02) for i, mode in enumerate(MODES)],
}


def demo(family, root, columns=p5.PRED_COLUMNS):
    """Shared implementation of the original standard-library-only P3/P4 demos."""
    owner, model, offset, description = {
        'linear': (3, 'DEMO_LINEAR', .02, 'historical baseline, Ridge, and Lasso'),
        'tree': (4, 'DEMO_TREE', -.02, 'XGBoost'),
    }[family]
    with (root / 'examples/features.csv').open(newline='') as handle:
        features = list(csv.DictReader(handle))
    with (root / 'examples/splits.csv').open(newline='') as handle:
        splits = list(csv.DictReader(handle))
    key = lambda row: (row['asset'], row['timestamp'], row['horizon'])
    lookup = {key(row): row for row in features}
    predictions = []
    for split in splits:
        if split['split'] != 'validation':
            continue
        row = lookup[key(split)]
        feature_columns = [column for column in row if column.startswith('x_')]
        assert feature_columns and all(math.isfinite(float(row[column])) for column in feature_columns)
        predictions.append({
            'model': model, 'fold': split['fold'], 'split': split['split'],
            **{column: row[column] for column in
               ['asset', 'timestamp', 'horizon', 'target_end', 'y_log', 'baseline_pred_log']},
            'y_pred_log': float(row['baseline_pred_log']) + offset,
        })
    output = root / f'results/demo_predictions_{family}.csv'
    output.parent.mkdir(exist_ok=True)
    with output.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(predictions)
    print(f'P{owner} demo wrote {len(predictions)} simulated predictions to {output}')
    print(f'This demo skips model training ({description}). Use these predictions only to check the interface.')


def generate(family, features, splits):
    features = p5.check_features(features)
    lookup = p5.validate_splits(features, splits)
    context = p5.training_context(features, splits)
    rows = []
    for split in splits:
        if split['split'] != 'validation':
            continue  # No train predictions and no final-test predictions.
        row = lookup[p5.row_key(split)]
        fold, horizon = split['fold'], int(row['horizon'])
        threshold = context['thresholds'].get((fold, row['asset'], horizon),
                                             context['pooled_thresholds'][(fold, horizon)])
        for model, offset in MODELS[family]:
            predicted = p5.number(row['baseline_pred_log']) + offset
            score = max(-30., min(30., 2 * (predicted - math.log(threshold + p5.EPSILON))))
            rows.append({'model': model, 'fold': fold, 'split': 'validation',
                         **{c: row[c] for c in [*p5.KEY, 'target_end', 'y_log', 'baseline_pred_log']},
                         'y_pred_log': predicted, 'p_high': 1 / (1 + math.exp(-score)),
                         'high_vol_threshold': threshold})
    if not rows:
        raise ValueError('No validation rows for placeholder generation')
    return rows


def run(family, features_path, splits_path, output):
    features = p5.read_csv(features_path, p5.FEATURE_INPUT_COLUMNS)
    splits = p5.read_csv(splits_path)
    rows = generate(family, features, splits)
    p5.write_csv(Path(output), rows, [*p5.PRED_COLUMNS, 'p_high', 'high_vol_threshold'])
    print(f'PLACEHOLDER ONLY: {len(rows):,} predictions / {len(MODELS[family])} model names -> {output}')
