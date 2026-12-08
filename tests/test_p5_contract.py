import copy
import math
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import p5_validation_evaluation as p5
from placeholder_predictions import generate


class ContractTests(unittest.TestCase):
    def setUp(self):
        self.features = p5.check_features(p5.read_csv(ROOT / 'examples/features.csv'))
        self.splits = p5.make_time_split(self.features, '2021-03-03T00:00:00+00:00',
                                        '2021-03-04T00:00:00+00:00')
        self.predictions = generate('linear', self.features, self.splits) + generate('tree', self.features, self.splits)

    def test_all_model_modes_and_metrics(self):
        with tempfile.TemporaryDirectory() as output:
            result = p5.evaluate(self.predictions, self.features, self.splits, output)
        self.assertEqual(len({r['model'] for r in self.predictions}), 10)
        self.assertTrue(result['metadata']['synthetic_only'])
        self.assertFalse(result['metadata']['test_unlocked'])
        self.assertFalse(result['metadata']['classification_models_missing_probabilities'])
        self.assertTrue(result['regression'])
        self.assertTrue(result['classification'])
        self.assertTrue(all(r['r2_oos'] == 0 for r in result['regression'] if r['model'] == 'DEMO_BASELINE'))

    def test_regression_metrics_against_hand_calculation(self):
        rows = [{'y_log': math.log(a + p5.EPSILON), 'y_pred_log': math.log(b + p5.EPSILON),
                 'baseline_pred_log': math.log(b + p5.EPSILON)} for a, b in [(.1, .1), (.4, .2)]]
        result = p5.regression_metrics(rows)
        delta = math.log((.4 + p5.EPSILON) / (.2 + p5.EPSILON))
        self.assertAlmostEqual(result['mae_log'], delta / 2)
        self.assertAlmostEqual(result['rmse_log'], delta / math.sqrt(2))
        self.assertAlmostEqual(result['qlike'], (4 - math.log(4) - 1) / 2)
        self.assertAlmostEqual(result['spearman'], 1)
        self.assertEqual(result['r2_oos'], 0)

    def test_classification_metrics_against_hand_calculation(self):
        rows = [{'y_high': y, 'p_high': p} for y, p in [(1, .9), (0, .8), (1, .2), (0, .1)]]
        metrics, _, _ = p5.classification_metrics(rows)
        self.assertAlmostEqual(metrics['pr_auc_ap'], (1 + 2 / 3) / 2)
        self.assertAlmostEqual(metrics['recall'], .5)
        self.assertAlmostEqual(metrics['precision'], .5)
        self.assertAlmostEqual(metrics['brier'], .325)

    def test_validation_truth_cannot_change_placeholder_predictions(self):
        changed = copy.deepcopy(self.features)
        validation = {p5.row_key(s) for s in self.splits if s['split'] == 'validation'}
        for row in changed:
            if p5.row_key(row) in validation:
                row['y_log'] += .7
                row['rv'] = math.exp(row['y_log']) - p5.EPSILON
        before = generate('linear', self.features, self.splits)
        after = generate('linear', changed, self.splits)
        self.assertEqual([(r['y_pred_log'], r['p_high'], r['high_vol_threshold']) for r in before],
                         [(r['y_pred_log'], r['p_high'], r['high_vol_threshold']) for r in after])

    def test_duplicate_prediction_rejected(self):
        with self.assertRaises(ValueError):
            p5.align_predictions(self.predictions + [self.predictions[0]], self.features, self.splits)

    def test_truth_mismatch_rejected(self):
        self.predictions[0]['y_log'] += .1
        with self.assertRaises(ValueError):
            p5.align_predictions(self.predictions, self.features, self.splits)

    def test_wrong_target_end_rejected(self):
        self.predictions[0]['target_end'] = '2021-03-03T23:59:00+00:00'
        with self.assertRaises(ValueError):
            p5.align_predictions(self.predictions, self.features, self.splits)

    def test_train_prediction_rejected(self):
        self.predictions[0]['split'] = 'train'
        with self.assertRaises(ValueError):
            p5.align_predictions(self.predictions, self.features, self.splits)

    def test_missing_model_horizon_rejected(self):
        rows = [r for r in self.predictions if not (r['model'] == 'DEMO_BASELINE' and r['horizon'] == 5)]
        with self.assertRaises(ValueError):
            p5.align_predictions(rows, self.features, self.splits)

    def test_common_sample_audited(self):
        aligned, audit = p5.align_predictions(self.predictions[1:], self.features, self.splits)
        self.assertLess(len(aligned), len(self.predictions))
        self.assertTrue(any(r['dropped_n'] > 0 for r in audit))

    def test_invalid_probability_rejected(self):
        self.predictions[0]['p_high'] = 1.1
        with tempfile.TemporaryDirectory() as output, self.assertRaises(ValueError):
            p5.evaluate(self.predictions, self.features, self.splits, output)

    def test_wrong_training_threshold_rejected(self):
        self.predictions[0]['high_vol_threshold'] *= 2
        with tempfile.TemporaryDirectory() as output, self.assertRaises(ValueError):
            p5.evaluate(self.predictions, self.features, self.splits, output)

    def test_insufficient_gap_rejected(self):
        with self.assertRaises(ValueError):
            p5.make_time_split(self.features, '2021-03-03T00:00:00+00:00',
                              '2021-03-04T00:00:00+00:00', gap_minutes=0)

    def test_future_label_in_train_rejected(self):
        train_key = next(p5.row_key(r) for r in self.splits if r['split'] == 'train')
        for row in self.features:
            if p5.row_key(row) == train_key:
                row['target_end'] = '2021-03-04T00:00:00+00:00'
        with self.assertRaises(ValueError):
            p5.validate_splits(self.features, self.splits)

    def test_final_test_requires_explicit_unlock(self):
        splits = [dict(r, split='test' if r['split'] == 'validation' else 'train') for r in self.splits]
        predictions = [dict(r, split='test') for r in self.predictions]
        with self.assertRaises(ValueError):
            p5.align_predictions(predictions, self.features, splits)
        aligned, _ = p5.align_predictions(predictions, self.features, splits, include_test=True)
        self.assertEqual(len(aligned), len(predictions))

    def test_loao_fallback_uses_only_training_assets(self):
        loao = p5.make_loao_splits(self.splits)
        rows = generate('tree', self.features, loao)
        context = p5.training_context(self.features, loao)
        for row in rows:
            self.assertNotIn((row['fold'], row['asset'], row['horizon']), context['thresholds'])
            self.assertEqual(row['high_vol_threshold'], context['pooled_thresholds'][(row['fold'], row['horizon'])])
        p5.validate_splits(self.features, loao)

    def test_market_uses_past_rv_even_without_a_future_label(self):
        # B has history but no future label at validation time. C is held out.
        train, val = '2021-05-03T14:00:00+00:00', '2021-05-04T14:00:00+00:00'
        fold = 'may__loao_C'
        features = [dict(asset=a, timestamp=t, horizon=5, y_log=-5.,
                         target_end=t.replace('14:00:', '14:05:'))
                    for a,t in [('A',train), ('B',train), ('C',val)]]
        splits = [dict(row, fold=fold, split='train' if row['timestamp']==train else 'validation')
                  for row in features]
        history = [dict(asset=a, timestamp=t, horizon=5, baseline_pred_log=math.log(rv+p5.EPSILON))
                   for t in (train,val) for a,rv in [('A',.1),('B',.3),('C',.9)]]
        with tempfile.TemporaryDirectory() as tmp:
            panel = Path(tmp)/'panel.csv'
            p5.write_csv(panel, history)
            context = p5.training_context(features, splits, panel=panel)
        self.assertAlmostEqual(context['market_mean'][fold,5,val], .2)
        self.assertAlmostEqual(context['regimes'][fold,5][0], .2)


if __name__ == '__main__':
    unittest.main()
