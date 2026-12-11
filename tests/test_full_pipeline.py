import unittest
import tempfile
from pathlib import Path

import pandas as pd

from p5_full import WINDOWS, batch_scores, check_policy, split_batch, time_rows


class FullStudySplitTests(unittest.TestCase):
    def test_external_labels_and_features_must_match_policy(self):
        times = pd.date_range('2021-05-03 14:00', periods=13, freq='min', tz='UTC')
        rows = pd.DataFrame({'asset': 'A', 'horizon': 5, 'timestamp': times,
                             'trade_close': 100., 'target_end': times.to_series().shift(-5).array,
                             'baseline_pred_log': -5.})
        rows.loc[6, 'trade_close'] = None
        rows['rv'] = 0.
        rows['y_log'] = -18.42068074
        rows.loc[8:, ['rv', 'y_log']] = None
        with tempfile.TemporaryDirectory() as tmp:
            panel, features = Path(tmp)/'panel.csv', Path(tmp)/'features.csv'
            rows.to_csv(panel, index=False)
            rows.iloc[:8].to_csv(features, index=False)
            check_policy(panel, features, 'relaxed', [5])
            with self.assertRaisesRegex(ValueError, 'strict'):
                check_policy(panel, None, 'strict', [5])
            rows.loc[1:6, ['target_end', 'rv', 'y_log']] = None
            rows.to_csv(panel, index=False)
            check_policy(panel, None, 'strict', [5])
            with self.assertRaisesRegex(ValueError, 'relaxed'):
                check_policy(panel, None, 'relaxed', [5])
            with self.assertRaisesRegex(ValueError, 'P2 features'):
                check_policy(panel, features, 'strict', [5])

    def test_purged_comparison_excludes_sparse_validation_asset_and_july(self):
        rows = []
        def add(asset, stamp):
            timestamp = pd.Timestamp(stamp, tz='UTC')
            rows.append({'asset': asset, 'timestamp': timestamp, 'horizon': 30,
                         'target_end': timestamp + pd.Timedelta(minutes=30)})
        for asset in ('A', 'B'):
            for day in range(1, 9):
                add(asset, f'2021-05-{day:02d} 15:00')
            add(asset, '2021-05-09 15:01')
            add(asset, '2021-06-02 15:01')
            add(asset, '2021-07-02 15:00')
        add('TGP', '2021-05-03 15:00')
        add('TGP', '2021-06-02 15:00')
        add('A', '2021-06-01 03:30')  # Label ends exactly at the validation cut.
        data = pd.DataFrame(rows)
        split, coverage = split_batch(data, 'june', 30)
        self.assertEqual(set(split.loc[split.split.eq('validation'), 'asset']), {'A', 'B'})
        self.assertIn('TGP', set(split.loc[split.split.eq('train'), 'asset']))
        self.assertFalse(coverage.set_index('asset').loc['TGP', 'included_in_comparison'])
        self.assertLess(split.timestamp.max(), pd.Timestamp('2021-07-01T04:00Z'))
        self.assertNotIn(pd.Timestamp('2021-06-01T03:30Z'), set(split.timestamp))
        sampled, sample_coverage = split_batch(data, 'june', 30, train_stride=10)
        self.assertTrue(sampled.loc[sampled.split.eq('train'), 'timestamp'].dt.minute.eq(0).all())
        pd.testing.assert_series_equal(
            sampled.loc[sampled.split.eq('validation'), 'timestamp'].reset_index(drop=True),
            split.loc[split.split.eq('validation'), 'timestamp'].reset_index(drop=True))
        self.assertEqual(sample_coverage.set_index('asset').loc['A', 'selected_train_rows'], 8)
        held, _ = split_batch(data, 'june', 30, held='A')
        self.assertEqual(set(held.loc[held.split.eq('validation'), 'asset']), {'A'})
        self.assertNotIn('A', set(held.loc[held.split.eq('train'), 'asset']))

    def test_march_and_april_use_only_prior_training_months(self):
        self.assertEqual(list(WINDOWS), ['march', 'april', 'may', 'june'])
        times = pd.to_datetime(['2021-02-26 15:00', '2021-03-15 15:00',
                                '2021-04-05 15:00', '2021-05-03 15:00'], utc=True)
        rows = pd.DataFrame({'horizon': 5, 'timestamp': times,
                             'target_end': times + pd.Timedelta(minutes=5)})
        for index, month in enumerate(['march', 'april'], start=1):
            train, validation = time_rows(rows, month, 5)
            self.assertEqual(list(train.index), list(range(index)))
            self.assertEqual(list(validation.index), [index])

    def test_gap5_checks_the_whole_run_even_at_a_window_edge(self):
        times = pd.date_range("2021-03-15 14:00", periods=30, freq="min", tz="UTC")
        bars = pd.DataFrame({"asset": "A", "timestamp": times, "horizon": 5,
                             "trade_close": 100., "target_end": times + pd.Timedelta(minutes=5),
                             "rv": 0., "y_log": -18.42, "baseline_pred_log": -5.})
        bars.loc[5:9, "trade_close"] = None     # Five consecutive minutes are allowed.
        bars.loc[17:22, "trade_close"] = None   # Even a window ending at 17 is invalid.
        labels = ["target_end", "rv", "y_log"]
        bars.loc[12:22, labels] = None
        bars.loc[25:, labels] = None
        with tempfile.TemporaryDirectory() as tmp:
            panel = Path(tmp) / "panel.csv"
            bars.to_csv(panel, index=False)
            check_policy(panel, None, "gap5", [5])
            bars.loc[12, labels] = [times[17], 0., -18.42]
            bars.to_csv(panel, index=False)
            with self.assertRaisesRegex(ValueError, "gap5"):
                check_policy(panel, None, "gap5", [5])

    def test_loao_keeps_linear_regressions_and_requires_xgboost_probabilities(self):
        skipped = ['ridge_pooled', 'lasso_pooled', 'ridge_pooled_id', 'lasso_pooled_id']
        classified = ['historical_baseline', 'xgboost_pooled', 'xgboost_pooled_id']
        status = dict(test_unlocked=False, synthetic_only=False,
                      classification_scope='loao_xgb_classification_only_v1',
                      classification_models_missing_probabilities=skipped)
        rows = pd.DataFrame(dict(model=classified + skipped, fold='april__loao_A',
                                 split='validation', horizon=5, group_by='overall', n=10))
        with tempfile.TemporaryDirectory() as tmp:
            batch = Path(tmp)
            dest = batch / 'evaluation'
            dest.mkdir()
            rows.assign(input_n=10, eligible_n=10, common_n=10, dropped_n=0).to_csv(
                dest / 'comparison_audit.csv', index=False)
            rows.assign(rmse_log=0.5).to_csv(dest / 'metrics.csv', index=False)
            cls = rows.loc[rows.model.isin(classified)].assign(brier=0.1)
            cls.to_csv(dest / 'classification_metrics.csv', index=False)
            scores = batch_scores(batch, 'loao', 'full', status).set_index('model')
            self.assertTrue(scores.loc[skipped, 'classification_status'].eq('not_run_logistic').all())
            self.assertTrue(scores.loc[skipped, 'brier'].isna().all())
            self.assertTrue(scores.loc[skipped, 'rmse_log'].eq(0.5).all())
            cls.iloc[:-1].to_csv(dest / 'classification_metrics.csv', index=False)
            with self.assertRaisesRegex(ValueError, 'classification coverage'):
                batch_scores(batch, 'loao', 'full', status)

    def test_july_can_attach_baseline_without_fitting_logistic_models(self):
        from unittest.mock import patch
        import p5_classification as classification

        times = pd.to_datetime(['2021-06-01 14:00', '2021-06-01 14:01', '2021-07-01 14:00'], utc=True)
        data = pd.DataFrame(dict(asset='A', timestamp=times, horizon=5, fold='final_test',
                                 target_end=times + pd.Timedelta(minutes=5), y_log=[-6., -4., -5.],
                                 split=['train', 'train', 'test'], _role=['train', 'train', 'test']))
        rows = pd.DataFrame(dict(model=['historical_baseline', 'ridge_pooled', 'lasso_pooled'],
                                 asset='A', timestamp=times[-1], horizon=5, fold='final_test',
                                 split='test', y_pred_log=[-5., -4., -6.]))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dest = root / 'final_test/all_features'
            dest.mkdir(parents=True)
            rows.to_csv(dest / 'predictions_linear.csv', index=False)
            with patch.object(classification, 'train_probabilities', side_effect=AssertionError):
                paths = classification.train_files(
                    root, 'final_test', 'splits.csv', families=('linear',), final_test=True,
                    loaded=(data, [], None), skip_logistic=True)
            result = pd.read_csv(paths['linear']).set_index('model')
            self.assertEqual(result.loc['historical_baseline', 'p_high'], 0.5)
            self.assertTrue(result.loc[['ridge_pooled', 'lasso_pooled'], 'p_high'].isna().all())
            self.assertEqual(result.y_pred_log.to_dict(), rows.set_index('model').y_pred_log.to_dict())
