import unittest
import tempfile
from pathlib import Path

import pandas as pd

from p5_full import check_policy, split_batch
from p5_sensitivity import compare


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

    def test_sensitivity_matches_validation_keys_and_uses_strict_event(self):
        columns = ['fold', 'split', 'asset', 'timestamp', 'horizon', 'model',
                   'y_log', 'y_pred_log', 'p_high', 'high_vol_threshold']
        strict = pd.DataFrame([
            ['june', 'validation', 'A', '2021-06-02T15:00:00Z', 30, 'ridge', -3., -3., .9, .02],
            ['june', 'validation', 'A', '2021-06-02T15:01:00Z', 30, 'ridge', -5., -5., .1, .02],
        ], columns=columns)
        relaxed = strict.copy()
        relaxed['high_vol_threshold'] = 1.
        relaxed.loc[2] = relaxed.loc[0]
        relaxed.loc[2, 'asset'] = 'TGP'
        row = compare(strict, relaxed).iloc[0]
        self.assertEqual(row.common_rows, 2)
        self.assertEqual(row.relaxed_rows, 3)
        self.assertEqual(row.relaxed_ap_at_strict_event, 1.)
