import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd

from p5_full import split_batch, summarize
from p5_sensitivity import compare


class FullStudySplitTests(unittest.TestCase):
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

        # TGP cannot train its own model, but it can be predicted from A and B.
        held, coverage = split_batch(data, 'june', 30, held='TGP')
        self.assertEqual(set(held.loc[held.split.eq('train'), 'asset']), {'A', 'B'})
        self.assertEqual(held.loc[held.split.eq('validation'), 'asset'].tolist(), ['TGP'])
        self.assertEqual(coverage.loc[coverage.included_in_comparison, 'asset'].tolist(), ['TGP'])
        self.assertEqual(coverage.set_index('asset').loc['TGP', 'selected_train_rows'], 0)

    def test_summary_keeps_months_separate_and_skips_unfinished_batches(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'inputs.json').write_text(json.dumps({'policy': 'strict'}))
            for month in ('may', 'june'):
                batch = root / 'expanding' / month / 'h5'
                evaluation = batch / 'evaluation'
                evaluation.mkdir(parents=True)
                status = {'synthetic_only': False, 'test_unlocked': False,
                          'classification_models_missing_probabilities': []}
                (batch / 'complete.json').write_text(json.dumps(status))
                rows = pd.DataFrame({'model': ['ridge', 'tree'], 'horizon': 5, 'fold': month,
                                     'split': 'validation', 'group_by': 'overall', 'n': 10})
                errors = [0.2, 0.3] if month == 'may' else [0.5, 0.4]
                rows.assign(rmse_log=errors, mae_log=.1, r2_oos=.2, qlike=.2, spearman=.7).to_csv(
                    evaluation / 'metrics.csv', index=False)
                classes = rows.assign(pr_auc_ap=[.4, .6], recall=.3, probability_threshold=.5, brier=.2, ece=.1)
                classes.iloc[::-1].to_csv(evaluation / 'classification_metrics.csv', index=False)
            (root / 'expanding/may/h15/evaluation').mkdir(parents=True)
            summarize(root)
            result = pd.read_csv(root / 'summary.csv')
            winners = result.loc[result.rmse_rank.eq(1)].set_index('fold')
            self.assertEqual(winners.model.to_dict(), {'may': 'ridge', 'june': 'tree'})
            self.assertEqual(winners.loc['june', 'pr_auc_ap'], .6)
            classes.iloc[:1].to_csv(evaluation / 'classification_metrics.csv', index=False)
            with self.assertRaises(ValueError):
                summarize(root)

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
