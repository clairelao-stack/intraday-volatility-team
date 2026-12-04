import unittest

import pandas as pd

from p5_full import split_batch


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
            add(asset, '2021-06-02 15:00')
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
        held, _ = split_batch(data, 'june', 30, held='A')
        self.assertEqual(set(held.loc[held.split.eq('validation'), 'asset']), {'A'})
        self.assertNotIn('A', set(held.loc[held.split.eq('train'), 'asset']))
