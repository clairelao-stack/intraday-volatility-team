import sys
from pathlib import Path
import unittest
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from p3_linear import Preprocessor, check_split, select_features


class RealModelTests(unittest.TestCase):
    def test_volume_normalization_is_frozen_at_training_boundary(self):
        train = pd.DataFrame({'asset': ['A'] * 6, 'x_minute_of_day': [0] * 6,
                              'x_trade_volume': [10., 20., 30., 40., 50., 60.],
                              'x_volume_tod_z': [999.] * 6})
        prep = Preprocessor(['x_trade_volume', 'x_volume_tod_z'], 'pooled').fit(train)
        validation = pd.DataFrame({'asset': ['A', 'A'], 'x_minute_of_day': [0, 0],
                                   'x_trade_volume': [70., 80.], 'x_volume_tod_z': [-999., 999.]})
        before = prep.transform(validation)
        validation.loc[0, 'x_trade_volume'] = 1e6
        validation['x_volume_tod_z'] = -1e6
        np.testing.assert_allclose(prep.transform(validation)[1], before[1])
        expected = (80 - train.x_trade_volume.mean()) / train.x_trade_volume.std()
        self.assertAlmostEqual(prep._fold_features(validation).iloc[1].x_volume_tod_z, expected)

    def test_unseen_asset_uses_finite_training_fallback(self):
        train = pd.DataFrame({'asset': ['A'] * 6, 'x_minute_of_day': [0] * 6,
                              'x_trade_volume': np.arange(10., 70., 10.), 'x_volume_tod_z': [0.] * 6})
        prep = Preprocessor(['x_trade_volume', 'x_volume_tod_z'], 'pooled_id').fit(train)
        held = train.iloc[:1].copy()
        held['asset'] = 'B'
        self.assertTrue(np.isfinite(prep.transform(held)).all())
        self.assertEqual(prep.transform(held)[0, -1], 0)

    def test_loao_still_enforces_temporal_purge(self):
        train = pd.DataFrame({'asset': ['A'], 'timestamp': pd.to_datetime(['2021-05-03T14:00Z']),
                              'horizon': [5], 'target_end': pd.to_datetime(['2021-05-03T14:05Z'])})
        held = train.copy(); held['asset'] = 'B'
        with self.assertRaises(ValueError):
            check_split(train, held, 5, True)

    def test_ablation_removes_only_quote_features(self):
        columns = ['x_ret_1m', 'x_trade_volume', 'x_other_assets_return', 'x_minute_of_day',
                   'x_relative_spread', 'x_midpoint_ret_1m', 'x_quote_volume_imbalance',
                   'x_relative_spread_mean_5m', 'x_relative_spread_std_30m']
        self.assertEqual(select_features(columns, True), columns[:4])


if __name__ == '__main__':
    unittest.main()
