import sys
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import p5_classification as cls
import p5_validation_evaluation as p5


class ClassificationTests(unittest.TestCase):
    def test_thresholds_match_p5_and_ignore_validation_targets(self):
        train = pd.DataFrame({'asset': ['A'] * 10 + ['B'] * 10,
                              'y_log': np.log(np.arange(1., 21.) + p5.EPSILON)})
        evaluation = pd.DataFrame({'asset': ['A', 'B', 'UNSEEN'], 'y_log': [0., 0., 0.]})
        expected = [p5.quantile(list(range(1, 11)), .9),
                    p5.quantile(list(range(11, 21)), .9), p5.quantile(list(range(1, 21)), .9)]
        np.testing.assert_allclose(cls.thresholds(train, evaluation), expected)
        evaluation.y_log = [100., 200., 300.]
        np.testing.assert_allclose(cls.thresholds(train, evaluation), expected)

    def test_inner_threshold_uses_only_inner_training(self):
        train = pd.DataFrame({'asset': ['A'] * 20, 'y_log': np.log(np.arange(1., 21.) + p5.EPSILON)})
        inner = train.iloc[:10]
        evaluation = train.iloc[10:]
        self.assertTrue((cls.labels(inner, evaluation) == 1).all())
        self.assertFalse((cls.labels(train, evaluation) == 1).all())

    def test_probability_models_learn_feature_signal(self):
        x = np.arange(-20., 20.).reshape(-1, 1)
        y = (x[:, 0] > 0).astype(int)
        for family, params in [('ridge', {'C': 1}), ('lasso', {'C': 1}),
                               ('xgboost', {'n_estimators': 20, 'max_depth': 2, 'learning_rate': .1})]:
            p = cls.fit_probability(family, params, x, y, np.array([[-15.], [15.]]))
            self.assertLess(p[0], p[1])
            self.assertTrue(((p >= 0) & (p <= 1)).all())

    def test_single_class_fallback_is_empirical(self):
        x = np.arange(10.).reshape(-1, 1)
        for label in (0, 1):
            p = cls.fit_probability('ridge', {'C': 1}, x, np.full(10, label), x[:2])
            np.testing.assert_array_equal(p, [label, label])

    def test_predictions_do_not_use_validation_labels(self):
        times = pd.date_range('2021-05-03', periods=80, freq='min', tz='UTC')
        train = pd.DataFrame({'asset': ['A'] * 80, 'timestamp': times,
                              'target_end': times + pd.Timedelta(minutes=5),
                              'y_log': np.sin(np.arange(80)),
                              'x_signal': np.cos(np.arange(80))})
        evaluation = train.iloc[:4].copy()
        before, _ = cls.train_probability(train, evaluation, ['x_signal'], 'pooled', 'ridge')
        evaluation.y_log = 1000
        after, _ = cls.train_probability(train, evaluation, ['x_signal'], 'pooled', 'ridge')
        np.testing.assert_array_equal(before, after)

    def test_shared_fold_preprocessing_preserves_predictions(self):
        times = pd.date_range('2021-05-03', periods=80, freq='min', tz='UTC')
        train = pd.DataFrame({'asset': ['A'] * 80, 'timestamp': times,
                              'target_end': times + pd.Timedelta(minutes=5),
                              'y_log': np.sin(np.arange(80)),
                              'x_signal': np.cos(np.arange(80))})
        evaluation = train.iloc[-4:].copy()
        families = ('ridge', 'lasso', 'xgboost')
        separate = {family: cls.train_probability(train, evaluation, ['x_signal'], 'pooled', family)
                    for family in families}
        original_fit = cls.linear.Preprocessor.fit
        fit_calls = []

        def counting_fit(preprocessor, rows):
            fit_calls.append(len(rows))
            return original_fit(preprocessor, rows)

        with patch.object(cls.linear.Preprocessor, 'fit', counting_fit):
            shared = cls.train_probabilities(train, evaluation, ['x_signal'], 'pooled', families)
        self.assertEqual(len(fit_calls), len(list(cls.linear.temporal_cv(train))) + 1)
        for family in families:
            np.testing.assert_array_equal(shared[family][0], separate[family][0])
            self.assertEqual(shared[family][1], separate[family][1])

    def test_missing_probability_keys_fail(self):
        row = dict(model='ridge_pooled', fold='fold_1', split='validation',
                   asset='A', timestamp='2021-01-01', horizon=5)
        regression = pd.DataFrame([row])
        probabilities = pd.DataFrame([dict(row, asset='B', p_high=.1)])
        with self.assertRaisesRegex(ValueError, 'keys differ'):
            cls.attach_probabilities(regression, probabilities)

    def test_probability_alignment_preserves_regression(self):
        rows = [dict(model='ridge_pooled', fold='fold_1', split='validation',
                     asset=asset, timestamp='2021-01-01', horizon=5) for asset in ('A', 'B')]
        regression = pd.DataFrame([dict(row, y_pred_log=value) for row, value in zip(rows, [1., 2.])])
        probabilities = pd.DataFrame([dict(row, p_high=value) for row, value in zip(rows, [.1, .2])]).iloc[::-1]
        result = cls.attach_probabilities(regression, probabilities).sort_values('asset')
        np.testing.assert_array_equal(result.y_pred_log, [1., 2.])
        np.testing.assert_allclose(result.p_high, [.1, .2])


if __name__ == '__main__':
    unittest.main()
