"""P5 的方法与防泄漏测试：python -m unittest test_p5 -v"""
import copy
import math
import random
import tempfile
import unittest
from pathlib import Path
import p5_validation_evaluation as p5


class P5Tests(unittest.TestCase):
    def setUp(self):
        self.features = p5.check_features(p5.read_csv(p5.ROOT / "examples/features.csv"))
        self.splits = p5.make_time_split(self.features, "2021-03-03T00:00:00Z", "2021-03-04T00:00:00Z", fold="demo_1")
        self.predictions = p5.read_csv(p5.ROOT / "examples/predictions.csv")

    def test_aware_time_and_dst(self):
        self.assertEqual(p5.parse_time("2021-03-15T09:30:00-04:00"), p5.parse_time("2021-03-15T13:30:00Z"))
        self.assertEqual(p5.time_bucket("2021-03-15T13:30:00Z"), "open_0930_1030")
        with self.assertRaises(ValueError): p5.parse_time("2021-03-01T10:00:00")

    def test_duplicate_key_and_bad_label_rejected(self):
        with self.assertRaises(ValueError): p5.check_features(self.features + [self.features[0]])
        source = copy.deepcopy(self.features); source[0]["rv"] = 99
        with self.assertRaises(ValueError): p5.check_features(source)
        source = copy.deepcopy(self.features); source[0]["target_end"] = "2021-03-01T15:06:00Z"
        with self.assertRaises(ValueError): p5.check_features(source)

    def test_close_and_early_close(self):
        row = dict(self.features[0], timestamp="2021-03-01T20:59:00Z", target_end="2021-03-01T21:04:00Z")
        with self.assertRaises(ValueError): p5.check_features([row])
        row = dict(self.features[0], session_close="2021-03-01T15:04:00Z")
        with self.assertRaises(ValueError): p5.check_features([row])

    def test_gap_uses_clock_minutes_and_purges_target_end(self):
        rows=[]
        template=self.features[0]
        for minute in (0,5,25,29,30,35,55):
            timestamp=p5.parse_time("2021-03-03T15:00:00Z")+p5.timedelta(minutes=minute)
            rows.append(dict(template,timestamp=timestamp.isoformat(),target_end=(timestamp+p5.timedelta(minutes=5)).isoformat()))
        splits=p5.make_time_split(rows,"2021-03-03T15:30:00Z","2021-03-03T16:00:00Z",gap_minutes=5)
        train=[r for r in splits if r["split"]=="train"]
        self.assertEqual({p5.parse_time(r['timestamp']).minute for r in train},{0,5})
        self.assertNotIn(55,{p5.parse_time(r['timestamp']).minute for r in splits})
        with self.assertRaises(ValueError): p5.make_time_split(self.features,"2021-03-03T00:00:00Z","2021-03-04T00:00:00Z",gap_minutes=5)

    def test_expanding_and_final_test(self):
        splits=p5.make_expanding_splits(self.features,[("2021-03-02T00:00:00Z","2021-03-03T00:00:00Z"),("2021-03-03T00:00:00Z","2021-03-04T00:00:00Z")])
        count=lambda fold:sum(r['fold']==fold and r['split']=='train' for r in splits)
        self.assertGreater(count('fold_2'),count('fold_1'))
        final=p5.make_expanding_splits(self.features,[("2021-03-03T00:00:00Z","2021-03-04T00:00:00Z")],final_test=("2021-03-04T00:00:00Z","2021-03-05T00:00:00Z"))
        self.assertTrue(any(r['split']=='test' for r in final))
        with self.assertRaises(ValueError): p5.make_expanding_splits(self.features,[("2021-03-03T00:00:00Z","2021-03-04T00:00:00Z")],final_test=("2021-03-03T00:00:00Z","2021-03-05T00:00:00Z"))

    def test_inner_only_uses_outer_train(self):
        inner=p5.make_inner_splits(self.features,self.splits,n_splits=1)
        outer_train={p5.row_key(r) for r in self.splits if r['split']=='train'}
        self.assertTrue(all(p5.row_key(r) in outer_train for r in inner))
        with self.assertRaises(ValueError): p5.make_inner_splits(self.features,self.splits,n_splits=3)

    def test_loao_removes_held_asset_and_preserves_time(self):
        loao=p5.make_loao_splits(self.splits)
        p5.validate_splits(self.features,loao)
        for fold in {r['fold'] for r in loao}:
            train={r['asset'] for r in loao if r['fold']==fold and r['split']=='train'}
            evaluation={r['asset'] for r in loao if r['fold']==fold and r['split']!='train'}
            self.assertFalse(train & evaluation)

    def test_external_split_leakage_rejected(self):
        tampered=copy.deepcopy(self.splits)
        for row in tampered:
            if row['split']=='validation': row['split']='train'; break
        with self.assertRaises(ValueError): p5.validate_splits(self.features,tampered)

    def test_metrics_perfect_baseline_and_worse_than_baseline(self):
        rows=[{'y_log':-5.,'y_pred_log':-5.,'baseline_pred_log':-4.}, {'y_log':-4.,'y_pred_log':-4.,'baseline_pred_log':-3.}]
        m=p5.regression_metrics(rows)
        self.assertEqual((m['mae_log'],m['rmse_log'],m['r2_oos'],m['qlike'],m['spearman']),(0.,0.,1.,0.,1.))
        rows[0]['y_pred_log']=rows[0]['baseline_pred_log'];rows[1]['y_pred_log']=rows[1]['baseline_pred_log']
        self.assertEqual(p5.regression_metrics(rows)['r2_oos'],0)
        rows[0]['y_pred_log']=1.;rows[1]['y_pred_log']=2.
        self.assertLess(p5.regression_metrics(rows)['r2_oos'],0)

    def test_qlike_variance_scale_hand_calculation(self):
        row={'y_log':math.log(2+p5.EPSILON),'y_pred_log':math.log(1+p5.EPSILON),'baseline_pred_log':0.}
        self.assertAlmostEqual(p5.regression_metrics([row])['qlike'],4-math.log(4)-1)

    def test_zero_variance_and_undefined_metrics(self):
        row={'y_log':math.log(p5.EPSILON),'y_pred_log':math.log(p5.EPSILON),'baseline_pred_log':math.log(p5.EPSILON)}
        m=p5.regression_metrics([row])
        self.assertEqual(m['qlike'],0);self.assertEqual(m['actual_variance_floored'],1)
        self.assertIsNone(m['r2_oos']);self.assertIsNone(m['spearman'])
        with self.assertRaises(ValueError): p5.regression_metrics([dict(row,y_pred_log=math.nan)])

    def test_spearman_ties_and_constant(self):
        self.assertAlmostEqual(p5.spearman([1,1,3],[1,2,3]),math.sqrt(3)/2)
        self.assertEqual(p5.spearman([1,2,3],[3,2,1]),-1)
        self.assertIsNone(p5.spearman([1,1],[2,3]))

    def test_average_precision_ties_and_recall_hand_calculation(self):
        rows=[{'y_high':y,'p_high':p} for y,p in [(1,.9),(0,.8),(1,.8),(0,.1)]]
        m,calibration,_=p5.classification_metrics(rows,probability_threshold=.85)
        self.assertAlmostEqual(m['pr_auc_ap'],5/6)
        self.assertEqual(m['recall'],.5)
        self.assertEqual(sum(r['n'] for r in calibration),4)
        m,_,_=p5.classification_metrics([{'y_high':0,'p_high':1.},{'y_high':0,'p_high':0.}])
        self.assertIsNone(m['pr_auc_ap']);self.assertIsNone(m['recall'])
        with self.assertRaises(ValueError): p5.classification_metrics([{'y_high':1.5,'p_high':.5}])

    def test_probability_bounds_and_calibration_endpoints(self):
        with self.assertRaises(ValueError):p5.classification_metrics([{'y_high':1,'p_high':1.01}])
        metrics,binned,_=p5.classification_metrics([{'y_high':0,'p_high':0.},{'y_high':1,'p_high':1.}])
        self.assertEqual(metrics['ece'],0);self.assertEqual(metrics['brier'],0)
        self.assertEqual(len(binned),2)

    def test_thresholds_and_regime_cutoffs_ignore_future_labels(self):
        before=p5.training_context(self.features,self.splits)
        source=copy.deepcopy(self.features)
        for row in source:
            if p5.parse_time(row['timestamp'])>=p5.parse_time('2021-03-03T00:00:00Z'):
                row['y_log']=10;row['x_past_log_rv']=5
        after=p5.training_context(source,self.splits)
        self.assertEqual(before['thresholds'],after['thresholds'])
        self.assertEqual(before['regimes'],after['regimes'])

    def test_loao_thresholds_use_training_fallback(self):
        splits=p5.make_loao_splits(self.splits)
        context=p5.training_context(self.features,splits)
        row=next(dict(r,model='M',fold='demo_1__loao_SYNTH_A',split='validation',y_pred_log=r['y_log']) for r in self.features if r['asset']=='SYNTH_A' and r['timestamp'].startswith('2021-03-03'))
        attached=p5.attach_context([row],context)[0]
        self.assertEqual(attached['threshold_source'],'pooled_train_unseen_asset')
        source=copy.deepcopy(self.features)
        for r in source:
            if r['asset']=='SYNTH_A':r['x_past_log_rv']=5
        changed=p5.training_context(source,splits)
        self.assertEqual(context['regimes'][('demo_1__loao_SYNTH_A',5)],changed['regimes'][('demo_1__loao_SYNTH_A',5)])

    def test_prediction_alignment_is_key_based_and_reports_common_cohort(self):
        predictions=list(reversed(self.predictions))
        removed=predictions.pop()
        rows,audit=p5.align_predictions(predictions,self.features,self.splits)
        self.assertEqual(len(rows),len(self.predictions)-2)
        self.assertEqual(sum(r['dropped_n'] for r in audit),1)
        self.assertTrue(all('eligible_n' in r for r in audit))

    def test_tampered_labels_baselines_and_duplicate_predictions_rejected(self):
        for field in ('y_log','baseline_pred_log'):
            predictions=copy.deepcopy(self.predictions);predictions[0][field]='99'
            with self.assertRaises(ValueError):p5.align_predictions(predictions,self.features,self.splits)
        with self.assertRaises(ValueError):p5.align_predictions(self.predictions+[self.predictions[0]],self.features,self.splits)

    def test_final_test_locked_until_explicitly_unlocked(self):
        splits=p5.make_time_split(self.features,'2021-03-04T00:00:00Z','2021-03-05T00:00:00Z',fold='final_test',evaluation_split='test')
        row=next(r for r in self.features if r['timestamp'].startswith('2021-03-04'))
        predictions=[dict(row,model='M',fold='final_test',split='test',y_pred_log=row['y_log'])]
        with self.assertRaises(ValueError):p5.align_predictions(predictions,self.features,splits)
        self.assertEqual(len(p5.align_predictions(predictions,self.features,splits,include_test=True)[0]),1)

    def test_partial_probability_and_wrong_class_threshold_rejected(self):
        context=p5.training_context(self.features,self.splits)
        rows=p5.attach_context(p5.align_predictions(self.predictions,self.features,self.splits)[0],context)
        rows[0]['p_high']=.5
        with self.assertRaises(ValueError):p5.grouped_results(rows)
        source=[dict(self.predictions[0],high_vol_threshold=99)]
        with self.assertRaises(ValueError):p5.attach_context(source,context)

    def test_evaluate_writes_all_outputs_without_probabilities(self):
        with tempfile.TemporaryDirectory() as folder:
            result=p5.evaluate(self.predictions,self.features,self.splits,folder)
            self.assertTrue((Path(folder)/'metrics.csv').exists())
            self.assertTrue((Path(folder)/'training_thresholds.csv').exists())
            self.assertEqual(result['classification'],[])
            self.assertEqual(len(result['metadata']['classification_models_missing_probabilities']),2)

    def test_reference_libraries_when_available(self):
        try:
            from scipy.stats import spearmanr
            from sklearn.metrics import average_precision_score, mean_absolute_error, mean_squared_error, brier_score_loss
        except ImportError:
            self.skipTest('可选 scipy/sklearn 对照；核心测试仍可只用标准库运行')
        rng=random.Random(4500)
        for _ in range(10):
            actual=[rng.choice([1.,2.,3.,4.]) for _ in range(40)]
            predicted=[rng.choice([1.,2.,3.]) for _ in actual]
            self.assertAlmostEqual(p5.spearman(actual,predicted),spearmanr(actual,predicted).statistic)
            labels=[rng.randrange(2) for _ in actual]
            probabilities=[rng.choice([0.,.1,.5,.8,1.]) for _ in actual]
            m,_,_=p5.classification_metrics([{'y_high':y,'p_high':p} for y,p in zip(labels,probabilities)])
            self.assertAlmostEqual(m['pr_auc_ap'],average_precision_score(labels,probabilities))
            self.assertAlmostEqual(m['brier'],brier_score_loss(labels,probabilities))
            rows=[{'y_log':-a,'y_pred_log':-p,'baseline_pred_log':0.} for a,p in zip(actual,predicted)]
            metrics=p5.regression_metrics(rows)
            self.assertAlmostEqual(metrics['mae_log'],mean_absolute_error(actual,predicted))
            self.assertAlmostEqual(metrics['rmse_log'],math.sqrt(mean_squared_error(actual,predicted)))


if __name__=='__main__':
    unittest.main()
