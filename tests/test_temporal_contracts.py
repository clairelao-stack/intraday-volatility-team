import math
import unittest
from datetime import datetime,timedelta
from zoneinfo import ZoneInfo
from intraday.contracts import MinuteBar
from intraday.features.targets import build_targets
from intraday.validation.time_split import split_before
from intraday.evaluation.metrics import log_metrics

NY=ZoneInfo("America/New_York")

def bars(start,n,asset="TEST"):
    return [MinuteBar(asset,start+timedelta(minutes=i),100*math.exp(.01*i)) for i in range(n)]

class TemporalTests(unittest.TestCase):
    def setUp(self):
        self.start=datetime(2021,3,1,9,30,tzinfo=NY)

    def test_forward_target_hand_calculation_and_baseline(self):
        rows=build_targets(bars(self.start,20),5)
        self.assertAlmostEqual(rows[0].rv,math.sqrt(5)*.01)
        self.assertEqual(rows[0].target_end,self.start+timedelta(minutes=5))
        self.assertIsNone(rows[0].baseline_log)
        self.assertAlmostEqual(rows[5].baseline_log,math.log(math.sqrt(5)*.01+1e-8))

    def test_no_gap_or_overnight_targets(self):
        source=bars(self.start,4)+bars(self.start+timedelta(minutes=5),4)
        self.assertEqual(build_targets(source,5),[])
        source=bars(self.start.replace(hour=15,minute=58),2)+bars(self.start+timedelta(days=1),4)
        self.assertEqual(build_targets(source,5),[])

    def test_past_baseline_unchanged_when_future_changes(self):
        source=bars(self.start,20)
        before=build_targets(source,5)[5]
        source[7]=MinuteBar("TEST",source[7].timestamp,source[7].close*1.5)
        after=build_targets(source,5)[5]
        self.assertEqual(before.baseline_log,after.baseline_log)
        self.assertNotEqual(before.rv,after.rv)

    def test_duplicate_naive_and_bad_price_rejected(self):
        for source in ([MinuteBar("X",datetime(2021,3,1,10),100)],
                       [MinuteBar("X",self.start,0)],
                       [MinuteBar("X",self.start,math.nan)],
                       bars(self.start,6)+bars(self.start,1)):
            with self.assertRaises(ValueError):build_targets(source,5)

    def test_regular_close_and_weekend_excluded(self):
        self.assertEqual(build_targets(bars(self.start.replace(hour=15,minute=58),10),5),[])
        saturday=self.start.replace(day=6)
        self.assertEqual(build_targets(bars(saturday,20),5),[])

    def test_shared_cutoff_and_target_purge(self):
        rows=build_targets(bars(self.start,100),5)+build_targets(bars(self.start,100,"OTHER"),5)
        boundary=self.start+timedelta(minutes=50)
        train,valid=split_before(rows,boundary,boundary+timedelta(minutes=30),5)
        self.assertTrue(all(r.timestamp < boundary-timedelta(minutes=5) and r.target_end < boundary for r in train))
        self.assertTrue(all(boundary <= r.timestamp and r.target_end < boundary+timedelta(minutes=30) for r in valid))
        self.assertEqual({r.asset for r in train},{"TEST","OTHER"})
        with self.assertRaises(ValueError):split_before(rows,boundary,boundary+timedelta(minutes=30),4)

    def test_oos_r2_is_relative_to_supplied_baseline(self):
        metric=log_metrics([1.,3.],[1.,3.],[0.,0.])
        self.assertEqual(metric["r2_oos"],1.)
        self.assertIsNone(log_metrics([1.],[1.],[1.])["r2_oos"])
