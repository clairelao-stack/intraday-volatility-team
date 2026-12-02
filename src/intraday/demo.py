"""Synthetic-only baseline smoke test, never a real research result."""
import argparse
import json
import math
import random
from pathlib import Path
from datetime import datetime,timedelta
from zoneinfo import ZoneInfo
from intraday.contracts import MinuteBar
from intraday.features.targets import build_targets
from intraday.validation.time_split import split_before
from intraday.models.baseline import predict
from intraday.evaluation.metrics import log_metrics

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",default="artifacts/demo")
    args=parser.parse_args()
    rng=random.Random(4500)
    bars=[]
    for asset in ("SYNTH_A","SYNTH_B"):
        for day in (1,2,3):
            start=datetime(2021,3,day,9,30,tzinfo=ZoneInfo("America/New_York"))
            price=100.0
            for minute in range(390):
                price*=math.exp(rng.gauss(0,0.001))
                bars.append(MinuteBar(asset,start+timedelta(minutes=minute),price))
    results=[]
    start=datetime(2021,3,3,tzinfo=ZoneInfo("America/New_York"))
    for h in (5,15,30):
        rows=[r for r in build_targets(bars,h) if r.baseline_log is not None]
        train,valid=split_before(rows,start,start+timedelta(days=1),h)
        y=[r.y_log for r in valid]
        pred=predict(valid)
        results.append({"horizon":h,"train_n":len(train),**log_metrics(y,pred,pred)})
    output=Path(args.output);output.mkdir(parents=True,exist_ok=True)
    payload={"synthetic_only":True,"model":"historical","seed":4500,"results":results}
    (output/"metrics.json").write_text(json.dumps(payload,indent=2)+"\n")
    print(json.dumps(payload,indent=2))

if __name__=="__main__":
    main()
