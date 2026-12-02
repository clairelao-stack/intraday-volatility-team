"""Audit each Trade/Bid/Ask block independently. Does not infer source timezone."""
import argparse
import csv
from datetime import datetime
from pathlib import Path

FORMATS=("%Y-%m-%d %H:%M:%S","%m/%d/%y %H:%M","%m/%d/%Y %H:%M")
FIELDS=("asset","block","populated_dates","valid_dates","invalid_dates","off_minute_dates",
        "duplicate_dates","min_timestamp_naive","max_timestamp_naive")

def parse_date(value):
    for fmt in FORMATS:
        try:
            return datetime.strptime(value,fmt)
        except ValueError:
            pass
    return None

def audit_file(path):
    rows=[]
    with Path(path).open(encoding="utf-8-sig",newline="") as f:
        reader=csv.reader(f)
        metadata=[next(reader) for _ in range(4)]
        expected=["Dates","Open","Close","High","Low","Value","Volume","Number Ticks"]
        for offset in (0,9,18):
            if metadata[3][offset:offset+8]!=expected:
                raise ValueError(f"unexpected block header: {path}")
        states=[dict(populated_dates=0,valid_dates=0,invalid_dates=0,off_minute_dates=0,
                     duplicate_dates=0,seen=set(),lo=None,hi=None) for _ in range(3)]
        for row in reader:
            for state,offset in zip(states,(0,9,18)):
                value=row[offset].strip() if len(row)>offset else ""
                if not value:
                    continue
                state["populated_dates"]+=1
                dt=parse_date(value)
                if dt is None:
                    state["invalid_dates"]+=1
                    continue
                state["valid_dates"]+=1
                state["off_minute_dates"]+=int(dt.second!=0 or dt.microsecond!=0)
                state["duplicate_dates"]+=int(dt in state["seen"])
                state["seen"].add(dt)
                state["lo"]=dt if state["lo"] is None else min(state["lo"],dt)
                state["hi"]=dt if state["hi"] is None else max(state["hi"],dt)
        for block,state in zip(("trade","bid","ask"),states):
            rows.append({"asset":Path(path).stem,"block":block,
                         **{k:state[k] for k in FIELDS[2:7]},
                         "min_timestamp_naive":state["lo"].isoformat() if state["lo"] else "",
                         "max_timestamp_naive":state["hi"].isoformat() if state["hi"] else ""})
    return rows

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=Path("data/raw"))
    parser.add_argument("--output",type=Path,default=Path("artifacts/data_audit.csv"))
    args=parser.parse_args()
    paths=sorted(args.data.glob("*.csv"))
    if not paths:
        parser.error("no CSV inputs; import the archive first")
    rows=[row for path in paths for row in audit_file(path)]
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=FIELDS);writer.writeheader();writer.writerows(rows)
    print(f"Audited {len(paths)} assets / {len(rows)} independent blocks → {args.output}")
    print("Counts are pre-cleaning, dates naive; timezone/session/price checks remain A2/A3 work.")
