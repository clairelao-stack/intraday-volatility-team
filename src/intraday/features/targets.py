"""Reference labels on continuous ordinary-session closes; B owns production extension."""
import math
from collections import defaultdict
from datetime import timedelta, time
from zoneinfo import ZoneInfo
from intraday.contracts import MinuteBar, Target

NY = ZoneInfo("America/New_York")

def build_targets(bars: list[MinuteBar], horizon: int, epsilon: float = 1e-8) -> list[Target]:
    """Require t..t+H contiguous; past H baseline needs t-H..t.

    Provisional start-labeled session [09:30,16:00). No early-close calendar.
    Each bar is usable only once its close is observed. Do not treat this as
    production readiness for the supplied data's unknown bar convention.
    """
    if horizon <= 0 or not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("positive horizon and finite positive epsilon required")
    groups = defaultdict(list)
    seen = set()
    for bar in bars:
        if bar.timestamp.tzinfo is None or bar.timestamp.utcoffset() is None:
            raise ValueError("timezone-aware timestamps required")
        if not math.isfinite(bar.close) or bar.close <= 0:
            raise ValueError("prices must be positive and finite")
        key = (bar.asset, bar.timestamp)
        if key in seen:
            raise ValueError("duplicate asset/timestamp")
        seen.add(key)
        local = bar.timestamp.astimezone(NY)
        if local.weekday() < 5 and time(9,30) <= local.time() < time(16):
            groups[(bar.asset, local.date())].append(bar)
    output = []
    for group in groups.values():
        group.sort(key=lambda b: b.timestamp)
        def continuous(window):
            return all(b.timestamp - a.timestamp == timedelta(minutes=1)
                       for a,b in zip(window, window[1:]))
        def rv(window):
            return math.sqrt(sum(math.log(b.close/a.close)**2
                                 for a,b in zip(window,window[1:])))
        for i in range(len(group)-horizon):
            forward = group[i:i+horizon+1]
            if not continuous(forward):
                continue
            realized = rv(forward)
            baseline = None
            if i >= horizon:
                past = group[i-horizon:i+1]
                if continuous(past):
                    baseline = math.log(rv(past)+epsilon)
            bar = group[i]
            output.append(Target(bar.asset,bar.timestamp,horizon,realized,
                                 math.log(realized+epsilon),forward[-1].timestamp,baseline))
    return sorted(output,key=lambda r:(r.timestamp,r.asset))
