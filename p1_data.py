"""P1: Real data cleaning and labeling; --demo only copies synthetic samples to demonstrate the handoff format."""

import argparse
import csv
import zipfile
from pathlib import Path

try:                          # --demo needs only the standard library; the real pipeline needs pandas / numpy
    import numpy as np
    import pandas as pd
except ImportError:
    np = pd = None

ROOT = Path(__file__).resolve().parent


# Settings
SOURCE_TZ = "America/New_York"   # Time zone of the raw timestamps. The raw files carry no label; verified from the data:
                                 # before and after the DST switch (2021-03-14) the first trade bar of each day is 09:30,
                                 # and volume peaks at the open and the close
COMMON_TZ = "America/New_York"   # Time zone used internally (trading days, regular session)
HORIZONS = (5, 15, 30)           # Forecast horizons H (minutes)
EPS = 1e-8                       # y_log = log(rv + EPS)
MAX_MISSING = None               # CLI: --max-missing
MAX_GAP_RUN = 5                  # max consecutive no-trade minutes tolerated in a window (None = no limit); 
INVALID_LABELS = "blank"         # CLI: --invalid

RTH_OPEN, RTH_CLOSE = "09:30", "16:00"          # Regular session: bar start time in [09:30, 16:00)
OPEN_MIN, N_RTH_MIN = 9 * 60 + 30, 390          # Minute-of-day of the open; number of bars per trading day
HEADER_ROWS = 4                                  # Each CSV has 4 header rows before the data
BLOCK_START = {"trade": 0, "bid": 9, "ask": 18}  # First column of each block (Dates + 7 value columns)
VALUE_COLS = ["open", "close", "high", "low", "value", "volume", "ticks"]
VALUE_COLUMNS = [f"{b}_{c}" for b in ("trade", "bid", "ask") for c in VALUE_COLS]
PANEL_COLUMNS = (["asset", "timestamp", "horizon"] + VALUE_COLUMNS
                 + ["target_end", "rv", "y_log", "baseline_pred_log"])      # must equal examples/panel.csv



# Step 1  Parse the trade / bid / ask blocks separately
def read_raw(zf, asset):
    """Read one asset's CSV (everything as strings, no header; the three blocks sit side by side)."""
    with zf.open(f"{asset}.csv") as f:
        return pd.read_csv(f, header=None, skiprows=HEADER_ROWS, dtype=str,
                           encoding="utf-8-sig", low_memory=False)


def split_block(raw, name):
    """Take one block (trade / bid / ask) out of the raw table and drop its empty rows.
    The three blocks have different lengths, so they cannot be aligned by row number."""
    c0 = BLOCK_START[name]
    blk = raw.iloc[:, c0:c0 + 8].copy()
    blk.columns = ["ts_raw"] + VALUE_COLS
    return blk.dropna(subset=["ts_raw"]).reset_index(drop=True)



# Step 2  Add the asset id, convert to the common time zone
def parse_timestamps(s):
    """Parse the two date formats found in the files; unparsable values (e.g. '#NAME?') become NaT."""
    s = s.astype(str).str.strip()
    out = pd.to_datetime(s, format="%m/%d/%y %H:%M", errors="coerce")          # 1/4/21 9:30
    miss = out.isna()
    if miss.any():
        out[miss] = pd.to_datetime(s[miss], format="mixed", errors="coerce")   # 2021-02-01 09:30:00
    return out


def to_common_tz(ts_naive, source_tz=SOURCE_TZ, common_tz=COMMON_TZ):
    """Naive wall-clock time -> localized in the source tz -> converted to the common tz.
    Non-existent / ambiguous DST times become NaT (we never guess)."""
    local = ts_naive.dt.tz_localize(source_tz, ambiguous="NaT", nonexistent="NaT")
    return local.dt.tz_convert(common_tz)


def make_block(raw, name, asset):
    """One block -> [asset, ts (tz-aware, minute precision), open..ticks]. Returns (table, info)."""
    blk = split_block(raw, name)
    ts = to_common_tz(parse_timestamps(blk.pop("ts_raw")).dt.floor("min"))   # quote bars have seconds: floor to the minute
    info = {"n_raw": len(blk), "n_bad_ts": int(ts.isna().sum())}
    blk.insert(0, "ts", ts)
    blk = blk.dropna(subset=["ts"])
    for c in VALUE_COLS:
        blk[c] = pd.to_numeric(blk[c], errors="coerce")
    blk.insert(0, "asset", asset)
    return blk.reset_index(drop=True), info



# Step 3  Drop duplicates, merge by (asset, timestamp)
def drop_duplicate_bars(blk):
    """Sort by time and keep the last row for each (asset, ts). Returns (table, number of rows removed)."""
    n0 = len(blk)
    out = blk.sort_values("ts", kind="stable").drop_duplicates(subset=["asset", "ts"], keep="last")
    return out.reset_index(drop=True), n0 - len(out)


def merge_blocks(trade, bid, ask, asset):
    """Outer-join the three blocks on the timestamp (not on the row number). Columns get the prefix trade_ / bid_ / ask_."""
    parts = [b.drop(columns="asset").set_index("ts").add_prefix(f"{n}_")
             for n, b in (("trade", trade), ("bid", bid), ("ask", ask))]
    df = parts[0].join(parts[1:], how="outer").sort_index()
    df.index.name = "ts"
    df.insert(0, "asset", asset)
    return df



# Regular trading hours (RTH) + a complete 390-minute grid
def select_rth_days(df):
    """Keep rows whose bar start is in [09:30, 16:00) New York time, and only days with at least one trade."""
    df = df.between_time(RTH_OPEN, RTH_CLOSE, inclusive="left")
    has_trade = df["trade_close"].notna().groupby(df.index.normalize()).transform("any")
    return df[has_trade.to_numpy()]


def to_session_grid(df, asset):
    """Expand every trading day to 390 minutes (09:30 ... 15:59). Missing minutes are left explicitly empty,
    so that "rolling k minutes" always means k real minutes.
    Also adds: date (string), min_since_open (0..389), dow (0 = Monday), traded (the minute has a trade)."""
    days = df.index.normalize().tz_localize(None).unique()                  # naive midnights, to stay DST-safe
    minutes = np.arange(OPEN_MIN, OPEN_MIN + N_RTH_MIN).astype("timedelta64[m]")
    grid = pd.DatetimeIndex((days.values[:, None] + minutes[None, :]).ravel()).tz_localize(COMMON_TZ)
    out = df.drop(columns="asset", errors="ignore").reindex(grid)
    out.index.name = "ts"
    out.insert(0, "asset", asset)
    out.insert(1, "date", out.index.strftime("%Y-%m-%d"))
    out["min_since_open"] = out.index.hour * 60 + out.index.minute - OPEN_MIN
    out["dow"] = out.index.dayofweek
    out["traded"] = out["trade_close"].notna()
    return out



# Step 4  Diagnose missing minutes
def diagnose_missing(df):
    """Missing-minute diagnostics for one asset on the full grid."""
    no_trade = ~df["traded"]
    runs = no_trade.astype(int).groupby([df["date"], df["traded"].groupby(df["date"]).cumsum()]).sum()
    return {"n_days": int(df["date"].nunique()), "rows_rth": len(df),
            "first_day": df["date"].iloc[0], "last_day": df["date"].iloc[-1],
            "missing_trade_minutes": int(no_trade.sum()),
            "missing_trade_pct": round(100 * float(no_trade.mean()), 2),
            "missing_bid_pct": round(100 * float(df["bid_close"].isna().mean()), 2),
            "missing_ask_pct": round(100 * float(df["ask_close"].isna().mean()), 2),
            "longest_no_trade_run": int(runs.max())}



# Step 5  Check that bid is not systematically above ask
def check_bid_ask(df, max_crossed_pct=0.1):
    """Returns (table with a crossed_quote flag, stats). Passes when crossed quotes are rare and the median
    spread is > 0. Raw prices are never modified."""
    out = df.copy()
    out["crossed_quote"] = out["bid_close"] > out["ask_close"]            # False when either side is missing
    q = out[out["bid_close"].notna() & out["ask_close"].notna()]
    n = len(q)
    crossed_pct = 100 * float(q["crossed_quote"].mean()) if n else float("nan")
    spread_bps = 1e4 * (q["ask_close"] - q["bid_close"]) / ((q["ask_close"] + q["bid_close"]) / 2)
    med = float(spread_bps.median()) if n else float("nan")
    ok = bool(n > 0 and crossed_pct <= max_crossed_pct and med > 0)
    return out, {"quote_pairs": n, "crossed_pct": round(crossed_pct, 4),
                 "median_spread_bps": round(med, 2), "bid_ask_ok": ok}


# Step 6  Returns that use information up to t only
def add_returns(df):
    """Add px (last trade price of the day up to t) and r1 = log(P_t / P_{t-1}), computed within each day only:
    the opening minute has no return (NaN), so there is no overnight return;
    a no-trade minute carries the previous price forward, so its return is 0."""
    out = df.copy()
    by_day = lambda s: s.groupby(out["date"], sort=False)
    out["px"] = by_day(out["trade_close"]).ffill()
    out["r1"] = np.log(out["px"] / by_day(out["px"]).shift(1))
    return out



# Step 7  Flag forward windows that cross the close, and count the missing minutes inside them
def flag_forward_windows(df, horizons=HORIZONS):
    """For every H add:
      fwd_ok_H    t+H is still before the close of the same day (the window does not cross the close or the day)
      fwd_gaps_H  number of returns among r_{t+1..t+H} that are NOT genuine one-minute returns; NaN if the window is invalid.
                  r_j = log(P_j / P_{j-1}) is a genuine one-minute return only if minutes j and j-1 both have a trade;
                  otherwise one end uses an older, stale price. So the strict rule (0) requires that
                  all H+1 minutes t, t+1, ..., t+H have a trade."""
    out = df.copy()
    prev_traded = out["traded"].groupby(out["date"], sort=False).shift(1, fill_value=False)
    gap = (~(out["traded"] & prev_traded)).astype(int)                    # the return of minute j is not a genuine 1-min return
    cs = gap.groupby(out["date"], sort=False).cumsum()
    block = (out["traded"].ne(out["traded"].shift(1)) | out["date"].ne(out["date"].shift(1))).cumsum()
    run_len = (~out["traded"]).astype(int).groupby(block).transform("sum").to_numpy(dtype=float)
    assert len(out) % N_RTH_MIN == 0, "flag_forward_windows expects full 390-minute days (use to_session_grid)"
    run_len = run_len.reshape(-1, N_RTH_MIN)                              # one row per day
    for H in horizons:
        ok = (out["min_since_open"] + H) <= (N_RTH_MIN - 1)
        fut = cs.groupby(out["date"], sort=False).shift(-H) - cs          # count over j = t+1..t+H
        out[f"fwd_ok_{H}"] = ok
        win = np.full(run_len.shape, np.nan)                              # max run length over minutes t..t+H
        win[:, :N_RTH_MIN - H] = np.lib.stride_tricks.sliding_window_view(run_len, H + 1, axis=1).max(axis=2)
        out[f"fwd_maxrun_{H}"] = pd.Series(win.ravel(), index=out.index).where(ok)
        out[f"fwd_gaps_{H}"] = fut.where(ok)
    return out


def clean_asset(zf, asset):
    """Full cleaning pipeline for one asset. Returns (minute-level table, diagnostics dict)."""
    raw = read_raw(zf, asset)
    diag, blocks = {"asset": asset}, {}
    for name in BLOCK_START:                                                  # Step 1 + 2 + dedup
        blk, info = make_block(raw, name, asset)
        blk, n_dup = drop_duplicate_bars(blk)
        diag.update({f"{name}_raw_rows": info["n_raw"], f"{name}_bad_ts": info["n_bad_ts"],
                     f"{name}_dups": n_dup, f"{name}_rows": len(blk)})
        blocks[name] = blk
    df = merge_blocks(blocks["trade"], blocks["bid"], blocks["ask"], asset)   # Step 3
    df = to_session_grid(select_rth_days(df), asset)                          # RTH + full grid
    diag.update(diagnose_missing(df))                                         # Step 4
    df, qstats = check_bid_ask(df)                                            # Step 5
    diag.update(qstats)
    df = flag_forward_windows(add_returns(df))                                # Step 6 + 7
    return df, diag



# Labels: rv, y_log, target_end, baseline_pred_log (the convention in README section 3)

def label_columns(df, H, max_missing=MAX_MISSING, eps=EPS, max_gap_run=MAX_GAP_RUN):
    """Labels for one asset and one H (same index as df):
      rv                 = sqrt( r_{t+1}^2 + ... + r_{t+H}^2 ), within the day
      y_log              = log(rv + eps)
      target_end         = t + H minutes (the last minute of the label window)
      baseline_pred_log  = log( sqrt( r_{t-H+1}^2 + ... + r_t^2 ) + eps ), past H minutes; empty for the first H minutes of a day
    A label is invalid (all left empty) when: the window crosses the close; a return inside the window is missing;
    or the number of non-genuine one-minute returns in the window is > max_missing (None = no limit)."""
    assert f"fwd_ok_{H}" in df.columns, f"call flag_forward_windows first, with H={H} included"
    by_day = lambda s: s.groupby(df["date"], sort=False)
    r = df["r1"]
    c_sq = by_day(r.pow(2).fillna(0.0)).cumsum()                 # running sum of r^2 within the day
    c_nan = by_day(r.isna().astype(int)).cumsum()                # running count of missing returns within the day
    fwd_sq = by_day(c_sq).shift(-H) - c_sq                       # sum of r^2 over (t, t+H]
    fwd_nan = by_day(c_nan).shift(-H) - c_nan
    valid = df[f"fwd_ok_{H}"] & (fwd_nan == 0)
    if max_missing is not None:
        valid &= df[f"fwd_gaps_{H}"] <= max_missing
    if max_gap_run is not None:
        valid &= df[f"fwd_maxrun_{H}"] <= max_gap_run
    rv = np.sqrt(fwd_sq.clip(lower=0.0)).where(valid)
    past_sq = c_sq - by_day(c_sq).shift(H)                       # sum of r^2 over (t-H, t]; NaN for the first H minutes
    past_nan = c_nan - by_day(c_nan).shift(H)
    baseline = np.log(np.sqrt(past_sq.clip(lower=0.0)) + eps).where(past_nan == 0)
    target_end = pd.Series(df.index + pd.Timedelta(minutes=H), index=df.index).where(valid)
    return pd.DataFrame({"target_end": target_end, "rv": rv, "y_log": np.log(rv + eps),
                         "baseline_pred_log": baseline}, index=df.index)


def iso_utc(ts):
    """Tz-aware time -> string '2021-03-01T15:00:00+00:00' (UTC); NaT becomes missing."""
    return pd.Series(ts).dt.tz_convert("UTC").dt.strftime("%Y-%m-%dT%H:%M:%S") + "+00:00"


def to_panel_rows(df, horizons=HORIZONS, max_missing=MAX_MISSING, invalid=INVALID_LABELS, max_gap_run=MAX_GAP_RUN):
    """Minute-level table -> long table for panel.csv (one row per asset, minute and H).
    Returns (table, label-coverage dict)."""
    assert invalid in ("blank", "drop"), "invalid must be 'blank' or 'drop'"
    n, asset = len(df), df["asset"].iloc[0]
    ts_utc = iso_utc(df.index).to_numpy()
    values = df[VALUE_COLUMNS].reset_index(drop=True)
    parts, coverage = [], {}
    for H in horizons:
        lab = label_columns(df, H, max_missing, max_gap_run = max_gap_run)
        head = pd.DataFrame({"asset": asset, "timestamp": ts_utc, "horizon": H})
        tail = pd.DataFrame({"target_end": iso_utc(lab["target_end"]).to_numpy(), "rv": lab["rv"].to_numpy(),
                             "y_log": lab["y_log"].to_numpy(), "baseline_pred_log": lab["baseline_pred_log"].to_numpy()})
        parts.append(pd.concat([head, values, tail], axis=1))
        coverage[f"valid_label_pct_H{H}"] = round(100 * float(lab["rv"].notna().mean()), 2)
    out = pd.concat(parts, ignore_index=True)
    out = out.iloc[np.argsort(np.tile(np.arange(n), len(horizons)), kind="stable")]   # by time, then by H
    if invalid == "drop":
        out = out[out["rv"].notna()]
    return out.reset_index(drop=True)[PANEL_COLUMNS], coverage


def check_header(path):
    """The column names and order of the output must equal the first line of examples/panel.csv exactly."""
    example = ROOT / "examples/panel.csv"
    if not example.exists():
        return
    with example.open(newline="") as f:
        expected = next(csv.reader(f))
    with Path(path).open(newline="") as f:
        got = next(csv.reader(f))
    if got != expected:
        raise ValueError(f"Columns do not match examples/panel.csv:\n  expected {expected}\n  got      {got}")


def run(zip_path=None, out_path=None, assets=None, max_missing=MAX_MISSING, invalid=INVALID_LABELS, max_gap_run=MAX_GAP_RUN):
    """Real-data pipeline: read data/intraday.zip, clean, compute labels, write data/panel.csv."""
    if pd is None:
        raise SystemExit("The real pipeline needs pandas / numpy: python -m pip install -r requirements.txt")
    zip_path = Path(zip_path) if zip_path else ROOT / "data/intraday.zip"
    out_path = Path(out_path) if out_path else ROOT / "data/panel.csv"
    if not zip_path.exists():
        raise SystemExit(f"Cannot find {zip_path}. Put intraday.zip under data/ or pass its path with --zip.")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    diags, first = [], True
    with zipfile.ZipFile(zip_path) as zf:
        names = sorted(n[:-4] for n in zf.namelist() if n.endswith(".csv"))
        todo = list(assets) if assets else names
        unknown = [a for a in todo if a not in names]
        if unknown:
            raise SystemExit(f"These assets are not in the zip: {unknown}; available: {names}")
        for a in todo:
            df, diag = clean_asset(zf, a)
            rows, coverage = to_panel_rows(df, HORIZONS, max_missing, invalid, max_gap_run)
            rows.to_csv(out_path, mode="w" if first else "a", header=first, index=False, float_format="%.12g")
            first = False
            diag.update(coverage); diag["panel_rows"] = len(rows)
            diags.append(diag)
            print(f"{a:5s} minutes {len(df):7,d} | panel rows {len(rows):8,d} | valid labels H5/15/30 = "
                  f"{coverage['valid_label_pct_H5']}% / {coverage['valid_label_pct_H15']}% / {coverage['valid_label_pct_H30']}%")
    check_header(out_path)
    diag_path = out_path.with_name("panel_diagnostics.csv")
    pd.DataFrame(diags).to_csv(diag_path, index=False)
    print(f"P1 done: {out_path} ({sum(d['panel_rows'] for d in diags):,} rows); diagnostics: {diag_path}")


def demo():
    source = ROOT / "examples/panel.csv"
    with source.open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert len({(r["asset"], r["timestamp"], r["horizon"]) for r in rows}) == len(rows)
    output = ROOT / "data/demo_panel.csv"
    output.parent.mkdir(exist_ok=True)
    output.write_text(source.read_text())
    print(f"P1 synthetic interface demo: {len(rows)} rows -> {output}")
    print("This is not a cleaned version of the raw CSVs; run python p1_data.py for the real data.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--demo", action="store_true", help="only copy the synthetic sample to show the hand-off format")
    parser.add_argument("--zip", help="path to intraday.zip (default data/intraday.zip)")
    parser.add_argument("--out", help="output path (default data/panel.csv)")
    parser.add_argument("--assets", nargs="+", help="process only these assets, e.g. --assets TSLA NVDA")
    parser.add_argument("--max-missing", type=int, default=-1 if MAX_MISSING is None else MAX_MISSING,
                        help="number of returns touching a no-trade minute allowed in a label window "
                             "(default -1 = no limit; 0 = no missing minute allowed)")
    parser.add_argument("--max-gap-run", type=int, default=-1 if MAX_GAP_RUN is None else MAX_GAP_RUN,
                        help="longest run of consecutive no-trade minutes a label window may touch "
                             "(default 5; -1 = no limit)")
    parser.add_argument("--invalid", choices=["blank", "drop"], default=INVALID_LABELS,
                        help="rows with an invalid label: blank = keep and leave the labels empty (default), drop = delete")
    args = parser.parse_args()
    if args.demo:
        demo()
    else:
        run(args.zip, args.out, args.assets, None if args.max_missing < 0 else args.max_missing, args.invalid,
        None if args.max_gap_run < 0 else args.max_gap_run)
