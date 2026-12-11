"""Build features from data/panel.csv and save them to data/features.csv.

Keep blank labels in the P1 panel so those minutes can still be used as history.
Features use data through the close of the current bar.
Run python main.py features --model-ready to keep rows with a label and baseline.
"""
import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

from p1_data import COMMON_TZ, HORIZONS, N_RTH_MIN, OPEN_MIN

# The demo works without NumPy and pandas.
try:
    import numpy as np
    import pandas as pd
except ImportError:
    np = pd = None

ROOT = Path(__file__).resolve().parent
KEY = ["asset", "timestamp", "horizon"]
LABELS = ["target_end", "rv", "y_log", "baseline_pred_log"]
BAR_COLUMNS = ["trade_close", "trade_high", "trade_low", "trade_volume", "trade_value",
               "trade_ticks", "bid_close", "ask_close", "bid_volume", "ask_volume",
               "bid_ticks", "ask_ticks"]
EXAMPLE_FEATURES = ["x_ret_1m", "x_past_log_rv", "x_relative_spread", "x_log_volume",
                    "x_minute_of_day", "x_other_assets_return"]
WINDOWS = (1, *HORIZONS)
MIN_VOLUME_HISTORY = 5


def read_panel(path):
    required = [*KEY, *LABELS, *BAR_COLUMNS]
    columns = pd.read_csv(path, nrows=0).columns
    missing = set(required) - set(columns)
    if missing:
        raise ValueError(f"Missing columns in panel.csv: {', '.join(sorted(missing))}")
    metadata = [*KEY, *LABELS]
    if "session_close" in columns:
        metadata.append("session_close")
    numeric = [*BAR_COLUMNS, "rv", "y_log", "baseline_pred_log"]
    dtypes = {column: "float64" for column in numeric}
    dtypes.update(asset="string", timestamp="string", target_end="string", session_close="string")
    panel = pd.read_csv(path, usecols=[*metadata, *BAR_COLUMNS], dtype=dtypes,
                        keep_default_na=False, na_values=[""], float_precision="round_trip")
    if panel.empty or panel["asset"].str.strip().fillna("").eq("").any():
        raise ValueError("panel.csv must contain rows with nonempty asset names")
    if not panel["horizon"].isin(HORIZONS).all():
        raise ValueError("horizon must be 5, 15, or 30")
    panel["horizon"] = panel["horizon"].astype("int8")
    if not panel["timestamp"].str.contains(r"(?:Z|[+-]\d{2}:?\d{2})$", na=False).all():
        raise ValueError("timestamp must include a time zone, for example 2021-03-01T15:00:00+00:00")
    panel["timestamp"] = pd.to_datetime(panel["timestamp"], format="ISO8601", utc=True)
    local = pd.DatetimeIndex(panel["timestamp"].unique()).tz_convert(COMMON_TZ)
    minute = local.hour * 60 + local.minute
    if ((minute < OPEN_MIN) | (minute >= OPEN_MIN + N_RTH_MIN) | (local.dayofweek >= 5)).any():
        raise ValueError("panel.csv must contain bars from regular New York trading hours")
    if (local != local.floor("min")).any() or panel.duplicated(KEY).any():
        raise ValueError("Timestamps must be on whole minutes and (asset, timestamp, horizon) must be unique")
    return panel, metadata


def minute_bars(rows):
    # Each horizon repeats the same market bar.
    bars = rows[["timestamp", *BAR_COLUMNS]].drop_duplicates()
    if bars["timestamp"].duplicated().any():
        raise ValueError(f"Bars for {rows['asset'].iloc[0]} differ across horizons at the same minute")
    return bars.set_index("timestamp").sort_index().replace([np.inf, -np.inf], np.nan)


def trailing(values, segments, window):
    """Use only full windows of consecutive minutes."""
    return values.groupby(segments, sort=False).rolling(window, min_periods=window)


def price_features(bars, segments, windows):
    """4.1 Price and volatility: Measure past returns, realized volatility, and the current price's position within its recent range."""
    close = bars["trade_close"].where(bars["trade_close"] > 0)
    high = bars["trade_high"].where(bars["trade_high"] > 0)
    low = bars["trade_low"].where(bars["trade_low"] > 0)
    returns = np.log(close).groupby(segments, sort=False).diff()
    squared = returns.pow(2)
    columns = {"x_ret_1m": returns, "x_rv_1m": returns.abs()}
    for window in windows:
        if window == 1:
            recent_high, recent_low = high, low
        else:
            recent_high = trailing(high, segments, window).max().droplevel(0)
            recent_low = trailing(low, segments, window).min().droplevel(0)
            columns[f"x_ret_{window}m"] = trailing(returns, segments, window).sum().droplevel(0)
            # Realized volatility is the square root of the sum of squared returns.
            rv2 = trailing(squared, segments, window).sum().droplevel(0)
            columns[f"x_rv_{window}m"] = np.sqrt(rv2.clip(lower=0))
        columns[f"x_high_low_range_{window}m"] = np.log(recent_high / recent_low)
        columns[f"x_distance_from_high_{window}m"] = np.log(recent_high / close)
        columns[f"x_distance_from_low_{window}m"] = np.log(close / recent_low)
    for short in (5, 15):
        long_rv = columns["x_rv_30m"]
        columns[f"x_rv_ratio_{short}m_30m"] = columns[f"x_rv_{short}m"] / long_rv.where(long_rv > 0)
    return pd.DataFrame(columns, index=bars.index)


def activity_features(bars, segments, windows, minute_since_open):
    """4.2 Trading activity: Summarize trading and compare current volume with recent and same-time-of-day activity."""
    activity = bars[["trade_volume", "trade_value", "trade_ticks"]]
    activity = activity.where(activity >= 0)
    volume = activity["trade_volume"]
    columns = {f"x_{column}": activity[column] for column in activity}
    columns["x_log_volume"] = np.log1p(volume)
    for window in windows:
        if window == 1:
            continue
        totals = trailing(activity, segments, window).sum().droplevel(0)
        for name in activity:
            columns[f"x_{name}_sum_{window}m"] = totals[name]
        # End the comparison window one bar before the current bar.
        previous_mean = (totals["trade_volume"] / window).groupby(segments, sort=False).shift()
        columns[f"x_volume_acceleration_{window}m"] = volume / previous_mean.where(previous_mean > 0) - 1

    # Use the same clock minute on earlier days. Wait for five valid values.
    prior = volume.groupby(minute_since_open, sort=False).shift()
    history = prior.groupby(minute_since_open, sort=False).expanding(min_periods=MIN_VOLUME_HISTORY)
    average = history.mean().droplevel(0)
    deviation = history.std().droplevel(0)
    columns["x_volume_tod_z"] = (volume - average) / deviation.where(deviation > 0)
    return pd.DataFrame(columns, index=bars.index)


def quote_features(bars, segments, windows):
    """4.3 Quote and liquidity: Measure bid-ask spreads, midpoint returns, and imbalances in bid and ask activity."""
    bid, ask = bars["bid_close"], bars["ask_close"]
    # Leave the midpoint blank if a price is missing or the bid exceeds the ask.
    midpoint = ((bid + ask) / 2).where((bid > 0) & (ask >= bid))
    spread = (ask - bid) / midpoint
    columns = {"x_relative_spread": spread,
               "x_spread_change_1m": spread.groupby(segments, sort=False).diff(),
               "x_midpoint_ret_1m": np.log(midpoint).groupby(segments, sort=False).diff()}
    for window in windows:
        if window == 1:
            continue
        recent = trailing(spread, segments, window)
        columns[f"x_relative_spread_mean_{window}m"] = recent.mean().droplevel(0)
        columns[f"x_relative_spread_std_{window}m"] = recent.std().droplevel(0)
    for field in ("volume", "ticks"):
        bid_activity = bars[f"bid_{field}"].where(bars[f"bid_{field}"] >= 0)
        ask_activity = bars[f"ask_{field}"].where(bars[f"ask_{field}"] >= 0)
        total = bid_activity + ask_activity
        columns[f"x_quote_{field}_imbalance"] = (bid_activity - ask_activity) / total.where(total > 0)
    return pd.DataFrame(columns, index=bars.index)


def calendar_features(local):
    """4.4 Calendar features: Record minutes since the open, time of day, and day of the week."""
    minute = local.hour * 60 + local.minute - OPEN_MIN
    angle = 2 * np.pi * minute / N_RTH_MIN
    columns = {"x_minute_of_day": minute, "x_time_of_day_sin": np.sin(angle),
               "x_time_of_day_cos": np.cos(angle)}
    # Monday is the baseline, so it has no separate column.
    for day, name in enumerate(("tue", "wed", "thu", "fri"), start=1):
        columns[f"x_weekday_{name}"] = (local.dayofweek == day).astype("int8")
    return pd.DataFrame(columns, index=local.tz_convert("UTC"))


def market_totals(prepared, names, exclude_peer):
    pool = [price[list(names)] for asset, (_, _, price) in prepared.items() if asset != exclude_peer]
    totals = pd.concat(pool).groupby(level="timestamp", sort=False)
    return totals.sum(), totals.count()


def peer_features(price, market, names, include_self_in_market):
    """4.4 Cross-asset features: Average the other assets' returns and realized volatility at the same timestamp."""
    sums, counts = (table.reindex(price.index) for table in market)
    if include_self_in_market:
        # Remove this asset from both the sum and the count.
        own = price[list(names)]
        sums = sums - own.fillna(0)
        counts = counts - own.notna()
    return (sums / counts.where(counts > 0)).rename(columns=names)


def run(panel_path=None, out_path=None, *, extra_windows=(), model_ready=False, exclude_peer=None):
    if pd is None:
        raise ValueError("Install NumPy and pandas with python -m pip install -r requirements.txt")
    panel_path = Path(panel_path or ROOT / "data/panel.csv")
    output = Path(out_path or ROOT / "data/features.csv")
    if panel_path.resolve() == output.resolve():
        raise ValueError("Input and output must be different files")
    if any(window < 2 or window >= N_RTH_MIN for window in extra_windows):
        raise ValueError("Extra windows must be between 2 and 389 minutes")
    windows = sorted(set(WINDOWS).union(extra_windows))
    panel, metadata = read_panel(panel_path)
    positions = panel.groupby("asset", sort=False).indices
    if exclude_peer is not None and (exclude_peer not in positions or len(positions) == 1):
        raise ValueError("--exclude-peer requires an asset in the panel and at least one other asset")

    prepared = {}
    for asset, indices in positions.items():
        bars = minute_bars(panel.iloc[indices])
        # Start a new window after a time gap or overnight.
        segments = bars.index.to_series().diff().ne(pd.Timedelta(minutes=1)).cumsum()
        prepared[asset] = bars, segments, price_features(bars, segments, windows)

    peer_names = {"x_ret_1m": "x_other_assets_return"}
    peer_names.update({f"x_rv_{window}m": f"x_other_assets_rv_{window}m" for window in windows})
    market = market_totals(prepared, peer_names, exclude_peer)

    # Use the full panel for history, then choose which rows to save.
    has_label = panel["target_end"].notna() & np.isfinite(panel[["rv", "y_log"]]).all(axis=1)
    has_baseline = np.isfinite(panel["baseline_pred_log"])
    eligible = has_label & has_baseline if model_ready else pd.Series(True, index=panel.index)
    if not eligible.any():
        raise ValueError("No rows have both a valid label and a historical baseline")

    output.parent.mkdir(parents=True, exist_ok=True)
    compression = {"method": "gzip", "compresslevel": 3} if output.suffix == ".gz" else None
    # Write to a temporary file so a failed run leaves the output intact.
    with TemporaryDirectory(dir=output.parent) as directory:
        temporary = Path(directory) / output.name
        first = True
        for asset, indices in positions.items():
            selected = indices[eligible.iloc[indices].to_numpy()]
            rows = panel.loc[selected, metadata]
            if rows.empty:
                continue
            bars, segments, price = prepared[asset]
            calendar = calendar_features(bars.index.tz_convert(COMMON_TZ))
            activity = activity_features(bars, segments, windows, calendar["x_minute_of_day"])
            if asset == exclude_peer:
                activity["x_volume_tod_z"] = np.nan
            quotes = quote_features(bars, segments, windows)
            peers = peer_features(price, market, peer_names, asset != exclude_peer)
            # Sections 4.1-4.3 produce the first three blocks. Section 4.4 produces both calendar and peers.
            features = pd.concat([price, activity, quotes, calendar, peers], axis=1)
            features = features.replace([np.inf, -np.inf], np.nan)
            result = rows.join(features, on="timestamp", validate="many_to_one")
            # Keep the P1 baseline for this row's forecast horizon.
            result["x_past_log_rv"] = result["baseline_pred_log"]
            result["timestamp"] = result["timestamp"].dt.strftime("%Y-%m-%dT%H:%M:%S+00:00")
            other_features = [name for name in features if name not in EXAMPLE_FEATURES]
            result.to_csv(temporary, columns=[*metadata, *EXAMPLE_FEATURES, *other_features],
                          mode="w" if first else "a", header=first, index=False, chunksize=5000,
                          compression=compression)
            first = False
        temporary.replace(output)

    print(f"P2 wrote {eligible.sum():,} rows and {len(EXAMPLE_FEATURES) + len(other_features)} features to {output}")
    if model_ready:
        print(f"Skipped {(~has_label).sum():,} rows without a valid label and "
              f"{(has_label & ~has_baseline).sum():,} labeled rows without a baseline.")


def demo():
    with (ROOT / "examples/panel.csv").open(newline="") as f:
        panel = list(csv.DictReader(f))
    source = ROOT / "examples/features.csv"
    with source.open(newline="") as f:
        features = list(csv.DictReader(f))
    key = lambda r: (r["asset"], r["timestamp"], r["horizon"])
    assert {key(r) for r in panel} == {key(r) for r in features}
    output = ROOT / "data/demo_features.csv"
    output.parent.mkdir(exist_ok=True)
    output.write_text(source.read_text())
    print(f"P2 demo copied {len(features)} example rows to {output}")
    print("Run without --demo to build features from data/panel.csv.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--panel", type=Path, default=ROOT / "data/panel.csv", help="P1 input panel")
    parser.add_argument("--out", type=Path, default=ROOT / "data/features.csv", help="Output CSV or .csv.gz file")
    parser.add_argument("--extra-windows", type=int, nargs="+", default=(),
                        help="Extra lookbacks in minutes. Defaults include 1, 5, 15, and 30.")
    parser.add_argument("--model-ready", action="store_true", help="Keep rows with a valid label and baseline")
    parser.add_argument("--exclude-peer", help="Leave this asset out of peer averages and omit its volume z-score")
    args = parser.parse_args()
    if args.demo:
        demo()
    else:
        try:
            run(args.panel, args.out, extra_windows=args.extra_windows,
                model_ready=args.model_ready, exclude_peer=args.exclude_peer)
        except (FileNotFoundError, ValueError) as error:
            parser.exit(2, f"P2 failed: {error}\n")
