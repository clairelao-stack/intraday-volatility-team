"""P2 / Step 4 Predictor Construction from the cleaned minute panel.

Run after bar t has closed. Trailing windows include bar/return t and stay within
consecutive regular-session minutes. Compute features on the full P1 panel
before any sample filtering. Use P1's default --invalid blank to retain minutes
whose forward label is unavailable. x_past_log_rv carries P1's historical baseline.

Run python main.py features --model-ready to export rows with both a valid
forward label and a historical baseline for validation and model training.
"""
import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

from p1_data import COMMON_TZ, HORIZONS, N_RTH_MIN, OPEN_MIN

try:  # The repository's --demo mode also runs without research dependencies.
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
        raise ValueError(f"panel.csv 缺少列：{', '.join(sorted(missing))}")
    metadata = [*KEY, *LABELS]
    if "session_close" in columns:
        metadata.append("session_close")
    numeric = [*BAR_COLUMNS, "rv", "y_log", "baseline_pred_log"]
    dtypes = {column: "float64" for column in numeric}
    dtypes.update(asset="string", timestamp="string", target_end="string", session_close="string")
    panel = pd.read_csv(path, usecols=[*metadata, *BAR_COLUMNS], dtype=dtypes,
                        keep_default_na=False, na_values=[""], float_precision="round_trip")
    if panel.empty or panel["asset"].str.strip().fillna("").eq("").any():
        raise ValueError("panel.csv 必须有数据且 asset 不能为空")
    if not panel["horizon"].isin(HORIZONS).all():
        raise ValueError("horizon 只能是 5、15 或 30")
    panel["horizon"] = panel["horizon"].astype("int8")
    if not panel["timestamp"].str.contains(r"(?:Z|[+-]\d{2}:?\d{2})$", na=False).all():
        raise ValueError("timestamp 必须带时区，例如 2021-03-01T15:00:00+00:00")
    panel["timestamp"] = pd.to_datetime(panel["timestamp"], format="ISO8601", utc=True)
    local = pd.DatetimeIndex(panel["timestamp"].unique()).tz_convert(COMMON_TZ)
    minute = local.hour * 60 + local.minute
    if ((minute < OPEN_MIN) | (minute >= OPEN_MIN + N_RTH_MIN) | (local.dayofweek >= 5)).any():
        raise ValueError("panel.csv 必须使用纽约常规交易时段的分钟 bar")
    if (local != local.floor("min")).any() or panel.duplicated(KEY).any():
        raise ValueError("timestamp 必须落在整分钟，且 (asset, timestamp, horizon) 必须唯一")
    return panel, metadata


def minute_bars(rows):
    # Horizons share the same observed bar, even if their labels differ or are blank.
    bars = rows[["timestamp", *BAR_COLUMNS]].drop_duplicates()
    if bars["timestamp"].duplicated().any():
        raise ValueError(f"{rows['asset'].iloc[0]} 同一分钟在不同 horizon 中的 bar 值不一致")
    return bars.set_index("timestamp").sort_index().replace([np.inf, -np.inf], np.nan)


def trailing(values, segments, window):
    """The segment index increments at a missing minute or a session boundary."""
    return values.groupby(segments, sort=False).rolling(window, min_periods=window)


def price_features(bars, segments, windows):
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
            columns[f"x_{name}_mean_{window}m"] = totals[name] / window
        previous_mean = (totals["trade_volume"] / window).groupby(segments, sort=False).shift()
        columns[f"x_volume_acceleration_{window}m"] = volume / previous_mean.where(previous_mean > 0) - 1

    # As-of feature: same asset and NY clock minute on strictly earlier trading dates.
    prior = volume.groupby(minute_since_open, sort=False).shift()
    history = prior.groupby(minute_since_open, sort=False).expanding(min_periods=MIN_VOLUME_HISTORY)
    average = history.mean().droplevel(0)
    deviation = history.std().droplevel(0)
    columns["x_volume_tod_z"] = (volume - average) / deviation.where(deviation > 0)
    return pd.DataFrame(columns, index=bars.index)


def quote_features(bars, segments, windows):
    bid, ask = bars["bid_close"], bars["ask_close"]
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
    minute = local.hour * 60 + local.minute - OPEN_MIN
    angle = 2 * np.pi * minute / N_RTH_MIN
    columns = {"x_minute_of_day": minute, "x_time_of_day_sin": np.sin(angle),
               "x_time_of_day_cos": np.cos(angle)}
    # Monday is the reference category for a linear model with an intercept.
    for day, name in enumerate(("tue", "wed", "thu", "fri"), start=1):
        columns[f"x_weekday_{name}"] = (local.dayofweek == day).astype("int8")
    return pd.DataFrame(columns, index=local.tz_convert("UTC"))


def market_totals(prepared, names, exclude_peer):
    pool = [price[list(names)] for asset, (_, _, price) in prepared.items() if asset != exclude_peer]
    totals = pd.concat(pool).groupby(level="timestamp", sort=False)
    return totals.sum(), totals.count()


def peer_features(price, market, names, include_self_in_market):
    sums, counts = (table.reindex(price.index) for table in market)
    if include_self_in_market:
        own = price[list(names)]
        sums = sums - own.fillna(0)
        counts = counts - own.notna()
    return (sums / counts.where(counts > 0)).rename(columns=names)


def run(panel_path=None, out_path=None, *, extra_windows=(), model_ready=False, exclude_peer=None):
    if pd is None:
        raise ValueError("正式特征需要 pandas 和 NumPy，请运行 python -m pip install -r requirements.txt")
    panel_path = Path(panel_path or ROOT / "data/panel.csv")
    output = Path(out_path or ROOT / "data/features.csv")
    if panel_path.resolve() == output.resolve():
        raise ValueError("输入 panel 与输出 features 必须是不同的文件")
    if any(window < 2 or window >= N_RTH_MIN for window in extra_windows):
        raise ValueError("额外窗口必须是 2 至 389 分钟")
    windows = sorted(set(WINDOWS).union(extra_windows))
    panel, metadata = read_panel(panel_path)
    positions = panel.groupby("asset", sort=False).indices
    if exclude_peer is not None and (exclude_peer not in positions or len(positions) == 1):
        raise ValueError("--exclude-peer 需要输入中的一个资产，且至少还有一个其他资产")

    prepared = {}
    for asset, indices in positions.items():
        bars = minute_bars(panel.iloc[indices])
        segments = bars.index.to_series().diff().ne(pd.Timedelta(minutes=1)).cumsum()
        prepared[asset] = bars, segments, price_features(bars, segments, windows)

    peer_names = {"x_ret_1m": "x_other_assets_return"}
    peer_names.update({f"x_rv_{window}m": f"x_other_assets_rv_{window}m" for window in windows})
    market = market_totals(prepared, peer_names, exclude_peer)

    # P5's current CSV reader requires a realized label and comparable baseline.
    has_label = panel["target_end"].notna() & np.isfinite(panel[["rv", "y_log"]]).all(axis=1)
    has_baseline = np.isfinite(panel["baseline_pred_log"])
    eligible = has_label & has_baseline if model_ready else pd.Series(True, index=panel.index)
    if not eligible.any():
        raise ValueError("没有同时具备有效标签和历史基线的样本")

    output.parent.mkdir(parents=True, exist_ok=True)
    compression = {"method": "gzip", "compresslevel": 3} if output.suffix == ".gz" else None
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
            features = pd.concat([price, activity, quotes, calendar, peers], axis=1)
            features = features.replace([np.inf, -np.inf], np.nan)
            result = rows.join(features, on="timestamp", validate="many_to_one")
            result["x_past_log_rv"] = result["baseline_pred_log"]
            result["timestamp"] = result["timestamp"].dt.strftime("%Y-%m-%dT%H:%M:%S+00:00")
            other_features = [name for name in features if name not in EXAMPLE_FEATURES]
            result.to_csv(temporary, columns=[*metadata, *EXAMPLE_FEATURES, *other_features],
                          mode="w" if first else "a", header=first, index=False, chunksize=5000,
                          compression=compression)
            first = False
        temporary.replace(output)

    print(f"P2 已写入 {eligible.sum():,} 行，{len(EXAMPLE_FEATURES) + len(other_features)} 个特征 → {output}")
    if model_ready:
        print(f"样本筛选：{(~has_label).sum():,} 行缺有效标签，"
              f"{(has_label & ~has_baseline).sum():,} 行有标签但缺历史基线。")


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
    print(f"P2 合成数据接口演示：{len(features)} 行 → {output}")
    print("演示读取已有合成特征；正式构造使用 data/panel.csv。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--panel", type=Path, default=ROOT / "data/panel.csv", help="P1 的清洗面板")
    parser.add_argument("--out", type=Path, default=ROOT / "data/features.csv", help="输出 CSV，可用 .csv.gz")
    parser.add_argument("--extra-windows", type=int, nargs="+", default=(), help="额外的分钟窗口，默认已有 1/5/15/30")
    parser.add_argument("--model-ready", action="store_true", help="交给 P5 时只保留有有效标签和基线的行")
    parser.add_argument("--exclude-peer", help="留一资产实验中，排除该资产的同刻历史成交量标准分和参考池贡献")
    args = parser.parse_args()
    if args.demo:
        demo()
    else:
        try:
            run(args.panel, args.out, extra_windows=args.extra_windows,
                model_ready=args.model_ready, exclude_peer=args.exclude_peer)
        except (FileNotFoundError, ValueError) as error:
            parser.exit(2, f"P2 构造失败：{error}\n")
