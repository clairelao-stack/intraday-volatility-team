"""P5: time validation and forecast evaluation. Start with: python p5_validation_evaluation.py --demo

Core calculations use the standard library. --plots additionally needs matplotlib.
Real dates must be supplied explicitly; synthetic examples are never research results.
"""
import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent
NY = ZoneInfo("America/New_York")
EPSILON = 1e-8
VARIANCE_FLOOR = 1e-16
KEY = ("asset", "timestamp", "horizon")
SPLIT_COLUMNS = [*KEY, "fold", "split"]
FEATURE_INPUT_COLUMNS = [*KEY, "target_end", "rv", "y_log", "baseline_pred_log", "x_past_log_rv", "session_close"]
PRED_COLUMNS = ["model", "fold", "split", *KEY, "target_end", "y_log", "y_pred_log", "baseline_pred_log"]


# 1. Read/check the agreed CSV interface. Never match observations by row order.
def parse_time(value):
    timestamp = value if isinstance(value, datetime) else datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if timestamp.tzinfo is None or timestamp.utcoffset() is None:
        raise ValueError("timestamp 必须带时区，例如 2021-03-01T15:00:00+00:00")
    return timestamp.astimezone(timezone.utc)


def number(value):
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("数值不能是 NaN 或 infinity")
    return value


def positive(value, name):
    value = number(value)
    if value <= 0:
        raise ValueError(f"{name} 必须为正")
    return value


def row_key(row):
    return (str(row["asset"]), parse_time(row["timestamp"]).isoformat(), int(row["horizon"]))


def read_csv(path, columns=None, predicate=None):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        rows = [{key:value for key,value in row.items() if columns is None or key in columns}
                for row in csv.DictReader(handle) if predicate is None or predicate(row)]
    if not rows:
        raise ValueError(f"文件为空：{path}")
    return rows


def file_sha256(path):
    """Hash large feature and prediction files without loading them again in memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_csv(path, rows, columns=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if columns is None:
        columns = list(rows[0]) if rows else []
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def volatility(log_value, epsilon=EPSILON):
    try:
        result = max(math.exp(number(log_value)) - epsilon, 0.0)
    except OverflowError as error:
        raise ValueError("log RV 过大，反变换溢出") from error
    if not math.isfinite(result * result):
        raise ValueError("预测方差溢出")
    return result


def check_features(rows, epsilon=EPSILON):
    if not rows:
        raise ValueError("需要非空 features/panel 数据")
    checked, seen = [], set()
    for original in rows:
        row = {key:value for key,value in original.items() if key in FEATURE_INPUT_COLUMNS}
        asset, timestamp, horizon = row_key(row)
        if not asset or horizon not in (5, 15, 30):
            raise ValueError("asset 不能为空，horizon 只能为 5/15/30")
        if (asset, timestamp, horizon) in seen:
            raise ValueError(f"重复观测键：{(asset, timestamp, horizon)}")
        seen.add((asset, timestamp, horizon))
        start, end = parse_time(timestamp), parse_time(row["target_end"])
        if start.second or start.microsecond or end.second or end.microsecond:
            raise ValueError("清洗后的时间必须落在整分钟")
        if end - start != timedelta(minutes=horizon):
            raise ValueError("target_end 必须恰好为 timestamp + H 分钟")
        local, local_end = start.astimezone(NY), end.astimezone(NY)
        if (local.date() != local_end.date() or local.weekday() >= 5
                or not (570 <= local.hour * 60 + local.minute < 960)
                or local_end.hour * 60 + local_end.minute > 960):
            raise ValueError("标签跨交易日或普通常规交易时段")
        if row.get("session_close") and end > parse_time(row["session_close"]):
            raise ValueError("标签跨 session_close（含提前收盘）")
        row.update(asset=asset, timestamp=timestamp, horizon=horizon, target_end=end.isoformat())
        row["y_log"] = number(row["y_log"])
        if row.get("rv") not in (None, ""):
            rv = number(row["rv"])
            if rv < 0 or not math.isclose(math.log(rv + epsilon), row["y_log"], abs_tol=1e-7):
                raise ValueError("rv 与 y_log=log(rv+epsilon) 不一致")
        checked.append(row)
    return checked


# 2. Splits: explicit time windows, purged labels, optional nested folds and LOAO.
def make_time_split(rows, validation_start, validation_end, gap_minutes=30,
                    fold="fold_1", train_start=None, evaluation_split="validation"):
    start, end = parse_time(validation_start), parse_time(validation_end)
    if not rows or start >= end or evaluation_split not in ("validation", "test"):
        raise ValueError("数据、时间窗口或 split 名称无效")
    if gap_minutes < max(int(row["horizon"]) for row in rows):
        raise ValueError("gap 必须至少为输入数据最大的 H，单位是分钟而不是行数")
    first = parse_time(train_start) if train_start else None
    if first and first >= start:
        raise ValueError("训练开始必须早于验证/测试开始")
    output = []
    for row in rows:
        timestamp, target_end = parse_time(row["timestamp"]), parse_time(row["target_end"])
        if first and timestamp < first:
            continue
        if timestamp <= start - timedelta(minutes=gap_minutes) and target_end < start:
            split = "train"
        elif start <= timestamp < end and target_end < end:
            split = evaluation_split
        else:
            continue
        output.append({**dict(zip(KEY, row_key(row))), "fold": str(fold), "split": split})
    for horizon in {int(row["horizon"]) for row in rows}:
        groups = {r["split"] for r in output if r["horizon"] == horizon}
        if groups != {"train", evaluation_split}:
            raise ValueError(f"{fold} H={horizon} 的训练或评估样本为空，请检查数据覆盖")
    return output


def make_expanding_splits(rows, windows, gap_minutes=30, final_test=None, train_start=None):
    rows = check_features(rows)
    windows = [(parse_time(a), parse_time(b)) for a, b in windows]
    if not windows:
        raise ValueError("至少提供一个验证窗口")
    for i, (start, end) in enumerate(windows):
        if start >= end or (i and start < windows[i-1][1]):
            raise ValueError("验证窗口必须按时间升序、互不重叠")
    output = []
    for i, (start, end) in enumerate(windows, 1):
        output.extend(make_time_split(rows, start, end, gap_minutes, f"fold_{i}", train_start))
    if final_test:
        start, end = map(parse_time, final_test)
        if start < windows[-1][1]:
            raise ValueError("最终测试不能与验证期重叠或早于验证期结束")
        output.extend(make_time_split(rows, start, end, gap_minutes, "final_test", train_start, "test"))
    return output


def make_inner_splits(features, outer_splits, n_splits=3, gap_minutes=30):
    """Use only each outer fold's TRAIN rows; reserve the last n available days in turn."""
    if n_splits < 1:
        raise ValueError("inner folds 至少为 1")
    lookup = {row_key(r): r for r in features}
    output = []
    for fold in sorted({r["fold"] for r in outer_splits}):
        train = [lookup[row_key(r)] for r in outer_splits if r["fold"] == fold and r["split"] == "train"]
        days = sorted({parse_time(r["timestamp"]).astimezone(NY).date() for r in train})
        if len(days) <= n_splits:
            raise ValueError(f"{fold} 的训练交易日不足以建立 {n_splits} 个内层 folds")
        for i, day in enumerate(days[-n_splits:], 1):
            start = datetime.combine(day, datetime.min.time(), NY)
            output.extend(make_time_split(train, start, start + timedelta(days=1), gap_minutes, f"{fold}__inner_{i}"))
    return output


def make_loao_splits(outer_splits):
    """Preserve time cuts: other assets train, only the held-out asset validates/tests."""
    output = []
    for fold in sorted({r["fold"] for r in outer_splits}):
        base = [r for r in outer_splits if r["fold"] == fold]
        for asset in sorted({r["asset"] for r in base if r["split"] != "train"}):
            selected = [r for r in base if (r["split"] == "train" and r["asset"] != asset)
                        or (r["split"] != "train" and r["asset"] == asset)]
            if not any(r["split"] == "train" for r in selected):
                raise ValueError("留一资产实验至少需要两个资产")
            output.extend({**r, "fold": f"{fold}__loao_{asset}"} for r in selected)
    return output


def validate_splits(features, splits):
    """Audit external split files too; cannot verify how a teammate fit a scaler/model."""
    lookup = {row_key(r): r for r in features}
    seen, groups = set(), defaultdict(list)
    for original in splits:
        row = {**original, **dict(zip(KEY, row_key(original)))}
        identity = (row["fold"], row_key(row))
        if not str(row.get("fold", "")).strip() or identity in seen or row["split"] not in ("train", "validation", "test"):
            raise ValueError("split 键重复或 split 名称无效")
        if row_key(row) not in lookup:
            raise ValueError("splits 中存在 features 未提供的键")
        seen.add(identity)
        groups[(row["fold"], int(row["horizon"]))].append(row)
    if not groups:
        raise ValueError("splits 为空")
    for (fold, horizon), group in groups.items():
        train = [lookup[row_key(r)] for r in group if r["split"] == "train"]
        evaluation = [lookup[row_key(r)] for r in group if r["split"] != "train"]
        if not train or not evaluation:
            raise ValueError(f"{fold}: 缺少训练或评估样本")
        start = min(parse_time(r["timestamp"]) for r in evaluation)
        if any(parse_time(r["target_end"]) >= start or parse_time(r["timestamp"]) > start-timedelta(minutes=horizon) for r in train):
            raise ValueError(f"{fold}: 训练标签跨入评估期或 gap < H")
        if "__loao_" in fold:
            held = {r["asset"] for r in evaluation}
            if len(held) != 1 or held & {r["asset"] for r in train}:
                raise ValueError("留出资产出现在训练集")
    return lookup


# 3. Metrics with explicit edge cases; no dependency on sklearn/scipy.
def average_ranks(values):
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and values[order[j]] == values[order[i]]:
            j += 1
        for position in order[i:j]:
            ranks[position] = (i + j + 1) / 2
        i = j
    return ranks


def spearman(actual, predicted):
    a, b = average_ranks(actual), average_ranks(predicted)
    am, bm = sum(a)/len(a), sum(b)/len(b)
    denominator = math.sqrt(sum((x-am)**2 for x in a) * sum((x-bm)**2 for x in b))
    return None if denominator == 0 else sum((x-am)*(y-bm) for x,y in zip(a,b))/denominator


def regression_metrics(rows, epsilon=EPSILON, variance_floor=VARIANCE_FLOOR):
    positive(epsilon, "epsilon"); positive(variance_floor, "variance_floor")
    if not rows:
        raise ValueError("指标输入为空")
    actual = [number(r["y_log"]) for r in rows]
    predicted = [number(r["y_pred_log"]) for r in rows]
    baseline = [number(r["baseline_pred_log"]) for r in rows]
    error = sum((a-p)**2 for a,p in zip(actual,predicted))
    base_error = sum((a-b)**2 for a,b in zip(actual,baseline))
    actual_rv = [volatility(v,epsilon) for v in actual]
    predicted_rv = [volatility(v,epsilon) for v in predicted]
    actual_var = [max(v*v, variance_floor) for v in actual_rv]
    predicted_var = [max(v*v, variance_floor) for v in predicted_rv]
    losses = []
    for actual_v, predicted_v in zip(actual_var, predicted_var):
        ratio = actual_v / predicted_v
        # log(a)-log(b) is safe even when a/b underflows toward zero.
        loss = ratio - (math.log(actual_v)-math.log(predicted_v)) - 1
        if not math.isfinite(loss):
            raise ValueError("QLIKE 溢出，请检查预测尺度")
        losses.append(max(loss, 0.0))
    return {"n": len(rows), "mae_log": sum(abs(a-p) for a,p in zip(actual,predicted))/len(rows),
            "mae_rv": sum(abs(a-p) for a,p in zip(actual_rv,predicted_rv))/len(rows),
            "rmse_log": math.sqrt(error/len(rows)), "r2_oos": None if base_error == 0 else 1-error/base_error,
            "qlike": sum(losses)/len(rows), "spearman": spearman(actual_rv,predicted_rv),
            "actual_variance_floored": sum(v*v < variance_floor for v in actual_rv),
            "predicted_variance_floored": sum(v*v < variance_floor for v in predicted_rv)}


def precision_recall_curve(labels, probabilities):
    """Group tied probabilities; points in descending-threshold order, starting at (0,1)."""
    positives = sum(labels)
    points, tp, fp = [{"recall": 0.0, "precision": 1.0, "threshold": None}], 0, 0
    ordered = sorted(zip(probabilities, labels), reverse=True)
    i = 0
    while i < len(ordered):
        threshold = ordered[i][0]
        while i < len(ordered) and ordered[i][0] == threshold:
            tp += ordered[i][1]; fp += 1-ordered[i][1]; i += 1
        points.append({"recall": tp/positives if positives else 0.0,
                       "precision": tp/(tp+fp), "threshold": threshold})
    return points


def classification_metrics(rows, probability_threshold=0.5, bins=10):
    if not rows or not 0 <= probability_threshold <= 1 or bins < 1:
        raise ValueError("分类输入/阈值/分箱无效")
    raw_labels = [number(r["y_high"]) for r in rows]
    if any(y not in (0,1) for y in raw_labels):
        raise ValueError("分类标签须精确为 0 或 1")
    labels = [int(y) for y in raw_labels]
    probabilities = [number(r["p_high"]) for r in rows]
    if any(not 0 <= p <= 1 for p in probabilities):
        raise ValueError("分类标签须为 0/1，p_high 须为 [0,1] 的概率")
    points = precision_recall_curve(labels, probabilities)
    ap = sum((b["recall"]-a["recall"])*b["precision"] for a,b in zip(points,points[1:])) if sum(labels) else None
    predicted = [int(p >= probability_threshold) for p in probabilities]
    tp = sum(y*p for y,p in zip(labels,predicted))
    calibration = []
    for index in range(bins):
        selected = [(y,p) for y,p in zip(labels,probabilities) if min(int(p*bins),bins-1) == index]
        if selected:
            calibration.append({"bin_left": index/bins, "bin_right": (index+1)/bins,
                                "n": len(selected), "mean_probability": sum(p for _,p in selected)/len(selected),
                                "positive_fraction": sum(y for y,_ in selected)/len(selected)})
    metrics = {"n": len(rows), "positives": sum(labels), "positive_rate": sum(labels)/len(rows),
               "pr_auc_ap": ap, "recall": None if not sum(labels) else tp/sum(labels),
               "precision": None if not sum(predicted) else tp/sum(predicted),
               "probability_threshold": probability_threshold,
               "brier": sum((y-p)**2 for y,p in zip(labels,probabilities))/len(rows),
               "ece": sum(c["n"]*abs(c["mean_probability"]-c["positive_fraction"]) for c in calibration)/len(rows)}
    return metrics, calibration, points


# 4. All high-volatility thresholds and market-regime cutoffs fit TRAIN rows only.
def quantile(values, q):
    if not values or not 0 <= q <= 1:
        raise ValueError("分位数需要非空样本和有效 q")
    values = sorted(values)
    position = (len(values)-1)*q
    low, high = math.floor(position), math.ceil(position)
    return values[low] + (values[high]-values[low])*(position-low)


def market_history(panel, splits):
    """Use all assets at each split time, even when a future label is missing."""
    needed = {row_key(row)[1:] for row in splits}
    with Path(panel).open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["baseline_pred_log"] and row_key(row)[1:] in needed:
                yield row


def training_context(features, splits, epsilon=EPSILON, panel=None):
    lookup = validate_splits(features,splits)
    asset_rv, pooled_rv = defaultdict(list), defaultdict(list)
    train_times, train_assets = defaultdict(set), defaultdict(set)
    for split in splits:
        if split["split"] != "train":
            continue
        row = lookup[row_key(split)]
        fold,horizon = split["fold"],int(row["horizon"])
        rv = volatility(row["y_log"],epsilon)
        asset_rv[(fold,row["asset"],horizon)].append(rv)
        pooled_rv[(fold,horizon)].append(rv)
        train_times[(fold,horizon)].add(row_key(row)[1])
        train_assets[(fold,horizon)].add(row["asset"])
    thresholds = {key: quantile(values,.9) for key,values in asset_rv.items()}
    pooled = {key: quantile(values,.9) for key,values in pooled_rv.items()}
    # In LOAO, omit held-out assets from the regime proxy as well.
    past = defaultdict(dict)
    history = market_history(panel, splits) if panel is not None else features
    for row in history:
        if panel is None and "x_past_log_rv" in row:
            value = row["x_past_log_rv"]
        else:
            value = row.get("baseline_pred_log")
        if value in (None, ""):
            raise ValueError("市场状态需要过去 RV（x_past_log_rv 或 baseline_pred_log）")
        timestamp, horizon = row_key(row)[1:]
        past[(horizon, timestamp)][row["asset"]] = volatility(value, epsilon)
    market_mean, regimes = {}, {}
    for (fold, horizon), assets in train_assets.items():
        for (h, timestamp), values in past.items():
            if h != horizon:
                continue
            available = [value for asset, value in values.items() if asset in assets]
            if available:
                market_mean[(fold, horizon, timestamp)] = sum(available) / len(available)
        means = [market_mean.get((fold, horizon, t)) for t in train_times[(fold, horizon)]]
        if None in means:
            raise ValueError("市场状态缺少训练期历史波动率，请核对 P1 panel 与 splits")
        regimes[(fold, horizon)] = (quantile(means, 1/3), quantile(means, 2/3))
    return {"thresholds":thresholds,"pooled_thresholds":pooled,"regimes":regimes,"market_mean":market_mean}



def time_bucket(timestamp):
    local = parse_time(timestamp).astimezone(NY)
    minute = local.hour*60+local.minute
    return "open_0930_1030" if minute < 630 else "midday_1030_1500" if minute < 900 else "close_1500_1600"


def attach_context(rows, context, epsilon=EPSILON):
    output=[]
    for row in rows:
        fold,horizon=row["fold"],int(row["horizon"])
        key=(fold,row["asset"],horizon)
        threshold=context["thresholds"].get(key)
        source="asset_train"
        if threshold is None:
            threshold=context["pooled_thresholds"][(fold,horizon)]
            source="pooled_train_unseen_asset"
        market=context["market_mean"].get((fold,horizon,row_key(row)[1]))
        low,high=context["regimes"][(fold,horizon)]
        enriched={**row,"high_vol_threshold":threshold,"threshold_source":source,
                  "y_high":int(volatility(row["y_log"],epsilon)>threshold),
                  "time_bucket":time_bucket(row["timestamp"]),
                  "market_regime":"unavailable" if market is None else "low" if market<=low else "mid" if market<=high else "high"}
        if row.get("y_high") not in (None,"") and number(row["y_high"]) != enriched["y_high"]:
            raise ValueError("模型提供的 y_high 与训练期阈值定义不一致")
        if row.get("high_vol_threshold") not in (None,"") and not math.isclose(number(row["high_vol_threshold"]),threshold,rel_tol=1e-7,abs_tol=1e-12):
            raise ValueError("模型的高波动阈值与 P5 的训练阈值不一致")
        output.append(enriched)
    return output


# 5. Compare the SAME observations and labels; disclose every dropped observation.
def align_predictions(predictions, features, splits, include_test=False):
    lookup=validate_splits(features,splits)
    split_lookup={(r["fold"],row_key(r)):r["split"] for r in splits}
    seen,groups=set(),defaultdict(lambda:defaultdict(dict))
    eligible_counts=defaultdict(int)
    for split_row in splits:
        eligible_counts[(split_row["fold"],split_row["split"],int(split_row["horizon"]))]+=1
    for original in predictions:
        if not all(original.get(column) not in (None,"") for column in PRED_COLUMNS):
            raise ValueError("预测表缺少必需列或值，参照 examples/predictions.csv")
        row={**original,**dict(zip(KEY,row_key(original)))}
        if row["split"] not in ("validation","test") or (row["split"]=="test" and not include_test):
            raise ValueError("仅评估 validation；最终测试须在方法冻结后显式加 --include-test")
        key=row_key(row)
        identity=(row["model"],row["fold"],row["split"],key)
        if identity in seen:
            raise ValueError(f"重复预测：{identity}")
        seen.add(identity)
        if split_lookup.get((row["fold"],key))!=row["split"]:
            raise ValueError("预测键/组别不属于 P5 splits，或错误混入训练数据")
        truth=lookup[key]
        if parse_time(row["target_end"])!=parse_time(truth["target_end"]):
            raise ValueError("预测表 target_end 与 features 不一致")
        row["target_end"]=truth["target_end"]
        for column in ["y_log","baseline_pred_log"]:
            row[column]=number(row[column])
            if not math.isclose(row[column],number(truth[column]),rel_tol=1e-9,abs_tol=1e-9):
                raise ValueError(f"预测表 {column} 与共同真值/基线不一致")
        row["y_pred_log"]=number(row["y_pred_log"])
        groups[(row["fold"],row["split"],row["horizon"])][row["model"]][key]=row
    if not groups:
        raise ValueError("没有可评估的预测")
    # If every model skips the same fold or horizon, comparing model names alone misses it.
    requested = {split for _, split, _ in groups}
    missing = [key for key in eligible_counts if key[1] in requested and key not in groups]
    if missing:
        raise ValueError(f"整组预测缺失（fold, split, H）：{missing}。单独评估可用 --fold 或 --horizon。")
    models={r["model"] for r in predictions}
    aligned,audit=[],[]
    for (fold,split,horizon),by_model in groups.items():
        if set(by_model)!=models:
            raise ValueError(f"{fold}/H={horizon} 缺少某模型，不能公平比较")
        common=set.intersection(*(set(rows) for rows in by_model.values()))
        if not common:
            raise ValueError("各模型没有共同评估样本")
        for model,rows in sorted(by_model.items()):
            aligned.extend(rows[key] for key in sorted(common))
            audit.append({"fold":fold,"split":split,"horizon":horizon,"model":model,
                          "eligible_n":eligible_counts[(fold,split,horizon)],
                          "input_n":len(rows),"common_n":len(common),"dropped_n":len(rows)-len(common)})
    return aligned,audit


def grouped_results(rows, probability_threshold=.5, bins=10, epsilon=EPSILON, variance_floor=VARIANCE_FLOOR):
    groups=defaultdict(list)
    for row in rows:
        for dimension in ["overall","asset","time_bucket","market_regime"]:
            value="all" if dimension=="overall" else row[dimension]
            groups[(row["model"],row["fold"],row["split"],int(row["horizon"]),dimension,value)].append(row)
    regression,classification,calibration,curves=[],[],[],[]
    for key,samples in sorted(groups.items()):
        metadata=dict(zip(["model","fold","split","horizon","group_by","group"],key))
        regression.append({**metadata,**regression_metrics(samples,epsilon,variance_floor)})
        available=[r for r in samples if r.get("p_high") not in (None,"")]
        if available and len(available)!=len(samples):
            raise ValueError("同一模型/组的分类概率只提供部分样本，请补齐或整组省略")
        if available:
            metrics,binned,points=classification_metrics(available,probability_threshold,bins)
            classification.append({**metadata,**metrics})
            if key[4]=="overall":
                calibration.extend({**metadata,**point} for point in binned)
                curves.extend({**metadata,**point} for point in points)
    return regression,classification,calibration,curves


# 6. Plots are descriptive OOS summaries. No iid p-values for overlapping labels.
def make_plots(rows, output, probability_threshold=.5, bins=10, epsilon=EPSILON, variance_floor=VARIANCE_FLOOR):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise ValueError("绘图需要 matplotlib：python -m pip install matplotlib") from error
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    splits=sorted({row["split"] for row in rows})
    if len(splits)>1:
        for split in splits:
            make_plots([row for row in rows if row["split"]==split],output/split,probability_threshold,bins,epsilon,variance_floor)
        return
    synthetic=all(row["model"].startswith("DEMO_") for row in rows)
    groups=defaultdict(list)
    for row in rows:
        groups[(row["model"],int(row["horizon"]))].append(row)
    summaries=[(f"{model} / H={horizon}",regression_metrics(sample,epsilon,variance_floor)) for (model,horizon),sample in sorted(groups.items())]
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(12, max(4, len(summaries)*.35)), layout="constrained")
    names = [name for name, _ in summaries]
    rmse = [metrics["rmse_log"] for _, metrics in summaries]
    qlike = [metrics["qlike"] for _, metrics in summaries]
    axes[0].barh(names, rmse, color="#248d94")
    axes[0].invert_yaxis()
    axes[0].set_title("RMSE on log RV (lower is better)")
    # Near-zero variance forecasts can make one QLIKE loss dwarf the others.
    # Change only the display scale, never the values used in the CSV.
    if min(qlike) > 0 and max(qlike) > 100 * min(qlike):
        axes[1].scatter(qlike, names, color="#248d94")
        axes[1].set_xscale("log")
        axes[1].set_title("QLIKE (log scale, lower is better)")
    else:
        axes[1].barh(names, qlike, color="#248d94")
        axes[1].set_title("QLIKE on variance (lower is better)")
    for ax in axes:
        ax.grid(axis="x", alpha=.2)
    fig.suptitle("Placeholder predictions — integration only" if synthetic else "Out-of-sample comparison")
    fig.savefig(output/"model_comparison.png",dpi=160);plt.close(fig)
    model_count=len({row["model"] for row in rows})
    fig,axes=plt.subplots(1,3,figsize=(15,4+.22*math.ceil(model_count/2)),layout="constrained")
    horizons = sorted({int(row["horizon"]) for row in rows})
    scope = f"H={horizons[0]} min" if len(horizons) == 1 else "horizons pooled"
    for ax,dimension in zip(axes,["asset","time_bucket","market_regime"]):
        grouped=defaultdict(list)
        for row in rows:
            grouped[(row["model"],row[dimension])].append(row)
        order={"low":0,"mid":1,"high":2,"unavailable":3,"open_0930_1030":0,"midday_1030_1500":1,"close_1500_1600":2}
        labels=sorted({key[1] for key in grouped},key=lambda label:(order.get(label,0),label))
        for model in sorted({key[0] for key in grouped}):
            values=[regression_metrics(grouped[(model,label)],epsilon,variance_floor)["rmse_log"] if (model,label) in grouped else math.nan for label in labels]
            ax.plot(labels,values,marker="o",label=model)
        ax.set_title(f"RMSE by {dimension.replace('_', ' ')} ({scope})")
        ax.tick_params(axis="x", labelrotation=45)
        ax.grid(alpha=.2)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside lower center",ncol=2,fontsize=7)
    fig.suptitle("Placeholder predictions — grouped errors" if synthetic else f"{splits[0]} — grouped errors")
    fig.savefig(output/"group_comparison.png",dpi=160);plt.close(fig)
    eligible={key:sample for key,sample in groups.items() if all(r.get("p_high") not in (None,"") for r in sample)}
    if eligible:
        fig,axes=plt.subplots(1,2,figsize=(15,5+.22*math.ceil(len(eligible)/3)),layout="constrained")
        for (model,horizon),sample in sorted(eligible.items()):
            _,binned,points=classification_metrics(sample,probability_threshold,bins)
            label=f"{model} / H={horizon}"
            axes[0].step([p["recall"] for p in points],[p["precision"] for p in points],where="pre",label=label)
            axes[1].plot([p["mean_probability"] for p in binned],[p["positive_fraction"] for p in binned],marker="o",label=label)
        axes[0].set(xlabel="Recall",ylabel="Precision",title="Precision–recall (AP convention)",xlim=(0,1),ylim=(0,1.02))
        axes[1].plot([0,1],[0,1],"k--",alpha=.5)
        axes[1].set(xlabel="Mean predicted probability",ylabel="Observed positive fraction",title="Calibration (diagnostic only)",xlim=(0,1),ylim=(0,1.02))
        handles,labels=axes[0].get_legend_handles_labels()
        fig.legend(handles,labels,loc="outside lower center",ncol=3,fontsize=7)
        fig.suptitle("Placeholder predictions — classification" if synthetic else f"{splits[0]} — classification")
        fig.savefig(output/"classification.png",dpi=160);plt.close(fig)


def write_training_context(output, context):
    output=Path(output)
    thresholds=[{"fold":fold,"asset":asset,"horizon":horizon,"threshold":value,"source":"asset_train"} for (fold,asset,horizon),value in context["thresholds"].items()]
    thresholds.extend({"fold":fold,"asset":"__UNSEEN_ASSET_FALLBACK__","horizon":horizon,"threshold":value,"source":"pooled_train"} for (fold,horizon),value in context["pooled_thresholds"].items())
    write_csv(output/"training_thresholds.csv",thresholds)
    write_csv(output/"market_regime_cutoffs.csv",[{"fold":fold,"horizon":horizon,"low_cutoff":cutoffs[0],"high_cutoff":cutoffs[1]} for (fold,horizon),cutoffs in context["regimes"].items()])


def evaluate(predictions, features, splits, output, include_test=False, plots=False,
             probability_threshold=.5, bins=10, epsilon=EPSILON, variance_floor=VARIANCE_FLOOR,
             panel=None):
    positive(epsilon,"epsilon");positive(variance_floor,"variance_floor")
    if not 0 <= probability_threshold <= 1 or bins < 1:
        raise ValueError("概率阈值必须在 [0,1]，校准分箱数必须为正")
    features=check_features(features,epsilon)
    aligned,audit=align_predictions(predictions,features,splits,include_test)
    context=training_context(features,splits,epsilon,panel=panel)
    rows=attach_context(aligned,context,epsilon)
    regression,classification,calibration,curves=grouped_results(rows,probability_threshold,bins,epsilon,variance_floor)
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    write_csv(output/"metrics.csv",regression)
    write_csv(output/"classification_metrics.csv",classification,["model","fold","split","horizon","group_by","group","n","positives","positive_rate","pr_auc_ap","recall","precision","probability_threshold","brier","ece"])
    write_csv(output/"calibration.csv",calibration,["model","fold","split","horizon","group_by","group","bin_left","bin_right","n","mean_probability","positive_fraction"])
    write_csv(output/"precision_recall.csv",curves,["model","fold","split","horizon","group_by","group","recall","precision","threshold"])
    write_csv(output/"comparison_audit.csv",audit)
    write_training_context(output,context)
    if plots:
        make_plots(rows,output/"figures",probability_threshold,bins,epsilon,variance_floor)
    metadata={"synthetic_only":all(r["model"].startswith("DEMO_") for r in rows),"evaluated_n":len(rows),
              "test_unlocked":include_test,"epsilon":epsilon,"variance_floor":variance_floor,
              "probability_threshold":probability_threshold,"calibration_bins":bins,
              "qlike":"v/vhat - log(v/vhat) - 1; both variances floored; v=(exp(y_log)-epsilon)_+^2",
              "pr_auc":"non-interpolated average precision; undefined if no positives",
              "market_regime":"mean contemporaneous PAST RV across available training assets; held-out assets excluded; train-only terciles, equal weight per timestamp",
              "market_history_source":"panel" if panel is not None else "features (coverage may depend on label availability)",
              "unseen_asset_threshold":"pooled training RV per fold/H; never fit held-out asset thresholds",
              "undefined_metrics":"empty CSV cells / JSON null; never replaced by zero",
              "classification_models_missing_probabilities":sorted({r["model"] for r in rows if r.get("p_high") in (None,"")}),
              "limitations":["P1 must verify exchange holidays, early close and missing-minute continuity; P5 checks timestamps and optional session_close only.",
                              "CSV checks cannot prove that model scalers, tuning and feature transforms used training data only.",
                              "No iid significance claims: adjacent forward targets overlap.",
                              "Exponentiating a log-RV point forecast is a declared back-transform, not an unbiased conditional variance estimate."],
              "created_utc":datetime.now(timezone.utc).isoformat(),"code_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (output/"metadata.json").write_text(json.dumps(metadata,ensure_ascii=False,indent=2)+"\n")
    return {"aligned":rows,"audit":audit,"regression":regression,"classification":classification,"metadata":metadata}


# 7. Small, independently runnable demo; models are hand-made synthetic placeholders.
def demo(plots=False, output=None):
    features=check_features(read_csv(ROOT/"examples/features.csv",FEATURE_INPUT_COLUMNS))
    splits=make_time_split(features,"2021-03-03T00:00:00+00:00","2021-03-04T00:00:00+00:00",fold="demo_1")
    predictions=read_csv(ROOT/"examples/predictions.csv")
    context=training_context(features,splits)
    for row in predictions:
        threshold=context["thresholds"][(row["fold"],row["asset"],int(row["horizon"]))]
        # Depends only on the past baseline and training threshold, never the future label.
        score=2*(number(row["baseline_pred_log"])-math.log(threshold+EPSILON))
        row["p_high"]=1/(1+math.exp(-score))
    output=Path(output or ROOT/"results/p5_demo")
    result=evaluate(predictions,features,splits,output,plots=plots)
    write_csv(output/"splits.csv",splits,SPLIT_COLUMNS)
    write_csv(output/"inner_splits.csv",make_inner_splits(features,splits,n_splits=1),SPLIT_COLUMNS)
    write_csv(output/"loao_splits.csv",make_loao_splits(splits),SPLIT_COLUMNS)
    print(f"P5 演示完成：{len(result['regression'])} 行回归指标，{len(result['classification'])} 行分类指标。")
    print(f"输出：{output.resolve()}；全部是合成数据，不是正式研究结果。")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo",action="store_true",help="用已有合成样本独立运行完整 P5")
    parser.add_argument("--plots",action="store_true",help="同时生成 PNG 图（需 matplotlib）")
    parser.add_argument("--output",type=Path,help="输出文件夹")
    commands=parser.add_subparsers(dest="command")
    split_parser=commands.add_parser("splits",help="生成统一时间划分，日期由团队确认后提供")
    split_parser.add_argument("--features",type=Path,default=ROOT/"data/features.csv")
    split_parser.add_argument("--window",nargs=2,action="append",required=True,metavar=("START","END"))
    split_parser.add_argument("--final-test",nargs=2,metavar=("START","END"))
    split_parser.add_argument("--train-start")
    split_parser.add_argument("--gap",type=int,default=30)
    split_parser.add_argument("--inner",type=int,default=0,help="每个外层训练期内生成几个日级内层 folds")
    split_parser.add_argument("--loao",action="store_true")
    evaluation=commands.add_parser("evaluate",help="检查模型预测并输出统一指标")
    evaluation.add_argument("--predictions",type=Path,nargs="+",required=True)
    evaluation.add_argument("--features",type=Path,default=ROOT/"data/features.csv")
    evaluation.add_argument("--splits",type=Path,default=ROOT/"results/splits.csv")
    evaluation.add_argument("--include-test",action="store_true",help="方法冻结后才可启用最终测试")
    evaluation.add_argument("--probability-threshold",type=float,default=.5)
    evaluation.add_argument("--bins",type=int,default=10)
    evaluation.add_argument("--epsilon",type=float,default=EPSILON)
    evaluation.add_argument("--variance-floor",type=float,default=VARIANCE_FLOOR)
    evaluation.add_argument("--horizon",type=int,choices=[5,15,30],help="大数据时按单个 H 评估")
    evaluation.add_argument("--fold",help="大数据时按单个 fold 评估")
    for subparser in (split_parser,evaluation):
        subparser.add_argument("--output",type=Path,default=argparse.SUPPRESS)
        subparser.add_argument("--panel",type=Path,help="用于市场波动分组的完整 P1 面板，保留无未来标签的分钟")
    evaluation.add_argument("--plots",action="store_true",default=argparse.SUPPRESS)
    args=parser.parse_args()
    if args.command in ("splits", "evaluate") and args.panel is None:
        if args.features.resolve() == ROOT/"data/features.csv" and (ROOT/"data/panel.csv").is_file():
            args.panel = ROOT/"data/panel.csv"
        else:
            print("未提供 --panel，市场波动分组仅使用特征表中的资产。正式评估请传入完整 P1 面板。")
    try:
        if args.demo:
            if args.command:
                parser.error("--demo 不与子命令一起使用")
            demo(args.plots,args.output)
        elif args.command=="splits":
            features=check_features(read_csv(args.features,FEATURE_INPUT_COLUMNS))
            rows=make_expanding_splits(features,args.window,args.gap,args.final_test,args.train_start)
            output=args.output or ROOT/"results"
            write_csv(output/"splits.csv",rows,SPLIT_COLUMNS)
            context_splits=list(rows)
            if args.inner:
                inner=make_inner_splits(features,rows,args.inner,args.gap)
                write_csv(output/"inner_splits.csv",inner,SPLIT_COLUMNS)
                context_splits.extend(inner)
            if args.loao:
                loao=make_loao_splits(rows)
                write_csv(output/"loao_splits.csv",loao,SPLIT_COLUMNS)
                context_splits.extend(loao)
            write_training_context(output,training_context(features,context_splits,panel=args.panel))
            counts=defaultdict(int)
            for row in rows:
                counts[(row["fold"],row["split"],row["asset"],row["horizon"])]+=1
            write_csv(output/"split_counts.csv",[{**dict(zip(["fold","split","asset","horizon"],key)),"n":n} for key,n in sorted(counts.items())])
            (output/"split_spec.json").write_text(json.dumps({"validation_windows":args.window,"final_test":args.final_test,"gap_minutes":args.gap,"train_start":args.train_start,"input_sha256":file_sha256(args.features)},indent=2)+"\n")
            print(f"时间划分完成：{output.resolve()}；最终测试指标仍默认封存。")
        elif args.command=="evaluate":
            selected=lambda row: (args.horizon is None or int(row["horizon"])==args.horizon) and (args.fold is None or row["fold"]==args.fold)
            splits=read_csv(args.splits,predicate=selected)
            needed = {row_key(row)[1:] for row in splits}
            features = read_csv(args.features, FEATURE_INPUT_COLUMNS,
                                predicate=lambda row: row_key(row)[1:] in needed)
            predictions=[row for path in args.predictions for row in read_csv(path,predicate=selected)]
            output=args.output or ROOT/"results/p5_evaluation"
            result=evaluate(predictions,features,splits,output,args.include_test,args.plots,args.probability_threshold,args.bins,args.epsilon,args.variance_floor,panel=args.panel)
            metadata=result["metadata"]
            metadata["selection"]={"fold":args.fold,"horizon":args.horizon}
            metadata["input_sha256"]={str(path):file_sha256(path) for path in [args.features,args.splits,*args.predictions]}
            if args.panel:
                metadata["input_sha256"][str(args.panel)]=file_sha256(args.panel)
            (output/"metadata.json").write_text(json.dumps(metadata,ensure_ascii=False,indent=2)+"\n")
            print(f"评估完成：{output.resolve()}；共同样本 {metadata['evaluated_n']} 条模型预测。")
            if metadata["classification_models_missing_probabilities"]:
                print("以下模型缺少 p_high，相关组未计算分类指标：" + ", ".join(metadata["classification_models_missing_probabilities"]))
        else:
            parser.print_help()
            print("\n先运行：python p5_validation_evaluation.py --demo")
    except (ValueError,KeyError,FileNotFoundError) as error:
        parser.exit(2,f"P5 检查失败：{error}\n")


if __name__=="__main__":
    main()
