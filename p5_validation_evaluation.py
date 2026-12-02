"""P5（你）：时间划分与评估。demo 使用合成数据，现有三个指标供起步。"""
import argparse
import csv
import math
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def parse_time(value):
    timestamp = datetime.fromisoformat(value)
    if timestamp.tzinfo is None or timestamp.utcoffset() is None:
        raise ValueError("时间必须带时区")
    return timestamp

def make_time_split(rows, validation_start, validation_end, gap_minutes=30, fold="fold_1"):
    """一个 expanding fold 的起步实现；全资产共用时间边界，gap 用分钟。

    前提：P1 已排除跨收盘/非交易区间标签。最终 test 与内层调参 folds 另补。
    """
    start, end = parse_time(validation_start), parse_time(validation_end)
    if not rows:
        raise ValueError("需要非空数据")
    if start >= end:
        raise ValueError("验证开始时间必须早于结束时间")
    if gap_minutes < max(int(row["horizon"]) for row in rows):
        raise ValueError("gap 必须至少为 H 分钟")
    output = []
    for row in rows:
        timestamp, target_end = parse_time(row["timestamp"]), parse_time(row["target_end"])
        if timestamp < start - timedelta(minutes=gap_minutes) and target_end < start:
            split = "train"
        elif start <= timestamp < end and target_end < end:
            split = "validation"
        else:
            continue
        output.append({**{key: row[key] for key in ["asset", "timestamp", "horizon"]},
                       "fold": fold, "split": split})
    return output

def regression_metrics(rows):
    """三个 log RV 指标；同组真实值、预测和历史基线必须一一对应。"""
    actual = [float(row["y_log"]) for row in rows]
    predicted = [float(row["y_pred_log"]) for row in rows]
    baseline = [float(row["baseline_pred_log"]) for row in rows]
    if not rows or not all(math.isfinite(v) for vector in (actual, predicted, baseline) for v in vector):
        raise ValueError("需要非空、有限且对应的数值")
    squared_error = sum((y-p)**2 for y,p in zip(actual,predicted))
    baseline_error = sum((y-b)**2 for y,b in zip(actual,baseline))
    return {"n": len(rows), "mae_log": sum(abs(y-p) for y,p in zip(actual,predicted))/len(rows),
            "rmse_log": math.sqrt(squared_error/len(rows)),
            "r2_oos": "" if baseline_error == 0 else 1-squared_error/baseline_error}

def run():
    # TODO 1：按真实覆盖确定 expanding folds、最终 test，输出 results/splits.csv。
    # TODO 2：补内层时间 folds、留一资产划分和泄漏检查，与 P3/P4 对接。
    # TODO 3：读取 predictions_linear.csv / predictions_tree.csv，按键检查共同样本。
    # TODO 4：补 QLIKE（方差尺度、反变换/零值政策）、Spearman。
    # TODO 5：分类 PR-AUC/recall/校准；按资产/H/时段/市场状态汇总并画图。
    # 输出 results/metrics.csv 与图；阈值、时段归一化和状态边界只用训练期确定。
    raise NotImplementedError("P5 在这里补完整验证/评估；--demo 可先独立运行。")

def demo():
    with (ROOT / "examples/features.csv").open(newline="") as f:
        features = list(csv.DictReader(f))
    splits = make_time_split(features, "2021-03-03T00:00:00+00:00",
                             "2021-03-04T00:00:00+00:00", fold="demo_1")
    with (ROOT / "examples/predictions.csv").open(newline="") as f:
        predictions = list(csv.DictReader(f))
    groups = defaultdict(list)
    for row in predictions:
        assert row["split"] == "validation"
        groups[(row["model"], row["horizon"])].append(row)
    metrics = [{"model": model, "horizon": horizon, **regression_metrics(rows)}
               for (model,horizon), rows in groups.items()]
    (ROOT / "results").mkdir(exist_ok=True)
    for filename, rows in [("demo_splits.csv", splits), ("demo_metrics.csv", metrics)]:
        with (ROOT / "results" / filename).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(f"P5 合成接口演示：{len(splits)} 个训练/验证样本，{len(metrics)} 行指标。")
    print("结果在 results/demo_splits.csv 和 results/demo_metrics.csv；这不是正式评估。")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true")
    args = parser.parse_args()
    demo() if args.demo else run()
