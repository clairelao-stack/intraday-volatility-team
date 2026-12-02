"""P3：历史基线 / Ridge / Lasso；--demo 是手工模拟预测，不会训练模型。"""
import argparse
import csv
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PREDICTION_COLUMNS = ["model", "fold", "split", "asset", "timestamp", "horizon",
                      "target_end", "y_log", "y_pred_log", "baseline_pred_log"]

def run():
    # 输入 data/features.csv + results/splits.csv，按键合并；不自己重新切分。
    # TODO：实现 历史基线 / Ridge / Lasso，只选择 x_ 开头的数值列作为 X。
    # TODO：每资产 / pooled / pooled+ID及归一化；H=5/15/30 分别训练。
    # TODO：填补、缩放、归一化和调参只在训练期内；配合 P5 的留一资产划分。
    # 输出 results/predictions_linear.csv，格式与 examples/predictions.csv 一致。
    # 比较三种模式时可把模式写进 model 名，例如 ridge_pooled。
    # 拓展分类：与 P5 确定训练期高波动阈值，另交分类标签和概率。
    raise NotImplementedError("P3 在这里实现真实模型；--demo 只是演示接口。")

def demo():
    with (ROOT / "examples/features.csv").open(newline="") as f:
        features = list(csv.DictReader(f))
    with (ROOT / "examples/splits.csv").open(newline="") as f:
        splits = list(csv.DictReader(f))
    key = lambda r: (r["asset"], r["timestamp"], r["horizon"])
    lookup = {key(r): r for r in features}
    output_rows = []
    for split in splits:
        if split["split"] != "validation":
            continue  # demo 不打开最终 test，也不把训练预测当评估。
        row = lookup[key(split)]
        feature_columns = [column for column in row if column.startswith("x_")]
        assert feature_columns and all(math.isfinite(float(row[column])) for column in feature_columns)
        prediction = float(row["baseline_pred_log"]) + (0.02)
        output_rows.append({
            "model": "DEMO_LINEAR", "fold": split["fold"], "split": split["split"],
            **{column: row[column] for column in ["asset", "timestamp", "horizon", "target_end", "y_log", "baseline_pred_log"]},
            "y_pred_log": prediction,
        })
    output = ROOT / "results/demo_predictions_linear.csv"
    output.parent.mkdir(exist_ok=True)
    with output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=PREDICTION_COLUMNS)
        writer.writeheader()
        writer.writerows(output_rows)
    print(f"P3 合成接口演示：{len(output_rows)} 条手工模拟预测 → {output}")
    print("没有训练 历史基线 / Ridge / Lasso；不要把这些预测当真实结果。")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true")
    args = parser.parse_args()
    demo() if args.demo else run()
