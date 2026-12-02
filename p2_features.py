"""P2：特征工程；--demo 只检查并复制合成特征表。"""
import argparse
import csv
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def run():
    # 输入 data/panel.csv；输出 data/features.csv。
    # TODO：价格/波动率、交易活跃度、报价/流动性、日历/跨资产四组特征。
    # 保留 asset/timestamp/horizon、rv/y_log/target_end/baseline_pred_log。
    # 跨资产特征排除自身，只用当前/过去信息；训练统计量由 fold 内拟合。
    # 所有特征列用 x_ 开头，P3/P4 自动选择；不要把未来标签加入特征。
    raise NotImplementedError("P2 在这里实现真实特征；先用 --demo 看交接格式。")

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
    print("真实特征尚未计算；请完成 run() 中的 TODO。")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true")
    args = parser.parse_args()
    demo() if args.demo else run()
