"""P1：真实数据清洗与标签；--demo 只复制合成样本展示交接格式。"""
import argparse
import csv
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def run():
    # TODO 1：分别解析 Trade/Bid/Ask，按 asset + timestamp 合并。
    # TODO 2：确认源时区、交易时段、bar 起止，处理异常与缺失。
    # TODO 3：为 H=5/15/30 构建 rv/y_log/target_end 和历史基线。
    # 输出 data/panel.csv；列名和含义参照 examples/panel.csv 与 README。
    raise NotImplementedError("P1 在这里实现真实数据处理；先用 --demo 看交接格式。")

def demo():
    source = ROOT / "examples/panel.csv"
    with source.open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert len({(r["asset"], r["timestamp"], r["horizon"]) for r in rows}) == len(rows)
    output = ROOT / "data/demo_panel.csv"
    output.parent.mkdir(exist_ok=True)
    output.write_text(source.read_text())
    print(f"P1 合成数据接口演示：{len(rows)} 行 → {output}")
    print("这不是原始 CSV 的清洗实现；请完成 run() 中的 TODO。")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true")
    args = parser.parse_args()
    demo() if args.demo else run()
