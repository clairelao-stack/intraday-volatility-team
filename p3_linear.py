"""P3：历史基线 / Ridge / Lasso；--demo 是手工模拟预测，不会训练模型。"""
import argparse
from pathlib import Path
from p5_validation_evaluation import PRED_COLUMNS

ROOT = Path(__file__).resolve().parent
PREDICTION_COLUMNS = PRED_COLUMNS.copy()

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
    from placeholder_predictions import demo as run_demo
    run_demo("linear", ROOT, PREDICTION_COLUMNS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--placeholder", action="store_true", help="输出 P5 联调占位预测，不训练模型")
    parser.add_argument("--features", type=Path, default=ROOT / "data/features.csv")
    parser.add_argument("--splits", type=Path, default=ROOT / "results/splits.csv")
    parser.add_argument("--out", type=Path, default=ROOT / "results/placeholder/predictions_linear.csv")
    args = parser.parse_args()
    if args.demo and args.placeholder:
        parser.error("--demo 与 --placeholder 不能同时使用")
    if args.placeholder:
        from placeholder_predictions import run as placeholder
        placeholder('linear', args.features, args.splits, args.out)
    else:
        demo() if args.demo else run()
