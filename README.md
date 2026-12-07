# Intraday Project · 五人简易协作版

**每人一个代码文件。先用 examples 中的模拟数据各自开工，之后换成真实输入。**

P1/P2 数据与特征流程、P3/P4 回归模型和 P5 验证评估已实现。运行 `python p5_real.py all` 可训练真实模型并完成三资产开发集评估；使用方式见 [LOCAL_SETUP.md](LOCAL_SETUP.md)。真实分类模型已接入（`python p5_real.py classify`）；完整 17 资产最终实验尚未完成。`--demo` 只是检查文件如何衔接，不能作为实验结果。

## 1. 每个人负责什么

| 人员 | 主要文件 | 做什么 | 任务 |
|---|---|---|---|
| P1 | [p1_data.py](p1_data.py) | 清洗数据、计算未来波动率标签 | [领取](https://github.com/clairelao-stack/intraday-volatility-team/issues/1) |
| P2 | [p2_features.py](p2_features.py) | 四类特征，保持标签不变 | [领取](https://github.com/clairelao-stack/intraday-volatility-team/issues/4) |
| P3 | [p3_linear.py](p3_linear.py) | 历史基线、Ridge、Lasso | [领取](https://github.com/clairelao-stack/intraday-volatility-team/issues/7) |
| P4 | [p4_tree.py](p4_tree.py) | XGBoost | [领取](https://github.com/clairelao-stack/intraday-volatility-team/issues/10) |
| P5（你） | [p5_validation_evaluation.py](p5_validation_evaluation.py) | 时间划分、防泄漏检查、指标、比较和画图 | [领取](https://github.com/clairelao-stack/intraday-volatility-team/issues/13) |

分工按你发的五人图整理；Validation 由 P5 统一负责。最终报告每人写自己的部分，全员一起整理。

## 2. 文件怎么交接

```text
P1 → data/panel.csv → P2 → data/features.csv → P3、P4
P5 → results/splits.csv ─────────────────────→ P3、P4
P3 → results/predictions_linear.csv ──┐
P4 → results/predictions_tree.csv ────┴→ P5 → results/metrics.csv 和图
```

**大家现在就能同步开始：** P1 做真实数据；P2 用 `examples/panel.csv`；P3/P4 用 `examples/features.csv` + `examples/splits.csv`；P5 用 `examples/predictions.csv` 写评估，并先写时间划分函数。正式文件没准备好时，不需要等待其他人。

## 3. 只固定这几个接口

列名和顺序直接看 `examples/` 下 CSV 的第一行。CSV 不写额外的行号列；数字缺失用空值，不用 0 代替。

| 文件 | 一行代表什么 | 必须遵守 |
|---|---|---|
| `panel.csv` | 某资产、某一分钟、某个 H 的观测与标签 | `(asset, timestamp, horizon)` 唯一；Trade/Bid/Ask 各保留 open/close/high/low/value/volume/ticks；H 为 5/15/30 |
| `features.csv` | 同一观测的特征与标签 | 保留 panel 的键、标签、target_end；其余为固定的特征列 |
| `splits.csv` | 某观测在某个 fold 属于哪一组 | 键加 `fold`；`split` 只能是 train/validation/test |
| `predictions*.csv` | 一个模型在验证/测试上的一条预测 | 列名与示例一致；不提交训练集预测做测试评估 |

统一约定：

- `timestamp`、`target_end` 存带时区的 UTC 时间，例如 `2021-03-01T15:00:00+00:00`；纽约本地时间用于判定交易日/时段，源时区由 P1 查证。
- `rv = sqrt(sum(未来 H 分钟 log return²))`，`y_log = log(rv + 1e-8)`；`target_end` 是标签最后一分钟。
- `baseline_pred_log` 是同 H 过去窗口的 log RV；`past_log_rv` 可作为特征。首次会缺失时，保持缺失，不从未来填补。
- 所有特征列统一以 `x_` 开头，示例给出六列。P2 可以增加新的数值型 `x_` 特征，P3/P4 自动读取这些列，无需逐次改代码；旧列含义保持一致。
- 模型只选 `x_` 开头的数值列；`rv, y_log, target_end` 禁止进入 X。P2 按作业补齐四类特征；正式比较前冻结特征列表，所有模型使用同一版本。
- 内部函数随个人修改；交接文件的路径、键、列名、单位或含义要改，先全组确认。固定接口能减少互相影响，但无法消除数据质量问题。

## 4. 每个人怎样开始

统一入口已提供：`python main.py demo` 运行五个独立模拟演示；`python main.py p5 --demo` 只运行 P5。P5 的命令参数可运行 `python main.py p5 --help` 查看。

在 GitHub 点 Code → Download ZIP，或者 clone 本仓库。解压后，在仓库文件夹打开终端，用 Python 3.11 或更新版本执行自己负责的一条：

```bash
python p1_data.py --demo
python p2_features.py --demo
python p3_linear.py --demo
python p4_tree.py --demo
python p5_validation_evaluation.py --demo
```

每条都可以单独运行，使用 `examples/`，输出到 `data/demo_*.csv` 或 `results/demo_*.csv`。运行前执行 `python -m pip install -r requirements.txt` 安装依赖。

各模块的正式运行参数可通过 `--help` 查看。P5 通过 `python main.py p5 splits ...` 给出划分，通过 `python main.py p5 evaluate ...` 评估真实预测；先用 `--demo` 熟悉输入输出。

## 5. 全组只记住这些规则

1. 每人主要改自己的文件。修改前同步最新仓库；完成一个小功能就提交，开 Pull Request 请一位队友检查后合并。
2. 常规数据是纽约 9:30–16:00；确认分钟 bar 起止含义，并考虑提前收盘。Trade/Bid/Ask 独立解析后按时间合并；标签不得跨收盘、缺分钟或非交易间隔。
3. P5 用实际数据覆盖确定 expanding-window 日期；按时间切分、间隔至少 H 分钟、检查训练 `target_end`；17 资产统一时间边界，不随机拆行。最终测试在方法冻结后才打开。
4. P3/P4 在每个训练 fold 内拟合填补、缩放、归一化和调参；三种模式为每资产、pooled、pooled+资产ID及归一化。P5 提供留一资产的划分；P3/P4 运行，未见资产不能用其测试统计量归一化。
5. P5 完整评估要补齐 QLIKE、Spearman、分类 PR-AUC/recall/校准、按资产/H/时段/市场状态汇总；P5 已实现完整指标与分组，模拟演示数字仅用于检查代码。分类概率由 P3/P4 的分类器提供，不能把 log RV 当概率；最高十分位阈值只用训练期确定。
6. 真实 CSV、模型和大结果放在本地 `data/`、`results/`，这些文件默认不上传。`examples/` 是可上传的合成样本，别修改它们的接口。

先用一个资产、H=5 跑通，再扩展；图表和报告等真实结果出来后一起整理。

## 6. P5 怎么看结果

用 `p5_full.py run` 跑完开发实验后，在项目目录执行下面这条命令。它只读已有的评分表，不会训练模型。

```bash
python p5_full.py summary --policy strict
```

打开 `results/p5_full/strict/summary.csv`。如果原来指定了 `--output`，汇总时用同一个目录。只收录通过检查的批次，缺少的月份或期限会显示在终端。旧版仅有回归的结果仍单独查看。

1. 先看 `profile` 和 `train_stride`，确认训练方式和抽样间隔相同。
2. 选同一实验（`scenario`）、月份或留出资产（`fold`）和预测分钟数（`horizon`）。`n` 是每个模型实际比较的样本数。
3. 看回归误差 `rmse_log`，越小越好，`rmse_rank=1` 表示该组误差最低。分类另看 `pr_auc_ap` 和 `recall`，越大越好。对比带和不带 `__no_quotes` 后缀的同一模型，可以判断报价特征有没有帮助。

想读代码时，先看 [p5_full.py](p5_full.py) 的 `time_rows`（按时间切分）、`split_batch`（选择资产）和 `summarize`（合并评分表）。普通比较需要每个资产能单独训练，留一资产实验（LOAO）用其他资产训练，所以留出的资产只要有验证记录就可以参与。指标公式和画图在 [p5_validation_evaluation.py](p5_validation_evaluation.py)。
