# 本地 P5 开发环境

P3/P4 占位联调、真实预测替换方法和完整 CSV 交接约定，见 `P5_HANDOFF.md`。一键运行：`python p5_workflow.py placeholder`。

在仓库目录运行。独立环境为 `.venv`（Python 3.11），本机验证过的依赖版本记录在 `requirements-local.lock.txt`。

```bash
source .venv/bin/activate
python main.py p5 --help
```

## 已有输入与运行入口

- `data/intraday.zip`：原始 17 资产数据的本地副本。
- `data/panel.csv`：P1 全量分钟面板，保留无效标签的空行用于连续历史特征计算。
- `data/features.csv`：P2 的 72 个模型特征，只保留有效标签和历史基线的样本；特征自身仍可能缺失，模型须在训练 fold 内拟合填补器。
- `data/p5/features_h5.csv`、`features_h15.csv`、`features_h30.csv`：P5 所需键、标签和历史基线的精简输入。模型训练仍读取完整 `data/features.csv`。
- `results/splits.csv`：三种 horizon 合并的开发划分；阈值与样本数也保存在 `results/`。
- `results/p5_local/h*/`：各 horizon 的划分、训练阈值、市场状态边界和划分配置。
- `results/p5_smoke/`：真实 TSLA H5 历史基线的验证指标及图，用来验证评估链路；不代表已完成多模型比较。
- `results/p5_demo/`：合成数据演示，包含分类与校准图，不能当作研究结果。

## 重新运行

```bash
# 所有模拟接口和绘图
MPLCONFIGDIR=results/.matplotlib MPLBACKEND=Agg python main.py demo --plots

# 重建真实输入（通常无需重复）
python main.py data
python main.py features --model-ready

# 生成 P5 精简输入、时间划分，并验证真实基线的评估和绘图
python p5_local.py all

# 单独重跑某一步
python p5_local.py prepare
python p5_local.py splits
python p5_local.py smoke
```

本地开发默认使用纽约时间 **2021-05-01 至 2021-06-01（不含结束）**作为验证期；之前的数据作为扩展训练期，gap 为 30 分钟。全部资产使用同一时间边界。这个配置仅用于开发，尚未冻结为正式实验方案，也没有配置或打开最终测试集。可通过 `--start`、`--end` 修改开发窗口；重跑 splits 会覆盖开发划分。

完整 expanding-window、内层 folds 与留一资产实验由原有 P5 CLI 提供。正式方案确定后，可按 horizon 运行并按需开启 `--inner`、`--loao`；留一资产会明显增加数据量，P2 还须用 `--exclude-peer` 重建对应特征，不能仅修改划分文件。

## 接入队友的真实预测

让 P3/P4 使用同一份 features 和 splits，并遵守 `examples/predictions.csv` 的接口；`fold`、`split` 和键必须匹配。收到真实预测后，例如先验证 H5：

```bash
MPLCONFIGDIR=results/.matplotlib MPLBACKEND=Agg python main.py p5 evaluate \
  --features data/p5/features_h5.csv \
  --splits results/p5_local/h5/splits.csv \
  --predictions results/predictions_linear.csv results/predictions_tree.csv \
  --horizon 5 --fold fold_1 --plots --output results/p5_evaluation/h5
```

P3/P4 当前正式训练仍是 `NotImplementedError`。分类评估需要真实分类器提供 `p_high`，不能把 log RV 当概率。训练期高波动阈值见 `training_thresholds.csv`。只有方法冻结后才为最终测试配置划分并显式启用 `--include-test`。

数据覆盖不齐（COIN 从 4 月 14 日开始），且 TGP、USX 连续成交不足；正式划分应核对各资产/horizon 的 `split_counts.csv`。P1 使用固定常规交易时段，后续扩展数据时还需核对提前收盘日。

## 环境恢复

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements-local.lock.txt
```

本机已具备 XGBoost 所需的 OpenMP 库。上述锁文件固定的是当前 macOS/Python 3.11 已验证的版本；换平台后需重新检查依赖导入。原始数据和生成结果由 Git 忽略，仅保存在本机。
