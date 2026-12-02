# P5：Validation + Evaluation 使用说明

你的主要代码仍在 **`p5_validation_evaluation.py` 一个文件**。`main.py` 只负责调用步骤，`test_p5.py` 检查公式与时间边界。

## 先运行这一条

```bash
python main.py p5 --demo
```

它使用 `examples/` 中的合成数据，演示时间划分、一个内层 fold、留一资产划分、五项回归指标、分类指标与分组结果。数据不是实际训练结果。

要图表时安装 matplotlib，再运行：

```bash
python -m pip install matplotlib
python main.py p5 --demo --plots
```

输出在 `results/p5_demo/`；整个项目的五个独立演示入口是 `python main.py demo`。

## 真实数据准备好之后：先给队友 splits

P1/P2 提供的 `data/features.csv` 继续沿用原接口。你们确认真实数据日期后，为每个验证窗口提供开始/结束时间，**所有时间必须带时区**。窗口左闭右开。

下面只是用现有合成样本演示命令格式，不是替真实数据选定日期：

```bash
python main.py p5 splits --features examples/features.csv --window 2021-03-03T00:00:00Z 2021-03-04T00:00:00Z --final-test 2021-03-04T00:00:00Z 2021-03-05T00:00:00Z --inner 1 --loao --output results/p5_split_example
```

正式使用时换成 `--features data/features.csv`，把日期换成全组冻结的实际日期，输出用 `--output results`。可以重复 `--window START END` 添加更多 expanding folds；可用 `--train-start` 规定训练起点、`--gap 30` 设置间隔。

你交给 P3/P4：

| 文件 | 用途 |
|---|---|
| `splits.csv` | 外层训练/验证/最终测试的样本键 |
| `inner_splits.csv` | 只在每个外层训练期内形成的日级调参划分 |
| `loao_splits.csv` | 保留时间边界，训练排除被留出的资产，评估只用该资产 |
| `training_thresholds.csv` | 每 fold/资产/H 的训练期 RV 90% 分位阈值，用于分类标签 |
| `split_counts.csv`、`split_spec.json` | 样本覆盖、日期/gap、源文件校验和 |

P3/P4 仍按 `(asset,timestamp,horizon)` 和 `fold` 合并，按 `split` 选择数据。内层 fold 名为 `外层__inner_N`，LOAO 为 `外层__loao_资产`，不需要修改交接列名。**只用内层 folds 调参**，外层验证比较模型；最终测试一次性评估。预处理与资产归一化也必须放在模型的训练 Pipeline 内，P5 无法从最终预测表证明这些步骤是否正确执行。

分类训练标签：`y_high = int(rv > threshold)`；阈值按当前训练 fold 选，不能用完整样本/验证/测试集重算。LOAO 对未见资产使用 `__UNSEEN_ASSET_FALLBACK__` 对应的 pooled 训练阈值，明确属于跨资产回退；不能查看留出资产的测试分布。

**数据检查边界：** P5 检查时区、整分钟、target_end=t+H、普通时段、可选的 `session_close`、标签尺度和重复键。原始缺分钟、实际交易所节假日/提前收盘、bar 起止含义由 P1 核实；提前收盘可作为可选 `session_close` 列传给 P5。只有分钟首尾时间不够证明中间没有缺失，不能把 P5 检查替代 P1 的连续性检查。

## 队友交预测后：运行评估

```bash
python main.py p5 evaluate --features data/features.csv --splits results/splits.csv --predictions results/predictions_linear.csv results/predictions_tree.csv --plots
```

默认输出 `results/p5_evaluation/`，可加 `--output` 更改。真实多资产数据较大时，建议加 `--horizon 5 --fold fold_1` 分批评估并指定不同输出目录；读取时会先筛选需要的列和样本，避免同时加载全部模型/时域/folds。代码未声称已完成百万行性能验证。

- 原来的预测列保持不变，`model` 名称区分算法和模式，如 `ridge_pooled`、`xgb_per_asset`。
- 做分类时额外提供 **`p_high` 概率列，范围 [0,1]**；P5 用训练期阈值生成真实类别。可选的 `y_high`、`high_vol_threshold` 会和 P5 的定义核对。
- 没有概率时仍可评估回归；分类表只有表头，终端和 metadata 会说明缺失。P5 不把 log RV 当概率，也不负责替 P3/P4 训练分类器。
- 默认概率决策阈值是 0.5，可用 `--probability-threshold` 显式改成**预先固定或内部验证选择**的阈值，不能看最终测试后再选。
- 每个模型/fold/H 要提供同样的评估组。不同模型漏了部分样本时，按共同键取交集，并在 `comparison_audit.csv` 披露原始数、共同数、丢弃数和 splits 中应有的数。
- 不同模型的真值、target_end、历史基线不一致，重复预测、训练预测混入评估都会报错。
- 不同实验族（普通时间验证和 LOAO）请分开运行评估；不同运行结果不要仅凭文件名直接拼成一个样本总体。

最终测试预测默认拒绝读取。全组冻结特征、超参、模型选择和阈值后，才加 `--include-test`。这个参数是显式开关，不能自动判断你们是否真的完成了方法冻结。

## 输出结果怎么看

| 文件 | 内容 |
|---|---|
| `metrics.csv` | MAE、log RMSE、相对历史基线的 OOS R²、QLIKE、Spearman、n |
| `classification_metrics.csv` | PR-AUC（AP 定义）、recall、precision、Brier、ECE、正类比例和 n |
| `calibration.csv`、`precision_recall.csv` | 可追溯的校准分箱与 PR 曲线点 |
| `comparison_audit.csv` | 相同有效样本的对齐与剔除情况 |
| `training_thresholds.csv`、`market_regime_cutoffs.csv` | 训练期阈值与市场状态分界 |
| `metadata.json` | 数值约定、限制、是否解封测试、代码和输入校验和 |
| `figures/`（`--plots`） | 模型比较、资产/时段/市场状态比较、PR 与校准图 |

每项指标都按 fold、H、model 分开；另有 overall、asset、time_bucket、market_regime 分组。图中跨 fold 汇总为描述性比较，资产/时段/状态图会标明合并了 horizons，正式结论以按 H 的表格为准。相邻目标窗口重叠，因此代码不输出把每分钟当独立样本的显著性结论。

## 你应当能解释的指标与选择

1. **预测对象**：`y_log = log(RV + epsilon)`；MAE/RMSE 在这个尺度上计算。
2. **R²**：`1 - 模型平方误差和 / 同样本历史基线平方误差和`，不是默认对样本均值的 sklearn R²。0 表示与基线相同，负数表示更差。
3. **QLIKE**：先由 `max(exp(y)-epsilon,0)` 回到 RV，再平方成方差；采用 `v/vhat - log(v/vhat) - 1`。对真实/预测方差都用同一最小值 `1e-16`，记录截断数量；完美正方差预测损失为 0。可用 `--variance-floor` 做敏感性检查。简单反变换不等于无偏的条件方差预测，报告要声明。[Patton, 2011](https://public.econ.duke.edu/~ap172/Patton_vol_proxies_JoE_2011.pdf)
4. **Spearman**：比较反变换后预测与真实 RV 的排序（负 RV 截到 0 后视为并列），并列值取平均秩；常数列返回缺失，不虚构成 0。未计算依赖 iid 假设的 p 值。[SciPy 定义](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.spearmanr.html)
5. **PR-AUC**：这里明确采用非插值 Average Precision（AP），并非梯形积分 PR-AUC；输出叫 `pr_auc_ap`，以免混用。没有正类时 AP/recall 返回缺失，同时报告正类数。[sklearn AP 定义](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html)
6. **Recall**：在固定概率阈值下，真实高波动中识别出了多少；不能脱离 precision 和报警量解释。
7. **Calibration**：预测概率接近 0.8 的样本中，实际高波动比例是否也接近 0.8。提供等宽分箱图、每箱 n、Brier 与 ECE；Brier 同时受区分能力影响，不是纯校准指标。代码做诊断，不在测试集重新训练校准器。[sklearn 校准说明](https://scikit-learn.org/stable/modules/calibration.html)
8. **市场状态**：用同一时间可用的、训练资产的过去 RV 平均值作为市场波动代理，训练期 timestamp 等权的 1/3、2/3 分位分成低/中/高；不用未来实际 RV 定义状态。LOAO 排除被留出资产；当时没有训练资产可用则标记 unavailable。

## 老师可能追问的重点

- 为什么不能随机切分？相邻分钟相关、未来 H 分钟目标重叠，随机切分会让未来信息影响模型比较。
- 为什么要 gap 和 target_end 两重检查？按时钟分钟分隔预测起点，并确保训练标签没有延伸进评估期；多资产的 30 行并不等于 30 分钟。
- 验证集与最终测试集有什么不同？验证用于模型比较；测试只用于决策冻结后的一次最终评估。
- 高波动阈值为什么不能从全数据算？那会把未来分布用于定义训练任务；验证/测试正类比例也未必恰好是 10%。
- 模型指标为什么可能给出不同排名？RMSE 更惩罚大误差，Spearman 看排序，QLIKE 在方差尺度衡量相对误差；需结合目标解释。
- 如何证明你的代码可信？手算边界样例、与 sklearn/SciPy 对照、乱序/重复/错标签测试，以及真实输入的覆盖审计。测试通过不等于真实预测有效。

## 运行测试

```bash
python -m unittest test_p5 -v
```

核心测试不需第三方包。若安装 sklearn/SciPy，还会自动运行随机含并列值样本的参考实现对照。GitHub CI 会运行两者与绘图演示。
