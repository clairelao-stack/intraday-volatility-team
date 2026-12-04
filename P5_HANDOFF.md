# P5 评估框架与 P3/P4 交接

## 对应项目的四项 Expected Contributions

1. **非线性模型是否优于基线和线性模型**：保留历史基线、Ridge、Lasso、XGBoost 的预测接口，按相同样本比较误差与 OOS R²。占位结果只能验证流程，结论必须来自真实训练。
2. **报价信息是否提供成交数据之外的增量价值**：保留 P2 的报价与流动性特征。P3/P4 还须在相同模型、模式、fold 和评估样本下分别训练“仅成交特征”和“成交 + 报价特征”，用不同 model 名（例如 `ridge_pooled_trade_only`、`ridge_pooled_trade_quotes`）交付。P5 可直接比较这些预测；当前 placeholder 没有完成这项真实消融实验，不能据其指标声称报价有用。
3. **pooled 是否优于各资产独立训练**：保留 per_asset、pooled、pooled_id_normalized 三种模式的交接及比较。模式名必须对应队友实际采用的训练方式。
4. **表现如何随资产、预测周期和时段变化**：保留按 asset、H、time_bucket 的指标及图表，以及额外的 market_regime 分组；不能只报告总体平均值。

以上实验最终还需要真实预测和冻结后的测试方案。冗余清理不删除这些特征、划分、接口或评估维度。

## 一键联调

先在仓库中激活 `.venv`，或把下文的 `python` 替换为 `.venv/bin/python`。

```bash
python p5_workflow.py placeholder
python -m unittest discover -s tests -v
```

这个命令从完整真实特征中抽取 TSLA/NVDA/AMZN、2021-05-17 至 2021-06-03 的小型联调数据。包含 H=5/15/30，两个 expanding-window 验证窗口（5 月 24 日、6 月 1 日），每个外层训练集内一个 inner fold，以及三个资产分别留出的 LOAO。6 月 2 日仅作为联调配置中的封存 test，用于检验锁定行为；它不是作业正式的最终测试方案。正式实验日期需要按全组的数据覆盖冻结。

10 个占位模型名称：历史波动率基线 1 个；Ridge、Lasso、XGBoost 各包含 per_asset、pooled、pooled_id_normalized 三种模式。**这些模式名仅覆盖交接接口，不会实际训练或归一化。** 占位预测取历史 log RV 加固定偏移，分类概率取相对训练阈值的确定性 logistic 值；绝不通过验证标签生成预测。所有模型名称都带 `DEMO_` 前缀。

输出位于 `results/p5_integration/`：

- `features.csv`：该次联调的真实特征、标签和唯一键。
- `splits.csv`、`inner_splits.csv`、`loao_splits.csv`：三类划分。
- `training_thresholds.csv`、`market_regime_cutoffs.csv`：仅由各 fold 训练期拟合的分类阈值及市场状态边界。
- `expanding/`、`inner/`、`loao/`：各自的 P3/P4 占位预测和 `evaluation/` 评估结果。
- `fixture.json`：样本范围、时间边界及测试锁定信息。

这批占位输出不应改名伪装成真实模型；P5 的 metadata 会标记 `synthetic_only=true`。原始 P3/P4 正式入口仍留给负责同学实现。只增加了显式 `--placeholder` 分支，旧 `--demo` 保留。

## 交给 P3/P4 的接口

同一次比较必须发给队友相同的 **features、splits、training_thresholds**。正式训练读取完整 `data/features.csv`，可使用 `results/splits.csv` 的本地开发划分；联调时可先用上面的小型数据。队友输出 CSV 一行代表一个模型、一个 fold、一个评估样本：

```text
model,fold,split,asset,timestamp,horizon,target_end,y_log,y_pred_log,baseline_pred_log,p_high,high_vol_threshold
```

- `model`：名称自由，例如 `ridge_pooled`；在各 fold/horizon 间保持一致。不同训练模式用不同名字。
- `fold`、`split`：照抄 splits。只输出 `validation`；最终测试方法冻结后才单独输出 `test`，不要混入 train。
- `asset,timestamp,horizon`：唯一观测键；timestamp 带时区，horizon 为 5、15、30。
- `target_end,y_log,baseline_pred_log`：按键从 features 原样保留。别重新算、截断小数或修改标签。
- `y_pred_log`：预测的是 `log(RV + 1e-8)`，必须为有限数值。原始 RV 预测先用相同定义转换。
- `p_high`：分类器预测高波动事件的概率，范围 [0,1]。事件为真实 RV **严格大于**对应 fold/asset/H 的训练 90% 分位数；不能把 log RV 或回归分数直接当概率。
- `high_vol_threshold`：可选，但推荐传入以核对阈值。LOAO 未见资产使用该 fold/H 的 `__UNSEEN_ASSET_FALLBACK__` pooled 训练阈值。

前十列为回归必填列。只做回归时可省略 `p_high` 和 `high_vol_threshold`，P5 会报告缺少分类概率；**要跑齐分类指标就必须提供概率**，不能只为同一个模型的一部分样本提供。

P3/P4 必须在各训练 fold 内拟合填补、缩放、资产归一化、特征选择和超参数；只选择数值 `x_` 列。P5 可以检查 CSV 的键、时间和标签，但不能从预测文件证明模型内部没有泄漏。真实 LOAO 还需要 P2 用 `--exclude-peer` 重建对应特征；这里的占位 LOAO 仅测试 P5 的划分、阈值回退和评估接口。

真实 LOAO 应比较能够预测未见资产的 pooled 模型；本次占位 LOAO 保留全部模式名称是为了验证文件接口，不代表每资产模型能预测未见资产。

## 换入真实预测：只改文件路径

下面示例假设队友针对**同一份联调 features/splits**给出了真实预测：

```bash
python p5_workflow.py evaluate \
  --features results/p5_integration/features.csv \
  --splits results/p5_integration/splits.csv \
  --predictions results/real_predictions_linear.csv results/real_predictions_tree.csv \
  --output results/p5_real_evaluation
```

无需修改 P5 代码，也无需把模型名改成预设值。`evaluate` 不生成占位数据，也不覆盖传入预测。全量运行可改为 `data/features.csv` 和 `results/splits.csv`；为降低内存，可通过原有 `python main.py p5 evaluate --horizon 5 --fold fold_1 ...` 分批评估，参见 `LOCAL_SETUP.md`。内层或 LOAO 则使用对应 splits 和针对该划分训练得到的预测。

最后的真实 test 应单独保存预测文件，仅在方法冻结后显式加 `--include-test`。默认遇到 test 预测会报错，避免误用。

## 已打通的输出

- `metrics.csv`：MAE、log RV RMSE、相对历史基线的 OOS R²、方差尺度 QLIKE、Spearman。
- `classification_metrics.csv`：PR-AUC（非插值 AP）、recall、precision、Brier、ECE。
- `calibration.csv`、`precision_recall.csv`：校准分箱、PR 曲线数据。
- 分组维度：model、fold、split、H，以及 overall/asset/time_bucket/market_regime。
- `comparison_audit.csv`：每组各模型输入数、共同样本数及被舍弃的预测数。比较采用共同样本交集，必须关注覆盖差异。
- `metadata.json`：演示标记、测试锁定、指标定义、输入/代码哈希、缺失分类概率的模型及限制。
- `figures/`：模型误差比较、资产/时段/市场状态分组误差、PR/校准图。

未定义的指标保留为空值，不补成 0。占位结果不用于判断模型优劣或调参。测试覆盖重复预测、错误标签/时间、train 混入、缺模型、非法概率、错误阈值、gap 不足、训练标签穿越、测试锁定、LOAO 阈值回退、共同样本审计，以及“更改验证真值不改变占位预测”。
