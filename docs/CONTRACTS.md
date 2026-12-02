# 模块交接接口

## A → B：标准分钟面板

建议落地为本地 Parquet：`data/processed/panel.parquet`。键为 `(asset, timestamp)`，唯一且升序；timestamp 存 UTC aware datetime，同时保留 `session_date`（纽约交易日）。Trade/Bid/Ask 独立解析后按键合并，禁止行对齐；不允许把缺失交易价格填成零。

字段：`asset`, `timestamp`, `session_date`, 三组 `trade_*`, `bid_*`, `ask_*`，每组包含 `open, close, high, low, value, volume, ticks`；`quality_flags`。完整数据类型/缺失政策由 A 在首个 PR 确认。基础演示使用 `MinuteBar`；它只是交易收盘价的最小子集。

必须说明：源时间的时区证据、bar 起/止标记、重复键策略、盘前盘后、节假日/提前收盘、缺失分钟、异常价格与 crossed quotes。记录清洗前后行数；仅可使用过去的填补策略，不能 bfill。

## B → C/D：特征与标签分离

特征表：键、`feature_set`、纯过去/当前特征；标签表：键、`horizon`, `rv`, `y_log`, `target_end`。训练 join 后必须显式选择特征列，禁止把 `rv/y_log/target_end` 或未来统计加入 X。

`r_t = log(P_t/P_(t-1))`；`RV_(t,H) = sqrt(sum(r_(t+j)^2, j=1..H))`；`y = log(RV + epsilon)`。示例 `features/targets.py` 检查连续分钟和同一天，只支持普通时段，正式版本需 A 的交易日历/session ID。

过去 H 分钟 RV 用 `r_(t-H+1)..r_t`，历史基线预测同 horizon 的未来 RV。前 H 分钟不足时应缺失，不允许通过未来补齐。

跨资产特征：在同一 timestamp 排除目标资产，自其余资产的当时可用 return/past RV 聚合；绝不可使用未来目标 RV。缺资产时记录参与数量，决定最低覆盖率。典型同分钟成交量、资产归一化参数在 fold 内训练数据拟合。LOAO 的未见资产不允许用其完整历史估计归一化参数或编码；需声明训练资产统计回退，或明确单独的过去可用适应实验。

## C：唯一验证划分

全体资产共用时间边界；按时间先生成 train/validation/test，之后再按资产筛选。Gap ≥ H，训练样本的 `target_end < validation_start`。验证/测试样本的 target_end 也必须在对应窗口内。调参使用训练期内部时间 folds，外层验证用于比较；最终测试不能参与模型选择。

先用 A 的覆盖表选择公共日期或声明不平衡面板，记录 COIN 上市较晚及各资产起止不一致。`config/experiment.json` 的空 folds 是刻意未定；禁止用 PDF 的示例月份自动填成已核实日期。

## C/D → E：预测表

`reports/tables/predictions_schema.csv` 给出统一表头。每条预测包含 run/model/mode/fold/asset/timestamp/horizon、观测 log RV、预测 log RV、同样本历史基线 log RV、target_end。额外分类概率单独存，不把 log RV 当概率。

## E：指标与实验追踪

MAE、RMSE 在 log RV 尺度；`R2_OOS = 1 - sum((y-yhat)^2)/sum((y-y_baseline)^2)`，分母为零报告 undefined。QLIKE 使用真实与预测的方差尺度，`v=RV²`，并明确从 log RV 反变换、截断/epsilon 与估计偏差政策；不能直接对 log RV 套方差损失。实现前在研究笔记记录定义和来源。

Rank correlation 用 Spearman 并注明 ties；分类记录训练期每资产/每 H 的 90% 分位阈值、PR 曲线面积定义（AP 或积分 AUC）、固定阈值下 recall 与校准图。分位数与概率校准仅用训练/内部验证。按资产、H、时段和市场波动状态汇总；状态边界也只由训练期拟合。

`reports/tables/metrics_schema.csv` 的每一行必须带样本数；样本筛选一致才可比较模型。LOAO 与时间验证应共同约束，避免拿其他资产未来数据预测留出资产过去。
