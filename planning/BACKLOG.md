# 初始任务清单

A–E 为责任角色，实际 assignee 取自 `config/team.json`。15 个任务已在 [GitHub Issues](https://github.com/clairelao-stack/intraday-volatility-team/issues) 创建；尚未绑定真实成员。

| 编号 | 主责 | 任务 | 依赖 |
|---|---|---|---|
| [A1 · #1](https://github.com/clairelao-stack/intraday-volatility-team/issues/1) | A | [审计 17 资产原始数据](issues/A1.md) | 无 |
| [A2 · #2](https://github.com/clairelao-stack/intraday-volatility-team/issues/2) | A | [独立解析三块并建立标准面板](issues/A2.md) | [A1 · #1](https://github.com/clairelao-stack/intraday-volatility-team/issues/1) |
| [A3 · #3](https://github.com/clairelao-stack/intraday-volatility-team/issues/3) | A | [交易时段与数据质量冻结](issues/A3.md) | [A2 · #2](https://github.com/clairelao-stack/intraday-volatility-team/issues/2) |
| [B1 · #4](https://github.com/clairelao-stack/intraday-volatility-team/issues/4) | B | [实现三个时域标签与连续性约束](issues/B1.md) | A2（可先用人工样本） |
| [B2 · #5](https://github.com/clairelao-stack/intraday-volatility-team/issues/5) | B | [价格、成交与报价特征](issues/B2.md) | A3、B1 |
| [B3 · #6](https://github.com/clairelao-stack/intraday-volatility-team/issues/6) | B | [日历、跨资产与训练内归一化](issues/B3.md) | B2、C1 |
| [C1 · #7](https://github.com/clairelao-stack/intraday-volatility-team/issues/7) | C | [冻结全员共用的时间验证](issues/C1.md) | A1（可先用合成样本） |
| [C2 · #8](https://github.com/clairelao-stack/intraday-volatility-team/issues/8) | C | [历史波动率基线与真实闭环](issues/C2.md) | B1、C1、E1 |
| [C3 · #9](https://github.com/clairelao-stack/intraday-volatility-team/issues/9) | C | [Ridge/Lasso 与三种训练模式](issues/C3.md) | B2–B3、C2 |
| [D1 · #10](https://github.com/clairelao-stack/intraday-volatility-team/issues/10) | D | [XGBoost 与一致的实验接口](issues/D1.md) | B2、C1（先接口后真实训练） |
| [D2 · #11](https://github.com/clairelao-stack/intraday-volatility-team/issues/11) | D | [报价特征消融与非线性增益](issues/D2.md) | D1、C3、B2 |
| [D3 · #12](https://github.com/clairelao-stack/intraday-volatility-team/issues/12) | D | [留一资产泛化与迁移](issues/D3.md) | D1、B3、C1 |
| [E1 · #13](https://github.com/clairelao-stack/intraday-volatility-team/issues/13) | E | [统一指标与结果协议](issues/E1.md) | 无（与 C1 并行） |
| [E2 · #14](https://github.com/clairelao-stack/intraday-volatility-team/issues/14) | E | [高波动分类、PR 与校准](issues/E2.md) | B1、C1、E1 |
| [E3 · #15](https://github.com/clairelao-stack/intraday-volatility-team/issues/15) | E | [分层评估、最终测试与报告整合](issues/E3.md) | 核心实验完成、全员方法冻结 |
