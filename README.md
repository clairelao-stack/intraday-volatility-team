# Intraday Volatility · 五人协作项目

仓库：<https://github.com/clairelao-stack/intraday-volatility-team>（Private）

IEOR 4500：用 17 个资产的一分钟 Trade / Bid / Ask 数据预测未来 **5、15、30 分钟波动率**，比较历史波动率、Ridge、Lasso 与 XGBoost。

> 这是可开始协作的项目框架，不是已完成的研究。可运行部分是数据审计工具、目标与基线参考实现、时间切分检查及合成数据演示；真实数据清洗、特征、训练与正式评估由团队按任务完成。演示数字不得用作论文结果。

## 五人分工

| 成员 | 主责 | 独立交付物 | 复核人 |
|---|---|---|---|
| A | 数据工程 | 三块独立解析、时区/交易时段、合并、质量报告 | B |
| B | 特征与标签 | 四类特征、H=5/15/30 标签、跨资产特征、防泄漏检查 | C |
| C | 验证、基线与线性模型 | 公共 folds、历史基线、Ridge/Lasso、三种训练模式 | D |
| D | XGBoost 与实验 | 树模型、调参、报价特征消融、留一资产实验 | E |
| E | 评估、分类与整合 | 统一指标、高波动分类、图表、报告主编、CI | A |

**每个人都写自己模块对应的报告段落。** E 负责整合，不负责代写所有报告。成员对应关系填写在 [`config/team.json`](config/team.json)，详细边界见 [`docs/TEAM.md`](docs/TEAM.md)。

## 开始使用

Python 3.11 或更新版本；核心演示和测试只用标准库。仓库拥有者先邀请其他成员后，大家可 clone：

```bash
git clone https://github.com/clairelao-stack/intraday-volatility-team.git
cd intraday-volatility-team
```

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m unittest discover -s tests -v
python -m intraday.demo --output artifacts/demo
```

Windows PowerShell 激活命令：`.venv\Scripts\Activate.ps1`。实际建模时再安装 `python -m pip install -e '.[research]'`。

取得课程原始压缩包后，在仓库根目录运行（数据只留在各自本地）：

```bash
python scripts/import_data.py /path/to/intraday.zip
python scripts/audit_data.py --data data/raw --output artifacts/data_audit.csv
```

不要把原始 CSV、模型或大体积实验文件提交到 Git。`artifacts/` 和数据目录已加入 `.gitignore`。

## 目录与接口

```text
config/                  团队、资产、实验配置
src/intraday/
  contracts.py           A → B → C/D → E 的共享数据结构
  data/                  A：解析、清洗、交易时段
  features/              B：特征构建与标签
  validation/            C：按时间切分与 purge 检查
  models/                C/D：基线、线性模型、树模型
  evaluation/            E：评估、分类与结果表
  demo.py                不依赖真实数据的最小演示
scripts/                 本地导入、数据审计、Issue 导入
notebooks/               探索入口；公共逻辑移到 src/
tests/                   时间边界、目标、CSV 与泄漏检查
reports/                 报告提纲与共享结果表头
planning/                15 个可导入 GitHub 的初始任务
.github/                 CI、Issue 表单、PR 模板
```

## 第一轮协作

1. 在 `config/team.json` 填 5 人姓名、GitHub 用户名；确认 A–E 分工。
2. 15 个 [GitHub Issues](https://github.com/clairelao-stack/intraday-volatility-team/issues) 已建立；每人领取 [`planning/BACKLOG.md`](planning/BACKLOG.md) 中自己的首个任务。用户名确认后再绑定 assignee。
3. A、B、C 先确认 [`docs/CONTRACTS.md`](docs/CONTRACTS.md)；其他人可先用合成数据、接口和自己的任务并行工作。
4. 从 `main` 建短分支（如 `feat/a-data-parser`），开 PR，指定表中复核人；通过检查后合并。
5. 按 [`docs/MILESTONES.md`](docs/MILESTONES.md) 推进。先跑通一个资产、H=5，再扩展全部资产与时域。

## 研究约束

- 不允许按行随机切分。所有资产使用相同的时间边界，训练与验证间隔至少 H 分钟，并检查训练标签结束时间。
- 所有缩放、填补、特征选择、归一化和高波动分位数只在训练数据拟合。
- 目标不得跨收盘、缺失分钟或非交易区间；Trade / Bid / Ask 不得按 CSV 行号合并。
- 最终测试集在模型决策冻结前保持封存。PDF 中 Jan–July 是示例切分；本数据资产覆盖不一致，须先审计并批准实际日期。

初步数据审计已运行，汇总表见 [`reports/initial_data_audit.csv`](reports/initial_data_audit.csv)；它不等于已完成真实数据清洗。

完整的作业要求映射见 [`docs/REQUIREMENTS.md`](docs/REQUIREMENTS.md)；本框架的临时约定与待确认事项见 [`docs/DECISIONS.md`](docs/DECISIONS.md)。GitHub 设置见 [`docs/GITHUB_SETUP.md`](docs/GITHUB_SETUP.md)。
