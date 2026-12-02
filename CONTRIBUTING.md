# 协作流程

1. 在 Issue 认领任务，写出交付物、依赖和验收项。
2. 从最新 `main` 建分支：`feat/a-parser`、`feat/b-features`、`fix/c-purge`、`docs/e-report`。
3. 一次 PR 只解决一个任务；标题含角色与变化；正文关联 Issue。
4. 提交前运行 `python -m unittest discover -s tests -v` 和合成 demo；涉及真实数据则附本地审计/实验摘要，不提交原始数据。
5. 指定 `docs/TEAM.md` 的复核人；数据/接口变动同时请上下游复核。
6. 全部检查通过、有至少一人批准后 squash merge；删除已合并分支。

`main` 的保护规则需要仓库管理员在 GitHub 设置，不会因为存在这份文件自动生效。冲突由改动双方沟通解决；禁止覆盖他人的未合并实验。Notebook 只做探索，复用逻辑放进 src；提交前清除敏感/大体积输出。

完成定义：接口与文档同步；关键边界有验证；结果能由配置重现；PR 中说明局限；主责报告段落已更新。
