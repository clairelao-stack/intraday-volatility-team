# GitHub 启用步骤

本次已创建 Private 仓库：<https://github.com/clairelao-stack/intraday-volatility-team>。下方新建步骤仅用于复制此框架到其他仓库。框架不自带课程数据或对外开源许可。

## 远程仓库尚未创建时

在 GitHub 新建一个 **Private** 空仓库（不要初始化 README），在本地框架目录执行：

```bash
git init -b main
git add .
git commit -m "chore: initialize five-person intraday project"
git remote add origin https://github.com/YOUR-OWNER/intraday-volatility-team.git
git push -u origin main
```

若本地已经有 `.git`/初始提交，跳过重复的 init/commit；若已经有关联远程，先检查 `git remote -v`。

## 本次已完成与待完成

已创建 private 仓库、提交框架、建立 15 个 Issues，首次云端 CI 通过。成员名单仍为空；尚未邀请协作者、启用分支保护或创建 Project 看板。

## 管理员设置

- Settings → Collaborators：邀请其他 4 人，填写 `config/team.json`。
- 对 `main` 设置可用的 branch protection/ruleset：通过 PR 合并、至少 1 个 approval、`core` CI 通过、禁止 force push。某些 private 仓库套餐限制规则可用性；若不可用，按团队流程人工执行。
- Issues 启用；可建一个 Project 看板：Backlog → Ready → In progress → In review → Done。看板是建议，框架文件不会自动创建远程 Project。
- 当前没有可生效的 CODEOWNERS，避免虚构用户名导致无效配置。成员名单确定后可把 `config/team.json` 的责任映射转为 CODEOWNERS；自动指派需真实成员有仓库权限。

## 创建初始任务

框架已含 15 个 Issue 草稿；安装并登录 GitHub CLI (`gh`) 后先预览：

```bash
python scripts/create_issues.py --repo YOUR-OWNER/intraday-volatility-team
python scripts/create_issues.py --repo YOUR-OWNER/intraday-volatility-team --apply
```

脚本默认只预览；apply 会创建 Issues、用唯一 `[A1]` 等标记避免重复，不自动发送团队消息或邀请。用户名留空时不指派；填入真实 GitHub 用户名后才加 assignee。运行前先确认这些用户有权限。
