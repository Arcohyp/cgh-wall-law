# 推送与维护标准

本仓库是**公开实验日志**，不是代码堆。往这里推送的每一条 commit 都在讲「第 N 次实验：
预登记了什么、出了什么数、判决是什么」。往仓库加内容前先对照本文。

## 什么可以进仓库（白名单）

| 类型 | 位置 | 硬要求 |
|---|---|---|
| 判决 JSON | `*/data/*.json` | 带 `tag` 字段；能被对应 analyze/verdict 脚本复算；不含任何账号名/绝对路径（用 `<USER>` 占位） |
| 复算脚本 | `*/analyze/*.py`, `*/code/verdict_*.py` | 读 data JSON → 打印/重写判决；不依赖本地环境特有路径 |
| 训练/评测启动脚本 | `*/code/run_*.sh` | 脱敏后入库；预登记卡（判据）写在脚本头注释或 05 日志 |
| 实验日志段落 | `wall_law/docs/05_experiment_log.md` | 判决前先写判据（预登记纪律），出数后补结果段 |
| 结论刷新 | `wall_law/docs/06_latest_conclusions.md` | 单入口页：每次判决整篇判读一次，读者只看这一份 |
| 博客/README 数字 | `blog/index.html`, `README.md` | **必须走 `build_readme.py` / `blog/build_blog.py` 程序化注入**（家规 4），禁止手工抄录数字 |

## 什么不进仓库

- **权重文件（.pth 等）**：体积大，走云盘/Zenodo 归档，repo 里只放链接；
- **原始数据集**：引用来源（如 DIV2K）即可，不复存；
- **paper/ 目录**：按既有 `.gitignore` 惯例（`paper*/`）不进 git；
- **任何含服务器账号名、conda 环境名、机器绝对路径的内容**：入库前 grep
  `chengxirun` 等变体，命中先替换（`<USER>` / `env` 占位）再提交。

## Commit 规范

- **按实验号组织**：`f81: 深区混合交付卡——预登记+启动`，一卡一串 commit，
  git history 本身就是时间线；
- 类型前缀：`f81:`（实验）、`docs:`（文档）、`fix:`（修复）、`ci:`（workflow）；
- 一次实验完整上线的 commit 序列：判据预登记 → 脚本+config → 判决 JSON →
  05 结果段 → 06 刷新 → 博客/README 重注入。

## 推送流程（SSH-over-443，国内网络）

```bash
git push origin main        # 失败别慌，443 SSH 偶发抖动
# 重试 2-4 次，间隔 6s；成功后核对：
git ls-remote origin main   # 远端 SHA 应等于本地 HEAD
```

推上去后 GitHub Actions 自动重新部署博客（Pages workflow 已就位），
约 1 分钟后 `https://arcohyp.github.io/cgh-wall-law/` 刷新生效。

## 新实验上线检查单（按序执行）

1. [ ] 预登记：判据写进 05 日志（先于出数）
2. [ ] 跑实验：产出判决 JSON（带 tag）
3. [ ] 复算验证：analyze/verdict 脚本能从 data 重算出同一判决
4. [ ] 05 追加结果段（表格 + 机制判读 + confound 清单）
5. [ ] 06 刷新（一句话总结 + 读数速查表加行）
6. [ ] `python build_readme.py && python blog/build_blog.py`（数字重注入）
7. [ ] 脱敏自查：`grep -r "chengxirun" --include="*"` 零命中
8. [ ] commit + push（按实验号），核对远端 SHA
9. [ ] 确认 Pages 部署成功（Actions 页面绿勾）
