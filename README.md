# Kaggle PLE — Agent Harness

Google - Agent Harness on Physical-Engineering's Last Exam
Kaggle: https://www.kaggle.com/competitions/physical-engineerings-last-exam

- 奖金 $400,000，只给前 3 名：$250k / $100k / $50k。Stage 1 前 100 名进 Stage 2，过了初审也不给钱。
- 截止 2027-01-05 23:59 UTC = 北京时间 2027-01-06 07:59。
- 免费参赛；中国可参加；满 18 岁；最多 5 人一队，每队只能交 1 次。
- 交件：Kaggle Writeup ≤2000 词（5 条评分标准 + 3 张必备图）+ GitHub 公开仓库 + 40 位 commit SHA。
- 仓库根目录必须有：`submission.yaml`、`serve.py` / `harness.py`、Apache-2.0 或 MIT 协议、解压好的 `artifacts/`（≤512 MiB、1 万文件）。

## 目录

- `upstream-ple/` — 上游 google-research/ple 只读参考克隆（2026-12-05）。**不要直接运行、复制或安装它里面的代码**，见 PROGRESS.md 的安全提示。已批：按 Apache-2.0 用 submission-template / minimal 作起点，保留版权头和 LICENSE。
- `serve.py` — 入口薄层：`ple_bridge.run(harness.solve)`。
- `ple_bridge.py` — 协议 v1 客户端，自己写的（与上游 taskbridge.py 相似度 0.04）。
- `harness.py` — agent 循环：单模型 + bash/读/写 3 工具、重试、上下文裁剪、240 秒收尾、usage 上报；`PLE_STUB=1` 时用确定性 stub 模型做本地 smoke。
- `submission.yaml` — 本地占位：`openai-compatible/gpt-oss-120b`，**未验证、提交前必须改成 `google-cloud/<id>`**。
- `requirements.txt` — `openai==3.26.1`、`websockets==15.0.1`。
- `LICENSE` — Apache-2.0 全文。
- `tests/smoke_test.py` — 本地 smoke 测试 6/6 通过（无 Docker、无模型、无联网）。
- `RESEARCH.md` — 第 1 步调研：模板、kit 流程、29 道开发题、评分方式。
- `PROGRESS.md` — 进度、已验证分数（目前：无）、卡住的地方、下一步。
- `logs/` — 第 3 步安装与 kit check 日志（uv / Docker / Harbor / kit-validate / kit-check）。

## 第 4 步结果（2026-12-05 18:04–18:10 CST）

- 大哥已批准用 GitHub Actions 跑 kit check。本地 git 仓库已建好并提交 `119a778`（main 分支，14 个文件），`.github/workflows/kit-check.yml` 已写好（手动触发，stub smoke，不跑开发集），workflow YAML、stub 模型服务器、PLE_STUB 注入脚本都在本地实测通过，`kit validate` 仍通过。
- **还没做完：GitHub 公开仓库还没建，代码还没 push，workflow 一次没触发。** 卡在本机没有 breaky443-sudo 的写权限认证（`gh` 未登录，无 GH_TOKEN；该号 GitHub 拒绝密码登录，以前建仓走 Windows B Chrome）。需要主代理接手：在 Windows B Chrome 上新建公开仓库（建议名 `ple-harness`），push 后手动触发 workflow。
- 按上游 kit 源码纠正了方案草稿两处错误：PLE_STUB=1 放 --env-file 到不了 serve 容器，改成 workflow 里注入工作区 submission.yaml 的 `env:`（不提交）；kit model 阶段会直接调 MODEL_BASE_URL，改成 workflow 里起 stub 模型服务器并传 `--model-base-url http://localhost:8090/v1`。详见 PROGRESS.md 第 4 步。
- 分数仍为 0（没跑开发题），没编造成绩。

## 第 3 步结果（2026-12-05 17:46–18:00 CST）

- uv 0.13.13、Docker 29.10.1、Harbor 0.20.0 已装好；本地 venv（`~/workspace/kaggle-ple-venv/`）装好 requirements.txt，smoke 6/6 通过。
- `kit validate` 通过；`kit check` 两次都失败在 build，未到 model / listen / smoke：**本机 Docker 建不了网络**（无 CAP_NET_ADMIN；Rootless 也被嵌套 userns + AppArmor 挡住）。真实 WebSocket 端到端 smoke 不用 Docker 已跑通（0.58 s，hello.txt 内容正确）。
- `ready to submit` 没拿到；下一步是换一台能跑 Docker 网络的机器重跑 kit check。详见 PROGRESS.md 第 3 步。
- `DESIGN.md` — harness 设计（阶段 A 已实现，kit check 待批准后跑）。

## 约束（大哥定的）

- 不花钱买任何付费 API / 服务；不用需要 GCP 计费的 model_proxy。
- 不编造成绩，所有分数必须来自真实运行。目前分数：无。
- 不发帖、不拉人；代码原创或按模板的开源协议来。
