# Kaggle PLE — Agent Harness

Google - Agent Harness on Physical-Engineering's Last Exam
Kaggle: https://www.kaggle.com/competitions/physical-engineerings-last-exam

- 奖金 $400,000，只给前 3 名：$250k / $100k / $50k。Stage 1 前 100 名进 Stage 2，过了初审也不给钱。
- 截止 2027-01-05 23:59 UTC = 北京时间 2027-01-06 07:59。
- 免费参赛；中国可参加；满 18 岁；最多 5 人一队，每队只能交 1 次。
- 交件：Kaggle Writeup ≤2000 词（5 条评分标准 + 3 张必备图）+ GitHub 公开仓库 + 40 位 commit SHA。
- 仓库根目录必须有：`submission.yaml`、`serve.py` / `harness.py`、Apache-2.0 或 MIT 协议、解压好的 `artifacts/`（≤512 MiB、1 万文件）。

## 当前状态（2026-12-11）：改走 Groq，本地路线已死

- dev-run #8 重跑（run 48035586630）6 小时只走约 15 轮就被 job 上限掐断：14B 在免费 runner 上生成 2.37→0.73 tok/s，每轮重读 10–13k token 对话要 15–50 分钟。7B 够快但太笨（#7 交 0 字节 zip）。本地 CPU 推理做不了这题。
- 大哥已定走 Groq：`groq_proxy.py`（纯标准库）监听 localhost:8080，把 kit 发的 model 名改写成 `openai/gpt-oss-120b`，转发到 Groq（~500 tok/s）。免费层：30 RPM / 1,000 RPD / 8,000 TPM / 200,000 TPD；2026-12-14 起据报降为 10 RPM / 100 RPD（token 不变，待 key 到位后在 console Limits 页核实）。一轮完整 dev run 约 130–190k token，靠 prompt caching 装进 200k/天。详见 PROGRESS.md Step 9。
- **卡住：API key 还没有。**大哥需在 console.groq.com 免费注册建 key，存为 GitHub Secret `GROQ_API_KEY`（走 Windows B 浏览器）。key 到位后先跑探活小测试（验证调用通 + 返回 bash tool call），再触发 dev-run #9。
- 分数仍为 0（没跑开发题），没编造成绩。

## 目录

- `upstream-ple/` — 上游 google-research/ple 只读参考克隆（2026-12-05）。**不要直接运行、复制或安装它里面的代码**，见 PROGRESS.md 的安全提示。已批：按 Apache-2.0 用 submission-template / minimal 作起点，保留版权头和 LICENSE。
- `serve.py` — 入口薄层：`ple_bridge.run(harness.solve)`。
- `ple_bridge.py` — 协议 v1 客户端，自己写的（与上游 taskbridge.py 相似度 0.04）。
- `harness.py` — agent 循环：单模型 + bash/读/写 3 工具、上下文裁剪、240 秒收尾、usage 上报；`PLE_STUB=1` 时用确定性 stub 模型做本地 smoke。**唯一重试主人**（dev-run #13 后）：代理和 OpenAI client 都不重试，429/瞬态失败在这里按 deadline 决定等还是优雅收尾（长 Retry-After = 日额度墙，直接停、保 checkpoint 导出）；请求按体积对 8k/分钟窗口主动 pacing；轮次/时间/请求 token/attempts 四时钟预算（checkpoint 第 14 轮、收尾 30 轮/2h/150k/62 次、硬停 40 轮/2.5h/185k/78 次），每轮记 usage + charged 累计。
- `groq_proxy.py` — Groq 代理 shim（dev-run #9 起）：localhost:8080，把 kit 发的 model 名改写成 `openai/gpt-oss-120b` 再转发到 api.groq.com，**不重试任何请求**（429 原样透传 + 转发 Retry-After 头给 harness 决策），SSE 流式透传；`/v1/models` 本地回答；请求预算守卫 `GROQ_REQUEST_BUDGET` 默认 85 次上游尝试（探活含在内），耗尽回 400 `request_budget_exhausted` 作保底（12-14 起免费层 100 请求/天）。
- `submission.yaml` — `google-cloud/gpt-oss-120b`（2026-12-05 19:15 大哥批准从占位模型切换；kit-check 第 4 次运行全部阶段 PASS，ready=false 只因缺 artifacts/）。
- `requirements.txt` — `openai==3.26.1`、`websockets==15.0.1`。
- `LICENSE` — Apache-2.0 全文。
- `tests/smoke_test.py` — 本地 smoke 测试 6/6 通过（无 Docker、无模型、无联网）。
- `tests/test_groq_proxy.py` — 代理测试 10/10（假 Groq 上游，无真 key）。
- `RESEARCH.md` — 第 1 步调研：模板、kit 流程、29 道开发题、评分方式。
- `PROGRESS.md` — 进度、已验证分数（目前：无）、卡住的地方、下一步。
- `logs/` — 第 3 步安装与 kit check 日志（uv / Docker / Harbor / kit-validate / kit-check）。

## 第 6 步结果（2026-12-06 16:12–16:35 CST）：本地免费模型已验证，dev-run 工作流已备好

> 历史记录：本节的 llama.cpp 方案已被 Step 9 的 Groq 方案取代（2026-12-11），dev-run.yml 已重写；此处保留当时的验证过程。

- 大哥说“继续啊”：目标是第一个真实开发集分数 + artifacts/。
- 关键发现（按上游 kit 源码核实）：`google-cloud` 模型在本地跑时 kit 只认 `MODEL_PROXY_URL` / `MODEL_PROXY_KEY`，**不校验代理背后的模型名**，也不探活。所以代理可以直接是 llama.cpp 起的开源模型服务器，harness（发 model=`gpt-oss-120b`）不用改，`submission.yaml` 的 google-cloud 配置也不用改。
- 本地实测（本机 4 CPU / 7 GB）：llama.cpp b13024 + Qwen2.5-1.5B-Instruct Q4_K_M，`--alias gpt-oss-120b`，`/v1/models` 列出 gpt-oss-120b；harness 形状的请求（reasoning_effort=high、max_completion_tokens=32000、tools）正常返回 bash tool call，不 400；假 evaluator 端到端 PASS——真模型驱动真 harness 走真协议，写出 `/app/hello.txt` 内容 exactly `HELLO\n`。脚本在 `local-model/fake_eval.py`，模型文件和二进制不进仓库（已 gitignore）。
- `.github/workflows/dev-run.yml` 已写好（手动触发，默认跑 `wind-diaphragm-shear`——checks 类，无需 LLM judge）：Actions runner 上起 llama.cpp + Qwen2.5-14B-Instruct Q4_K_M（16k 上下文、q8 KV，模型+KV 约 10.6 GB，runner 16 GB 够用），先探活再跑 `eval/run.py`，结果和 artifacts/ 以 workflow artifact 形式上传；HF_TOKEN 走 repo secret，只写进 job 内 env 文件，绝不打印。
- **还没做完：dev-run.yml 还没 push 到 GitHub，workflow 一次没触发；开发集分数仍为 0；artifacts/ 还没有。** 需主代理把新文件传上仓库（本地推不上去），再在 Actions 页手动触发 dev-run。
- 分数仍为 0（没跑开发题），没编造成绩。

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
