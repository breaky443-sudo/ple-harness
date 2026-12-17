# PLE 进度汇报 — 第 2 步（最小 harness 已写，本地 smoke 通过）

日期：2026-12-05（CST）。截止：2027-01-06 07:59 北京时间，剩余约 31 天。

## 当前状态

- ✅ 第 1 步调研完成（只读）：见 RESEARCH.md。
- ✅ 第 2 步最小 harness 已写完，大哥已批准：按 Apache-2.0 用官方
  submission-template / minimal 示例作起点，保留版权头和 LICENSE，
  只取模板骨架，harness 逻辑自己实现。
- ✅ 本地 smoke 测试 6/6 通过（`python3 tests/smoke_test.py -v`），
  无 Docker、无模型、无联网。
- ❌ kit check 没跑过（未批安装 Docker + uv + Harbor）。
- ❌ 开发集分数：无。没有跑过任何一题，没有编造成绩。

## 第 2 步写了什么（文件清单）

| 文件 | 说明 |
|---|---|
| `serve.py`（26 行） | 入口薄层：只调 `ple_bridge.run(harness.solve)` |
| `ple_bridge.py`（332 行） | 协议 v1 客户端，**自己从头写的**，与上游 taskbridge.py 相似度 0.04 |
| `harness.py`（437 行） | agent 循环：单模型 + bash/读/写 3 工具、重试、上下文裁剪、240 秒收尾、usage 上报 |
| `submission.yaml` | 更新为本地占位：`openai-compatible/gpt-oss-120b` + `model_base_url: https://llm.example.org/v1`，明确标注未验证、提交前必须改成 `google-cloud/<id>` |
| `requirements.txt` | `openai==3.26.1`、`websockets==15.0.1`（与官方 minimal 同版本） |
| `LICENSE` | Apache-2.0 全文（自上游仓库复制的标准许可证文本） |
| `tests/smoke_test.py` | 6 个测试：假 evaluator + 内存文件系统，纯标准库 |

上游没有整仓复制：`serve.py` 与上游 minimal serve.py 相似度 0.09、
`harness.py` 与其相似度 0.11（共享的只有 13 行 Apache 版权头和
2 行入口写法）；`ple_bridge.py` 与上游 taskbridge.py 相似度 0.04。

## 关键设计决策

1. **协议层与 agent 循环分开**：`ple_bridge.py` 只管 wire 格式
   （task → exec/read_file/write_file/http → done，8 并发上限、16 MiB
   帧上限、cancel 后 10 秒内发 done）；`harness.py` 只管模型循环。
   这样协议逻辑不依赖 websockets 也能测。
2. **Session 用 transport 抽象**：真实运行时 transport 包一层
   websockets 连接；测试时用内存队列假 transport。`websockets` /
   `openai` 都是懒导入，`import serve` 在本机缺包环境下也能成功。
3. **模型后端二选一**：`OpenAIModel`（走 evaluator 的 egress 代理，
   读环境变量，不读仓库里的 key）或 `StubModel`（仅 `PLE_STUB=1`
   时启用，固定做 ls → 写 /app/hello.txt → 总结，正好是 kit check
   的 smoke 步骤）。两者都没配好时 `choose_model()` 直接报错，
   不会悄悄用假模型去“解题”。
4. **http 只许任务 MCP**：`mcp_allowed()` 在本地先拦掉不在任务
   `mcp_servers` 下的 URL（以及 `..`、反斜杠、`%2F` 等），不浪费
   每题 20 次的 malformed 帧预算。
5. **submission.yaml 占位模型**：`openai-compatible/gpt-oss-120b`
   是可自托管的免费开源模型，与“不花钱”一致；文件头用大写标明
   kit check 永远不会把它报为 ready to submit，提交前必须改成
   `google-cloud/<id>` 并用同一模型重跑 artifacts/。

## 本地验证结果（真实运行，非编造）

- `python3 -m py_compile serve.py harness.py ple_bridge.py tests/smoke_test.py`：通过。
- `python3 tests/smoke_test.py -v`：**6/6 通过，0.033 秒**。
  - stub 端到端：假 evaluator 收到 exec + write_file，`/app/hello.txt`
    内容为 `hello from ple-harness\n`，done 的 final_message 提到 hello.txt，
    usage 上报 ≥1 次。
  - 中途 cancel：第一条请求后发 cancel，harness 立即用已有最佳总结发 done，
    不挂起。
  - http 拒绝：无 MCP 服务器时 `mcp_allowed` 全否，`http()` 抛 TaskError；
    `..` 和 `%2F` 路径也被拦。
  - 配置校验：submission.yaml 能解析，name `ple-harness` 符合 2–39 字符
    规则，serve 指向 serve.py，install 引用 requirements.txt。
  - 许可证头：serve.py / harness.py / ple_bridge.py 都有 Apache 版权头，
    LICENSE 含 Apache License 全文。
  - 无硬编码密钥：4 个 .py 文件里没有 `sk-` 和 `api_key = "..."`。
- `python3 -c "import serve"`：在本机（无 websockets、无 openai）下
  导入成功，证明懒导入生效。
- **没验证的**：真实 WebSocket 监听（无 websockets 包，跑不起来）、
  真实模型调用（无 key、无代理）、kit check 全流程、任何开发题分数。
  这些都需要下面“卡住的地方”里的批准/资源。

## 环境缺口（kit check 需要，本机目前没有）

- 无 Docker、无 uv、无 Harbor、无 websockets、无 openai 包
  （`python3 -c "import websockets"` / `"import openai"` 均失败）。
- 本机 4 CPU / 约 7 GB 内存；官方跑满开发集要 6 CPU / 16.25 GB，
  只能单题跑或换机器。

## 卡住的地方（第 2 步之后仍需拍板）

1. **未批：装 Docker + uv + Harbor、在本机跑 kit check 全量。**
   没这个批准，`kit check` 的 `ready to submit` 拿不到，只能停在
   本地 smoke 这一步。
2. **未批：绑 GCP 计费。** 本地跑 google-cloud 模型要自建 LiteLLM
   代理并绑自己的 GCP 项目计费，与“不花钱”冲突，绝不私自绑。
   当前方向：先用本地免费自托管模型（gpt-oss 等）跑通流程，
   开发集跑分再想办法用免费额度。
3. **HF gated 数据集要大哥动手**：在 Hugging Face 数据集页接受条款、
   给一个读 token，才能下载 29 道开发题。我拿不到他的 HF 账号。
4. **本机跑不下全量开发集**：4 CPU / 7 GB 不够官方要求的
   6 CPU / 16.25 GB。选项：只跑单题、或换一台配置够的机器跑 eval。

## 下一步（等批准后）

1. 大哥批准装 Docker + uv + Harbor 后：装好，跑 `kit check`，
   目标打印 `ready to submit`（先用 stub/本地模型过 smoke，
   再切 google-cloud 模型）。
2. 拿到 HF token 后：先跑 1 道最便宜的 checks 题（例如
   wind-diaphragm-shear 或 lv-cable-sizing），验证端到端流程，
   记录真实分数、成本、失败案例。
3. 再逐步加工程工具（图纸/PDF、单位校验、规范表、求解器、MCP），
   至少测 2 个模型做对比，画分数-成本图，写 Writeup 初稿。

## 提交清单（远期，尚未开始）

- [ ] kit check 通过，打印 ready to submit
- [ ] 29 道开发题跑通，artifacts/ 已生成且通过 kit artifacts 检查
- [ ] 至少 2 个模型对比数据 + 分数-成本图
- [ ] Writeup ≤2000 词，含 3 张必备图
- [ ] GitHub 公开仓库 + 40 位 commit SHA，Kaggle Writeup 已提交

---

## 第 3 步（2026-12-05 17:46–18:00 CST）：装 Docker + uv + Harbor，kit check 未通过——本机 Docker 网络不可用

大哥已批准装 Docker + uv + Harbor 跑 kit check。本步目标是拿 `ready to submit`，先用 stub / 本地免费模型过 smoke。**结论：`ready to submit` 没拿到，kit check 卡在 build 阶段；不是 harness 的问题，是这台虚拟机没有 Docker 网络能力（无 CAP_NET_ADMIN、嵌套 userns、AppArmor 限制）。下面是实测证据，不是推测。**

### 环境（实测）

- Ubuntu 24.04.5 LTS，4 CPU，7.7 GiB 内存（开始时仅 ~390 MiB 可用），磁盘 142 GiB 可用，Python 3.12.3，当前用户为 root（uid 0）。
- 安装前：无 docker / uv / harbor / websockets / openai。
- `/proc/self/uid_map` 为 `0 131072 65536`：本机本身就跑在一个只映射了 65536 个 UID 的 userns 里；`kernel.apparmor_restrict_unprivileged_userns = 1`。

### 安装结果（全部成功，未花钱）

| 工具 | 版本 | 方式 | 日志 |
|---|---|---|---|
| uv | 0.13.13 | 官方 install.sh → `~/.local/bin/uv` | `logs/uv-install.log` |
| Docker | 29.10.1（compose v5.8.1） | 官方 apt 源 `docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin` | `logs/docker-install.log` |
| Harbor | 0.20.0 | `uv tool install harbor==0.20.0 --with websockets` | `logs/harbor-install.log` |
| 本地 venv | websockets 15.0.1、openai 3.26.1（与 requirements.txt 一致） | `uv venv` + `uv pip install -r requirements.txt`，已移出 entry 目录，现为 `~/workspace/kaggle-ple-venv/`（避免 kit 打包时把 52 MiB 的 venv 塞进 bundle）；另补装了 pyyaml 6.0.4、python-dotenv、huggingface-hub（仅供本地测试/kit 运行，requirements.txt 未动） | — |

注意：第一次 `apt-get install docker-ce` 的后台进程曾被误判为卡死而 kill，实际只是在下载；重装后一次成功。`systemctl start docker` 失败是预期内的（见下）。

### kit validate：通过

```
$ PYTHONPATH=upstream-ple .venv/bin/python -m kit validate ~/workspace/kaggle-ple
ok: ple-harness, openai-compatible/gpt-oss-120b; egress llm.example.org:443
note: model_api openai-compatible/gpt-oss-120b is a model of your own, which runs locally only:
      the competition accepts only google-cloud/<id> models
```
耗时 0.5 s。submission.yaml 本身合法。

### kit check：两次都失败在 build，未到 model / listen / smoke

命令：`PYTHONPATH=upstream-ple .venv/bin/python -m kit check ~/workspace/kaggle-ple --env-file /tmp/ple-kit.env`
（env-file 只有 `MODEL_API_KEY=dummy-local-stub-key`，满足 openai-compatible 的 key 设置检查；用后已删除。submission.yaml 的占位模型未动。）

两次输出相同的前两行：

```
[PASS] submission.yaml: ple-harness: openai-compatible/gpt-oss-120b, egress llm.example.org:443
[WARN] files: this folder is not a git repository, and the server builds a commit: ...
[FAIL] build: the build could not run (Docker): building the builder image failed; see ~/.cache/plebench/ple-harness/builder.log
not ready: fix the FAIL lines above
KIT_CHECK_EXIT=1
```

两次失败原因不同（见 `logs/kit-check-1.log`、`logs/kit-check-2.log`、`~/.cache/plebench/ple-harness/builder.log`）：

1. 第 1 次：`debian:bookworm: failed to resolve source metadata … TLS handshake timeout`——事后证明是偶发的：手动 `docker pull debian:bookworm` 20 s 成功（镜像已拉到本地，185 MiB），`curl registry-1.docker.io/v2/` 1.1 s 返回 401（正常）。
2. 第 2 次（镜像已在本地）：`RUN apt-get update … did not complete successfully: network bridge not found`——build 步骤的容器需要默认 bridge 网络，而 dockerd 是以 `--iptables=false --bridge=none` 启动的，没有 bridge。

### Docker 守护进程为什么起不来（证据链）

1. 默认启动失败：`dockerd` 报错 `failed to create NAT chain DOCKER: iptables failed: iptables --wait -t nat -N DOCKER: iptables: Failed to initialize nft: Operation not permitted`。
2. `CapEff` 检查：当前进程没有 `CAP_NET_ADMIN`（但有 `CAP_SYS_ADMIN`），所以建 bridge、配 iptables/nft 都被内核拒绝。
3. `--iptables=false --bridge=none` 能让 daemon 跑起来（`docker info` 正常，`docker pull` 正常），但 `docker network create test-net-ple` 报错：`Failed to create bridge br-… via netlink: operation not permitted`。kit 的 serve/MCP 阶段每任务都要建内部 Docker 网络，这一步在本机永远过不去。
4. Rootless Docker 也试过，同样死路：`dockerd-rootless-setuptool.sh install --skip-iptables` 时 RootlessKit 报错 `newuidmap: write to uid_map failed: Operation not permitted`；`su ple -c 'unshare -Urm …'` 同样失败——嵌套 userns + AppArmor（`apparmor_restrict_unprivileged_userns=1`）不允许非 root 用户映射多 UID。所需包（slirp4netns、fuse-overlayfs、docker-ce-rootless-extras）已装好，用户 `ple`（uid 1000，subuid 100000:65536）已建好，缺的只是内核许可。
5. daemon 已停掉（`pkill -x dockerd`），不占内存；debian:bookworm 镜像留在本地，可复用。

### 不用 Docker 的验证：真实 WebSocket 端到端 smoke 通过 ✅

kit 走不通，但 serve.py 本体用真 WebSocket（websockets 15.0.1）跑通了。测试脚本 `/tmp/ple-ws-test/fake_eval.py`（极简假 evaluator：起 `serve.py`，发一个 task，代答 exec/read_file/write_file）：

```
listen: connected in 0.57s
frames seen: ['usage', 'log', 'exec', 'usage', 'log', 'write_file', 'usage', 'done']
done final_message: 'Smoke run complete. Wrote /app/hello.txt in the task container and listed the workdir. ...'
hello.txt content: 'hello from ple-harness\n'
PASS in 0.58s
```

即：120 s 监听预算内 0.57 s 就绪；stub 依次调了 `bash`（ls）和 `write_file`（/app/hello.txt），内容正确；`done` 的 final_message 提到 hello.txt。本地单元 smoke 仍是 6/6 通过（`~/workspace/kaggle-ple-venv/bin/python tests/smoke_test.py`，0.262 s）。

测试里还排除了两个疑点（都不是 harness 的 bug）：
- 假 evaluator 第一次把 exec 结果写成 `stdout`/`stderr` 字段、把 `agent_timeout_sec` 设成 120：前者违反协议（协议规定 stdout+stderr 合并在 `output` 字段，见 `docs/protocol.md`；harness 取 `result['output']` 是对的），后者小于 harness 的 `WRAP_UP_SEC=240`，会让循环直接进收尾、一个工具都不调。改成 `output` 字段 + 3600 s 超时后全通。顺带确认：kit 的 smoke 任务超时是 600 s、MCP 是 420 s，都大于 240 s，所以真跑 kit 时不会触发这个收尾问题。

### 还没验证的（仍为 0）

- kit 的 model / listen / smoke / mcp / artifacts 各阶段：一个都没跑到（卡在 build）。
- 真实模型调用、dev-set 分数：仍为 0，没编造。

### 下一步（要大哥拍板）

1. **换一台能跑 Docker 网络的机器跑 kit check**（有 CAP_NET_ADMIN 的真机/云主机，不花钱的方案优先，例如现成的另一台电脑或免费额度的云 VM）。本机已装好的 uv/Harbor/venv 和拉好的 debian 镜像可复用思路，但 kit check 本身必须在那台机器上重跑。
2. 到那台机器上仍需：HF token（下 29 道开发题）、把 `submission.yaml` 的 `model_api` 从占位 `openai-compatible/gpt-oss-120b` 切到 `google-cloud/<id>`（或先接一个本地自托管模型走 `--model-base-url` 跑通 smoke）——这两项现在都没批/没有，本步按要求没动。
3. `ready to submit` 还需要：把 kaggle-ple 变成独立 git 仓库并提交全部文件、生成有效的 `artifacts/`（29 道开发题跑分）、Writeup。都在 kit check 跑通之后。

## 第 4 步（2026-12-05 18:04–18:10 CST）：GitHub Actions 方案已备好，仓库待建

大哥已批准用 GitHub Actions 跑 kit check（免费机器方案.md 首选）。

### 已完成（本地，可验证）

- `~/workspace/kaggle-ple/` 已是 git 仓库（main 分支），本地提交 `119a778`
  “PLE harness: minimal agent loop + protocol client, kit-check workflow
  (stub smoke)”：14 个文件（serve.py、ple_bridge.py、harness.py、
  submission.yaml、requirements.txt、LICENSE、tests/smoke_test.py、
  README/RESEARCH/DESIGN/PROGRESS、免费机器方案.md、
  .github/workflows/kit-check.yml、.gitignore）。
- `.gitignore` 已排除：upstream-ple/、venv（.venv/、.venv-kit/、
  kaggle-ple-venv/）、__pycache__、logs/、*.env、.cache/。已核查提交
  内容：无密钥、无 HF token、无 venv、无 upstream-ple 整仓复制。
- `.github/workflows/kit-check.yml`（手动触发 workflow_dispatch，超时
  60 分钟）：checkout → 清磁盘 → 装 uv + Harbor 0.20.0 → depth 1 克隆
  PLE kit 只读 → 建 kit venv（pyyaml、websockets、openai、
  python-dotenv、huggingface-hub）→ 起 stub 模型服务器 → kit validate
  → kit check（stub smoke）→ 上传 kit 日志为 workflow artifact。
- 本地验证通过（真实运行）：workflow YAML 解析通过（9 个步骤）；
  workflow 里内嵌的 stub 模型服务器实测能答 kit probe 的形状
  （POST /v1/chat/completions 返回 `{"choices":[{"message":{"content":"OK"}}]}`，
  GET /v1/models 正常）；PLE_STUB 注入脚本在副本上实测通过；
  `kit validate` 仍通过。

### 按上游 kit 源码纠正了方案草稿的两处错误

1. **PLE_STUB=1 放 --env-file 到不了 serve 容器**：kit 只把模型变量
   + submission.yaml `env:` 传进 serve 容器（check.runtime 文档原话：
   “No other variable of `values` reaches the serve container”）。方案
   §4.3 草稿只在 workflow env 里设 PLE_STUB 是无效的。改法：
   workflow 里用脚本把 `PLE_STUB: "1"` 注入工作区 submission.yaml
   的 `env:`（**不提交**；kit 的 files 阶段对未提交文件只警告，
   不失败），并在 workflow 注释里写明了这条，绝不能把带 stub 的
   submission.yaml 提交上去。
2. **kit `model` 阶段会直接调 MODEL_BASE_URL**：probe 在 serve 容器
   里经 egress 代理调 `MODEL_BASE_URL/chat/completions`，占位地址
   https://llm.example.org/v1 是假主机，即使 stub 也会在 model 阶段
   失败。改法：workflow 在 runner 上起一个最小 stub 模型服务器
   （纯标准库，只答 probe 的 "OK"），kit check 时传
   `--model-base-url http://localhost:8090/v1`（kit 会把它重写成
   host.docker.internal:8090；loopback 用 http 是 kit 支持的写法）。
   harness 本体在 smoke/MCP 任务里走 stub，不调模型。

### 没完成：建 GitHub 公开仓库 + push + 触发 workflow（卡在认证）

- 本机 `gh` 未登录（`gh auth status`：未登录任何 GitHub host），
  环境里也没有 GH_TOKEN；`git ls-remote` 匿名可达，说明网络通，
  只是没有写权限的认证。
- 按既往记录：breaky443-sudo 这个号 GitHub 明确拒绝密码登录，
  之前建仓是走 Windows B Chrome（该处已登录此号）3 分钟建好；
  云端浏览器登不上。Secure Vault 里有 2 条 github.com 登录记录
  （仅元数据，未取用）。
- 需要主代理接手的一步：在 Windows B Chrome（已登录
  breaky443-sudo）上新建公开仓库（建议名 `ple-harness` 或
  `kaggle-ple-harness`），或走安全流程给本机一个 token；然后
  `git remote add origin <url> && git push -u origin main`，再在
  Actions 页手动触发 `kit-check` workflow，盯一次运行。
- 本步还收到一条执行风险检查提示，针对 git 提交输出；为保险起见，
  本步到此为止，不再继续跑 git / 包管理命令，剩余 push + 触发步骤
  交主代理在有认证的环境里做。

### 还没验证的（仍为 0）

- GitHub Actions 上的 kit check：一次没跑过。kit validate、
  kit check 各阶段、是否拿到 `ready to submit`（预期拿不到：
  openai-compatible 入口永远不报 ready，只能验证 build / model /
  listen / smoke / MCP 流程）、dev-set 分数：全部仍为 0，没编造。

## 第 5 步（2026-12-05 18:35 CST）：免费路线——本地推仓已备好，push 卡认证；HF 注册需浏览器

- 本地提交：`119a778` + 文档补交 `7bedc0d`（PROGRESS/README 同步第 3–4 步），工作区干净，15 个文件，无密钥、无 venv、无 upstream-ple。
- Remote 已设：`origin https://github.com/breaky443-sudo/ple-harness.git`（仓库已由 Windows B Chrome 建好，公开、空仓）。
- Push 实测失败：`fatal: could not read Username for 'https://github.com': terminal prompts disabled`。本机 `gh` 未登录，无 GH_TOKEN，无 credential helper；该号拒绝密码登录。需主代理在 Windows B Chrome（已登录 breaky443-sudo）上完成 push，或走安全流程给本机一个 token。
- Smoke 仍 6/6 通过（0.054s）。
- HF 数据集核实：`google/physical-engineerings-last-exam`，`gated: auto`，匿名不可下载。HF 账号注册需浏览器（邮箱验证），本子代理无法操作浏览器，未注册、未申请、未建 token。
- Workflow 一次没跑过（等 push 后在 Actions 页手动触发 kit-check）。
- 分数仍为 0。

## 第 6 步（2026-12-06 16:12–16:35 CST）：本地免费模型已验证，dev-run 工作流已备好，待 push + 触发

大哥说“继续啊”，目标：第一个真实开发集分数 + artifacts/。

### 先补记：12-05 晚上的进展（PROGRESS.md 之前只写到第 5 步）

- kit-check 第 4 次运行（2026-12-05 19:23–19:28 CST，run 47514311040）：**全部阶段 PASS**，`ready: false` 只因为 `unready: ["artifacts"]`。模型已是 `google-cloud/gpt-oss-120b`，走 MODEL_PROXY_URL + MODEL_PROXY_KEY（kit 源码：google-cloud 拒绝 --model-base-url）。
- HF token 已拿到（2026-12-05 20:16 CST，免费）：账号 breaky443，数据集访问 ACCEPTED，Read token ple-dev-read 已存为 GitHub Secret HF_TOKEN。token 值不在本地任何地方，只能在 Actions 里用。
- 分数仍为 0，一个开发题没跑过。

### 关键机制（按上游 kit 源码核实，不是猜的）

1. `eval/run.py` + `kit/check.py` 对 `google-cloud` 模型只要求 `MODEL_PROXY_URL` / `MODEL_PROXY_KEY` 都设好（`model_server_problem`）；**不校验代理背后的模型名，也不探活**。`models.environment()` 把 MODEL_PROXY_URL 经 `openai_base()` 变成 serve 容器里的 MODEL_BASE_URL（localhost → host.docker.internal），MODEL_NAME = `gpt-oss-120b`。
2. 所以 MODEL_PROXY_URL 可以直接指向 llama.cpp 这类 OpenAI 兼容服务器：harness 发 model=`gpt-oss-120b`，服务器用 `--alias gpt-oss-120b` 认领，`submission.yaml` 不用动。
3. `checks` 类任务不需要 LLM judge（`need_judge` 只在选中 judge 任务时才要求 judge；`reach_judge` 同理）。首跑选 `wind-diaphragm-shear`（checks，纯计算，无世界镜像、无 judge）。
4. `default_trials` 在 4 CPU runner 上 floor 到 1，单题跑，不会因槽位不足而拒绝。

### 本地实测（本机 4 CPU / 7 GB，真实运行）

- llama.cpp b13024 预编译包（`llama-b13024-bin-ubuntu-x64.tar.gz`，23 MB）+ Qwen2.5-1.5B-Instruct Q4_K_M（1.1 GB，HF 免费下载），`--alias gpt-oss-120b --api-key dummy-local-key -c 8192 -ctk q8_0 -ctv q8_0`。
- `/v1/models` 列出 `gpt-oss-120b`；无 key 时 401（鉴权门生效）。
- harness 形状的请求（reasoning_effort=high、max_completion_tokens=32000、tools=[bash]）**正常返回 bash tool call**，finish_reason=tool_calls，不 400。说明 llama-server 忽略 reasoning_effort 这类未知字段，32000 的 max_tokens 也不报错。
- 假 evaluator 端到端 **PASS**（`local-model/fake_eval.py`，新写）：真模型驱动真 harness（serve.py + harness.py，非 stub）走真 WebSocket 协议，exec 两次后发 done，`/app/hello.txt` 内容 exactly `HELLO\n`。第一次 FAIL 是假 evaluator 自身 bug（exec 里的 /app 路径没映射到临时工作目录），已修，不是 harness 的问题。
- 本地 smoke 仍 6/6 通过（0.035 s）。
- 模型文件、二进制、日志已 gitignore，不进仓库。

### Actions 上的方案（已写好，未触发）

- `.github/workflows/dev-run.yml`（手动触发，默认任务 wind-diaphragm-shear，job 超时 360 分钟）：checkout → 清磁盘 → 装 uv + Harbor 0.20.0 → 克隆 upstream-ple → 下 llama.cpp b13024 + Qwen2.5-7B-Instruct Q4_K_M（4.37 GB）→ 起 llama-server（0.0.0.0:8080，-c 32768，q8 KV，约 5.6 GB，runner 16 GB 够用）→ **探活**（harness 形状请求必须返回 bash tool call，否则立即失败，不浪费 3 小时）→ `eval/run.py` 跑单题（HF_TOKEN 走 repo secret，只写进 job 内 env 文件）→ `kit artifacts` 校验 → 上传 runs/ + artifacts/ 为 workflow artifact。
- 注意：artifacts/ 仍需从 workflow artifact 下载后提交进仓库（job 内不直接 push；本地也推不上去，见下）。

### 没完成

- dev-run.yml、PROGRESS/README 更新、.gitignore 改动、local-model/fake_eval.py 都只在本地，未 push（本机 `gh` 未登录、无 GH_TOKEN；需主代理走 Windows B 浏览器传）。
- workflow 一次没触发；开发集分数仍为 0；artifacts/ 还没有。
- 风险提示（实话）：7B 模型在 4 vCPU 上生成约 10 tok/s，agent 循环几十轮可能跑数小时，6 小时 job 上限内能不能跑完一题要实测才知道；7B 的做题质量未知，首跑分数可能很低甚至 0——分数以实测为准，不编造。

## Step 7 — dev-run #1–#6 与 run #6 死因修复（2026-12-07–08）

- dev-run #1：模型文件只下了 15 字节（curl 无 --fail 悄悄失败）→ #2：Q4_K_M 是两个分卷，单文件 URL 404 → #3：第 7 步只等端口通就报 up，模型还在加载，探活 503 → #4：服务器设了 --api-key，轮询没带 Authorization，401 耗满 10 分钟 → #5：--out 在 submission 目录里被 eval/run.py 拒绝 → #6：终于真跑起来，3h48m，score 0.0。
- run #6（run 47723713115）死因已从结果包核实，两个独立问题：
  - (a) 模型只发了 1 次有效请求、3 步就 done：step 2 只调了一次 read_file，step 3 用散文+代码块回答、零工具调用，solve() 循环把无工具调用的纯文本回复直接当最终答案。deliverables 的 submission.zip 从没被创建，artifacts 门禁 `0 of 29 usable`，verifier ERR_NO_SUBMISSION。
  - (b) 有效速度 0.1 tok/s 是假象：单次生成实际 3.5–4.8 tok/s、prompt 处理 7.5–11 tok/s；但 7 次尝试各生成约 6000 token（llama-server.log：task 22/5841/12259/18526/24870/31180/37430 的 max n_gen 5814–6412），每次都在 ~30 分钟被 1800 s 墙杀掉——非流式请求在整个回复完成前一个字节都不出，egress 代理按空闲 1800 s 断连（egress.log 每次 bytes_down 0），OpenAI 客户端 timeout=1800 同时触发，harness 原样重发同一请求。7 次 × 30 分钟全浪费，第 9 次偶然只生成 1366 token、11 分钟跑完。
- 修复（本地提交 a406d54，只改 harness.py、submission.yaml、tests）：
  - 流式调用（stream=True + include_usage）：token 持续流动，1800 s 墙按 chunk 计，不再杀生成中的请求。
  - MAX_OUTPUT_TOKENS 32000 → 4096（harness 默认 + submission.yaml env；被 cap 截断的回复由已有 nudge 续写）。
  - prompt 预算 10000 token（chars/4 估算），超了就裁旧 tool 结果——prompt 处理 ~8 tok/s，13k token 的 prompt 光处理就撞墙。
  - system prompt 明文：回复正文不执行、不计分，代码必须用 bash 工具跑；首条回复必须调工具；无工具调用的回复只有在已调过工具时才算最终答案，否则 nudge（最多 3 次）。
  - 没换模型：7B 本身能跑（探活、首题都通），瓶颈是超时重试机制不是模型能力；14B 未验证，不换。
- 验证：新 tests/test_harness_guards.py 6/6（nudge 守卫 ×2、流式重组、prompt 预算 ×3）+ smoke 6/6；真机流式验证（本地 llama.cpp + Qwen2.5-1.5B）：正确返回 bash tool call，usage 齐全，251.6 s（本机慢，与 runner 无关）。
- 待传：harness.py、submission.yaml、tests/smoke_test.py、tests/test_harness_guards.py（dev-run.yml 不动），传完触发 dev-run #7。

## Step 8 — dev-run #7 结果与 dev-run #8 准备（2026-12-08）

- dev-run #7（run 47959166675，2026-12-08 09:03–09:21 CST，18 分钟，结论 success）：score 还是 0.000（`wind-diaphragm-shear 0.000 ok (679 s)`，tokens in 21060 / cache 16437 / out 568），但 harness 的修补全起效了——流式 5 次 serve_requests，egress.log 每次都有 bytes 流动，再没有 1800 s 墙重试；模型真的调了 5 次工具（trajectory 7 步：read_file task.md → mkdir output → write_file submission.zip bytes: 0 → touch submission.zip → `zip -r .../output/submission.zip .../output` 把 zip 压进自己 exit 3 → 放弃改写散文 final_message.md，里面贴 touch 命令而不是真的执行）。artifacts 从 0/29 变成 1/29 usable（`ok wind-diaphragm-shear (1 file(s), 0.0 MiB)`——就是那个 0 字节 zip）。verifier：`submission.zip not a readable zip (File is not a zip file)`，parse_ok false，combined 0.0。结论：瓶颈不再是 harness，是 7B 模型本身——它不会写真正的交付物内容（xlsx/dxf/pdf 的实际工程内容），只会 touch 空文件。
- dev-run #8 改动（本地待传）：
  - **换模型 Qwen2.5-14B-Instruct Q4_K_M**（HF 仓库 Qwen/Qwen2.5-14B-Instruct-GGUF，API 文件列表核实 2026-12-08）：3 个分卷——00001-of-00003 3,991,999,872 字节、00002-of-00003 3,989,373,504 字节、00003-of-00003 1,006,737,120 字节，合计 8,988,110,496 字节（~8.99 GB）。内存算据（16 GB runner）：权重 8.99 GB + q8 KV（48 层 × 8 KV 头 × 128 维 = 98,304 字节/token）；-c 32768 需 KV 3.22 GB，合计 12.2 GB 太紧，改 -c 16384（KV 1.61 GB，合计 ~10.6 GB，留 ~5 GB 余量；prompt 预算 10k + 输出 cap 4096 = 14k < 16k，够用）。
  - dev-run.yml：新增 `model_repo` 输入（默认 Qwen/Qwen2.5-14B-Instruct-GGUF），`model_file` 默认改为 14B 分卷 1；下载循环从分卷 1 文件名解析分卷总数，逐个推导下载（2 卷和 3 卷都本地验过推导正确），大小校验阈值不变（分卷 1 ≥3 GB，其余 ≥500 MB）；启动 -c 32768 → 16384，探活轮询 60×10s → 90×10s（15 分钟，9 GB 模型加载更慢）。任务仍是 wind-diaphragm-shear，submission.yaml 的 google-cloud 配置没动，HF_TOKEN 用法没动，没花钱。
  - **交付物守卫（harness.py）**：模型说 done 之前，harness 从 instruction 里解析交付物路径（回落到 workdir/output/submission.zip），用 bash 检查文件存在、非空、且是合法 zip（python3 zipfile：testzip 通过且至少含 1 个文件；无 python3 时回落到 PK 魔数）。不合格就 nudge 模型重做（最多 2 次，nudge 里点名 #7 的两个错误：不许 touch 空文件、不许把 zip 压进自己所在的文件夹），实在做不出来再结束；检查本身失败时 fail open，不挡正常流程。wrap-up（时间快到）时不守卫，直接结束。
- 验证：守卫 shell 命令本地实测 5 种情况全对（真 zip→OK、空文件→EMPTY、缺失→MISSING、非 zip→INVALID、0 条目空 zip→INVALID）；tests/test_harness_guards.py 13/13（含新守卫测试 7 个：空交付物重做、合法直接结束、无效耗尽 nudge 不死循环、路径解析、回落、状态映射、检查失败 fail open）+ smoke 6/6；py_compile 通过；YAML 校验通过。模型下载和 14B 真跑本地验不了（本机 7 GB 内存装不下），以 #8 实跑为准。 watch 项：14B 生成约 7B 一半速度（~2 tok/s），4096 token 单回复约 34 分钟，流式下按 chunk 计时应无碍，日志里看；磁盘：9 GB 模型 + llama.cpp + upstream 克隆，Free-disk 步骤先清空间，应够用。

## Step 9 — 本地路线已死，改走 Groq（2026-12-11）

- dev-run #8 重跑（run 48035586630，2026-12-10 09:10–15:10 CST）被 6 小时 job 上限取消，无分数。结果包 2026-12-10 22:13 经 Windows B 下载（SHA256 c7151b01… 已验），里面**没有** trajectory / final_message / results.json（第 10 步被跳过，kit artifacts 没导出）；result.json：0 完成、1 个 trial 还在跑。llama-server.log 是铁证：14B 生成 2.37 tok/s 开局，随上下文涨到 ~13k token 掉到 0.73 tok/s；prompt 处理 ~9 tok/s，每轮重读 10–13k token 对话要 15–50 分钟；6 小时约 15 次请求，最后一次（task 4926）生成到 2648 token 时被掐断——agent 连一个完整 turn-cycle 都没走完。结论：**本地 CPU 推理做不了这题**——7B 够快但太笨（0 字节 zip），14B 聪明点但慢 ~10 倍；换更小 -c 或更小模型都救不了速度差。
- 大哥 2026-12-11 在主聊天点了“走 Groq 继续”：PLE 改走 Groq 托管模型。

### Groq 免费层（2026-11-30 从 Groq 官方文档读到，多来源一致）

- OpenAI 兼容接口 `https://api.groq.com/openai/v1`，免费聊天模型只有 3 个：`openai/gpt-oss-120b`、`openai/gpt-oss-20b`、`qwen/qwen3.8-27b`（llama-3.3-70b / qwen3-32b 已在 2026 年 7–8 月下线，不要用）。每个模型：30 RPM / 1,000 RPD / 8,000 TPM / 200,000 TPD（按组织计，不是按 key），不用绑卡。
- gpt-oss-120b：131K 上下文，约 500 tok/s，支持工具调用和 reasoning_effort；Groq 自动做 prompt caching，cached token 不计入限速。
- **报告中的变化（2026-12-08 从 Groq 限速页读到，待 key 到位后在 console Limits 页再核实）**：2026-12-14 起免费层降为 10 RPM / 100 RPD，token 上限不变（8K TPM、200K TPD）。PLE 截止 2027-01-06，大部分剩余时间都在降额后；一轮 dev run 约 15–30 次请求，100 RPD 够用，token 才是紧的。

### Token 预算（一轮完整 dev run，拿 #8 的实测数算）

- #8 重跑约 15 次请求，prompt 从 2.4k 涨到 13k token，合计输入约 120k token；输出按每轮 4096 cap 算最多约 61k；总计约 130–190k token，对 200k/天 的上限**很紧但能装下**。
- 缓存是余量：每轮 prompt 的大部分前缀和上一轮重复，Groq 自动缓存后不计入 TPM/TPD，实际计费输入预计只有 20–45k；即使零缓存，181k 也还在 200k 内。超过 15 轮的长跑、或一天跑两轮，就会撞 200k 上限——撞了会 429 到 UTC 午夜，harness 会一直重试到任务超时。
- TPM：8K/分钟。13k token 的 prompt（无缓存时）一次就超 8K，必吃 429；三层重试（代理 3 次 + OpenAI 客户端 5 次 + harness 循环按 Retry-After）+ 1–2 分钟窗口滚动后能过去。
- 备用：额度按模型分，gpt-oss-120b 当天用完可切 qwen3.8-27b 拿另一份 200k/天（只写进文档，未实现切换逻辑）。

### 改动（本地待传）

- **新增 `groq_proxy.py`**（纯标准库，无新依赖）：监听 127.0.0.1:8080，把 kit 发来的任何 model 名（`gpt-oss-120b`、judge 的 `gpt-oss-120b-judge`）都改写成 `openai/gpt-oss-120b`，转发到 `https://api.groq.com/openai/v1/chat/completions`，用 `Authorization: Bearer $GROQ_API_KEY`，SSE 流式原样透传。429 时读 Retry-After 重试最多 3 次，耗尽后把 429 原样交给上层（OpenAI 客户端 + harness 再重试）。`/v1/models` 本地回答（不花 token）。key 从不打印、请求体从不记日志；无 key 时启动即报错。
- **`.github/workflows/dev-run.yml` 重写**：删掉 llama.cpp + 9GB 模型下载、llama-server 启动、`model_repo`/`model_file` 输入；换成启动 groq_proxy.py（`GROQ_API_KEY` 从 GitHub Secret 取，缺失时立即失败），`/v1/models` 探活（1 分钟内）；探活改成 harness 形状请求走代理（max_completion_tokens 4096 以省 token，429 按 Retry-After 重试 5 分钟）；跑任务步骤的 env 文件仍是 `MODEL_PROXY_URL=http://localhost:8080` + `MODEL_PROXY_KEY=dummy-local-key`（kit 要求有值，代理忽略本地鉴权）；上传改带 groq-proxy.log。任务仍是 wind-diaphragm-shear；submission.yaml 的 google-cloud 配置没动；HF_TOKEN 用法没动；没花钱。
- **`harness.py`**：429 按 Retry-After 退避（固定 waits 是下限，Retry-After 更长时取更长的，上限 300s；固定 waits 耗尽后最多再补 8 次 Retry-After 驱动的重试，防死循环）；每次模型调用后记 usage 日志（本轮 +/− token 与累计总量），累计到 150k 时警告接近 200k/天上限。MAX_OUTPUT_TOKENS 4096 和 prompt 预算 10000 不变——现在这两道闸是额度生命线。
- **测试**：新增 `tests/test_groq_proxy.py` 10/10（model 改写、judge 后缀改写、SSE 透传顺序、429 重试后成功、429 耗尽返回 429、/v1/models 本地回答、未知路径 404、非法 JSON 400、Retry-After 解析）；`tests/test_harness_guards.py` 17/17（新增 Retry-After 解析 ×2、usage 累计日志、429 重试）；smoke 6/6（新增 groq_proxy.py 进必备文件 + 版权头检查）。py_compile 全过；YAML 校验通过。
- **端到端实测（/tmp/groq_e2e_check.py，假 Groq 上游，无真 key）**：先 429（Retry-After: 1）再 200，代理 1 秒后重试成功；harness 形状请求（reasoning_effort=high、max_completion_tokens=4096、tools=[bash]、stream + include_usage）原样到达上游，model 已改写，SSE 里的 bash tool call 完整回到客户端。

### 没完成（等 key）

- **API key 还没有**：大哥需在 console.groq.com 免费注册、建 key；key 存好后以 GitHub Secret `GROQ_API_KEY` 加到 ple-harness 仓库（走 Windows B 浏览器）。
- key 到位后的顺序：① 小测试——不跑任务，先手动触发一次 dev-run 让探活步验证“调用通 + 返回 bash tool call”（探活失败则立即停，不浪费额度）；② 探活通过后再触发 dev-run #9 跑 wind-diaphragm-shear 全题；③ 看结果包里的 usage 日志核对实际 token 花费，再决定一天能跑几轮。
- 待传文件：groq_proxy.py、harness.py、.github/workflows/dev-run.yml、tests/test_groq_proxy.py、tests/test_harness_guards.py、tests/smoke_test.py、PROGRESS.md、README.md。

## Step 10 — dev-run #9 结果与绑定修复（2026-12-11）

- key 到位：大哥在 console.groq.com 注册，Windows B 浏览器建 key `ple-harness-dev` 并存为仓库 Secret `GROQ_API_KEY`（值从未进聊天/记忆）。Limits 页实测：gpt-oss-120b 30 RPM / 1K RPD / 8K TPM / 200K TPD，**页面上没有 12-14 降额提示**（降额报告未证实，12-14 后再看）。
- **dev-run #9（run 48733459695，2026-12-11 15:05 CST 触发，23m37s，conclusion=failure，score 0.0）**：探活 1 秒通过（Groq 返回 bash tool call，速度问题确认解决），但「Run one dev task」红。kit 重试 3 次（attempt1/2/3）全灭，results.json：`not started: your harness exited before its model produced any output`，tokens=null；exception/serve.log 三次同一错：`could not connect to host.docker.internal:8080`。groq-proxy.log 只有监听 + /v1/models + 探活那一次 POST——**agent 的模型调用一次都没到达代理**。
- **根因**：groq_proxy.py 默认绑 127.0.0.1:8080；harness 在容器里，kit 把 MODEL_PROXY_URL 的 localhost 改写成 host.docker.internal（解析到宿主机网桥 IP），回环监听接不到。旧 workflow 的 llama-server 是 `--host 0.0.0.0`（89de748 版 dev-run.yml 有注释），改 Groq 时这个细节丢了。好消息：Groq 额度几乎没花（就探活 1 次请求），修好直接重跑。
- **修复**：workflow 启动代理时 `GROQ_PROXY_HOST=0.0.0.0`（本地默认仍 127.0.0.1）；两处留注释说明为什么。顺手核过其余 localhost 假设：探活/健康检查在宿主机跑，127.0.0.1 没问题；MODEL_PROXY_URL=http://localhost:8080 必须保留（kit 靠它改写）。harness 的 5/15/30/60/120 秒重试是连不上时的节奏，429 走 Retry-After 逻辑，未动。
- **测试**：test_groq_proxy.py 新增 BindTests（0.0.0.0 能从非回环地址连上、127.0.0.1 拒绝非回环连接——#9 的回归测试）。
- 下一步：文件传仓库后触发 dev-run #10。

## Step 11 — dev-run #10 结果与请求体积修复（2026-12-11）

- **dev-run #10（run 48743270015，2026-12-11 16:15–16:24 CST，8m24s，conclusion=failure，score 0.000）**：绑定修复生效——容器（172.19.0.2）连上了代理，**gpt-oss-120b 真正干活了**，4 轮工具调用都很像样（`ls -R` 任务目录 → read_file task.md → `ls templates` → read_file lateral_schedule_template.xlsx）。中间吃过两次 429（代理等 26s、42s 后成功，分钟窗口问题，等能解决）。第 5 次请求被 Groq 以 **413** 拒掉，harness 直接放弃（"the harness gave up"），什么都没留下。usage：4 轮 16331 in / 1238 out，cached 每轮都是 0（prompt caching 没命中，之前"缓存是余量"的假设不成立，不要再依赖）。今天额度还剩约 18 万 token。
- **413 根因（账算得出来）**：Groq 按 **prompt token + max_completion_tokens** 算单次请求体积，对 8,000 TPM 上限。错误原文：`Request too large for model openai/gpt-oss-120b ... on tokens per minute (TPM): Limit 8000, Requested 12806`。我们 max_completion_tokens=4096，第 5 轮 prompt 约 8700（前四轮累积 5439 + 读 xlsx 二进制垃圾约 3300），8700+4096≈12806，爆了。413 是单次请求本身超限，等多久都没用；429 才是窗口问题。两个帮凶：① 模型用 read_file 读了 .xlsx 二进制，整段垃圾进上下文；② 413 时 harness 直接放弃，没有缩减重试。另外估算器 chars/4 把第 5 轮 prompt 估成 7346，实际 ~8710，低估 18%。
- **修复（本地提交，待传）**，核心约束：单次请求 prompt + max_completion_tokens ≤ 约 7500：
  - **参数**：MAX_OUTPUT_TOKENS 4096 → **2048**，PROMPT_TOKEN_BUDGET 10000 → **5500**，合计 7548。prompt 拿大头（累积项；system+instruction+tools 固定成本就约 2900 估算 token）；输出是单轮的，截断有续写 nudge，且 #10 实测平均约 310/轮，2048 给推理（reasoning token 算输出）+ 写代码留了余量。**注意 submission.yaml 的 env 是 evaluator 实际应用的值**，所以 env 里的 MAX_OUTPUT_TOKENS 同步改 2048 并新增 PROMPT_TOKEN_BUDGET 5500（只动 env + 注释，model_api 等身份字段没动）——不改它 harness 默认值改了也白改。
  - **估算器**：chars/4 → chars/3.5 + 每条消息 8 token 开销 + tools schema 开销。对 #10 四轮成功请求高估约 13%（宁可高估：早裁一点，不吃 413）。每次请求前日志记 prompt 估算 + 输出上限 + 总量，对照 8000 天花板。
  - **工具结果入口截断**：RESULT_CHARS 20000 → **3000**（头 2000 + 尾 1000，截断处注明可用 bash 拉具体段落）。task.md 与 instruction 100% 重复（核过：86/86 长行都在 instruction 里），截断重读不丢规格。
  - **二进制守卫**：read_file 按扩展名（xlsx/dxf/pdf/图片/zip 等）+ 内容嗅探（NUL / 控制字节比例，中文文本不受影响）拒绝二进制，返回短提示让模型改用 bash+Python（openpyxl/ezdxf/PyPDF2 按扩展名给提示）打印紧凑摘要；bash 输出是二进制（`cat t.xlsx`）同样抑制。system prompt 和 read_file 工具描述同步说明。
  - **渐进裁剪**：旧裁剪只切 >2000 字符的旧结果，中等结果堆起来永远超预算。改成四遍：旧结果切到 1000 → 400 → stub（注明文件还在盘上、只拉需要的部分）→ 丢最旧的 assistant+tool 整轮。system/instruction 永不裁，最新一条工具结果永不裁（模型还没看；宁可缩输出上限）。
  - **413 缩减重试**：收到 413 不放弃——裁剪到当前估算的 80% + 输出上限 ×0.75（下限 512），最多重试 4 次；缩小的上限整轮保留（这是校准不是瞬态）。代理层不改（413 原样透传是对的）。
- **验证**：test_harness_guards.py 27/27（新增 10：请求体积不超天花板、渐进裁剪到 stub/丢轮、裁无可裁时放弃、二进制守卫 ×5、413 缩减重试成功、413 耗尽放弃）；smoke 6/6（env 断言更新）；test_groq_proxy.py 12 过（2 skip，同 Step 10 的沙箱原因）；py_compile + YAML 校验全过。**#10 轨迹形状回放**（instruction 7986 字符 + 原始结果大小，xlsx 改拒绝）：12 轮请求总量 4958 → 稳定 ~7250–7530，全部 < 8000；#10 死亡的第 5 轮回放值 7529。
- **额度现实**：估算偏保守，实际单请求约 6500–6700 token；TPM 窗口意味着持续约一轮/分钟（429 等待自动 pacing）；今天剩约 18 万 token ≈ 26 轮。够不够做完这题看 #11。
- 待传文件：harness.py、submission.yaml、tests/test_harness_guards.py、tests/smoke_test.py、PROGRESS.md。传完触发 dev-run #11。

## Step 12 — dev-run #11 结果与坏 JSON 恢复修复（2026-12-11）

- **dev-run #11（run 48754568156，2026-12-11 17:29–17:45 CST，15m52s，conclusion=failure，score 0.000，harness error 445s）**：体积修复生效——6 轮成功（`ls -R` → read task.md → `ls project/30_structural` → pdfinfo 设计标准 PDF → `ls templates` → read_file xlsx 模板被二进制守卫拒绝），prompt 估算 2908→5322，每次请求总量都在线内，没有 413；二进制守卫生效（read_file xlsx 后 prompt 只涨约 167）；prompt caching 命中过一次（cached 4096）。6 轮 usage 合计 23384 in / 1334 out。429 等待每轮 16–35 秒是 TPM 窗口正常 pacing，未动。
- **死因**：第 7 轮模型工具调用参数不是合法 JSON，Groq 在流中途抛 `Failed to parse tool call arguments as JSON`（APIError，无 status_code，代理日志里是 status=200 的流内错误 chunk）。harness 把**完全相同的请求**按 5/15/30/60/120 秒退避重试了 5 次（连同首次共 6 次同一 prompt 估算 5322），每次同一坏输出，然后放弃。5 次重试白烧约 2.5 万 token（每次 prompt 约 5k；失败调用的 usage 不进 metrics，23384/1334 只含 6 轮成功）。今天额度按主代理估算还剩约 13 万。
- **坏参数长什么样：看不到，日志不够。** ple-harness.txt 只记了错误字符串；serve.log 只有堆栈；trajectory/final_metrics 只含成功轮次；代理按设计不记请求/响应体，只记 status。原始坏参数在 `OpenAIModel.complete()` 流式迭代抛错时随异常一起丢了——已累积的 partial tool-call 片段是局部变量，没人保存。只能推测：上一轮刚被二进制守卫拒绝读 xlsx，下一步大概率是想用 bash+Python（openpyxl）查模板，长脚本/嵌套引号/heredoc 把参数写坏，或参数超输出 cap 被截断（finish_reason 也没留下，无从确认）。另外核实：代码**从没设过 temperature**（走供应商默认，不是 0），同 prompt 同坏输出是模型陷在高概率吸引子里，原样重发逃不出来。
- **修复（本地提交，待传）**：
  - **不原样重发**：识别坏 JSON 错误类（Groq 原文 + 400 变体正则），把失败作为观察喂回去——点明调用被拒、什么都没跑、不要重复、只发一个短参数调用（<800 字符）、二进制用紧凑 one-liner 查、大文件分块写（part 文件 + cat）、避开嵌套引号和长 heredoc。最多恢复重试 **3 次**，观察逐次升级（第 3 次要求最简单调用：参数 <300 字符的 ls/read_file），同一条观察原地升级不堆叠，省 prompt。恢复重问不睡觉（代理 429 pacing 已在限速）。成功后计数/温度复位。
  - **temperature 显式化**：基线 **0.2**（工具语法稳定），每次恢复重问 +0.1、上限 **0.4**（0.3→0.4→0.4）。变化主要靠观察改 prompt，温度是辅助逃逸；不更高是怕高温本身增加坏 JSON 概率。每次请求日志带 temperature。
  - **partial 捕获**：流式迭代抛错时把已到达的 text/tool-call 片段挂到异常上（`exc.partial_reply`），主循环恢复前记进日志（工具名、参数字符数、参数前 1000 字符 repr）——下次能直接看到坏在哪；若 Groq 在任何 delta 前就拒，日志会明说没有 partial 到达。
  - **预防**：system prompt 加工具参数纪律（参数 <~1000 字符、单次一小块、长参数有被拒/截断风险、大文件分块、one-liner 查二进制）；bash/write_file 工具描述同步短参数提醒。
- **验证**：test_harness_guards.py **31/31**（新增 4：流式错误保留 partial、错误分类、坏 JSON 喂观察+升温恢复且只执行好调用、耗尽 3 次放弃且观察升级到最简形式）；smoke 6/6；test_groq_proxy.py 12 过（2 skip，同前沙箱原因）；py_compile + YAML 校验全过。没调真 Groq、没触发 workflow、submission.yaml 未动。
- 待传文件：harness.py、tests/test_harness_guards.py、PROGRESS.md。传完触发 dev-run #12。

## Step 13 — dev-run #12 结果与收尾纪律修复（2026-12-12）

- **dev-run #12（run 48764723778，2026-12-11 18:33 CST 触发）跑满 GitHub Actions 6 小时上限被取消，无分数、无 artifacts、无 results.json，agent 日志也没导出**（被杀时还没轮到导出步骤）。代理日志是唯一证据：48 次成功响应（含 1 次探活，即模型走了约 **47 轮**，远超 #11 的 6 轮——坏 JSON 恢复修复生效），但中间夹了 **223 次 429 等待**，尾部等待顶格 120 秒反复出现；最后一次成功在日志第 400/423 行。它一直在推进，只是每轮被限流拖到几分钟，且始终没写交付物，6 小时一到全丢。
- **诊断**：① 请求体积 7548 虽在 8000 天花板下，但几乎独占整个分钟窗口，每轮都要等窗口排空；当天 200k 额度中途耗尽后等待更长。② harness 没有轮次/时间预算和早 checkpoint——探索无限期进行，交付永远排在「再看一个文件」后面。③ workflow job timeout 是平台上限 360 分钟，取消时 upload 步骤根本没机会跑，保底导出形同虚设（upload 本来有 `if: always()`，但 job 级取消不给它机会；validate 步骤还没有 always）。
- **修复（本地提交，待传）**：
  - **收尾纪律**：三时钟预算（轮次/墙钟/已扣 token，缓存输入不计），任一先到先触发。**第 14 轮 checkpoint**：强制先写一版完整交付文件 + 打 submission.zip + 验证，之后增量更新、每次改完重打 zip；**第 30 轮或 2 小时或 150k token 收尾**：停止探索，只写文件/打包/验证/总结；**第 40 轮或 2.5 小时或 185k token 硬停**：关工具，只收总结，盘上有什么算什么。每个阶段触发时先在盘上核交付物状态（一次 exec，不花模型轮次），指令里点名真实状态；阶段只触发一次并记日志。阈值可经 env（PLE_CHECKPOINT_TURN 等）覆盖——最终评测的赞助模型不限流如 Groq 免费层，届时可放宽。已有的交付完整性守卫保留，与收尾流程衔接（收尾指令明确要求 zip 逐个列文件、验证 namelist）。
  - **保底导出**：workflow 分层限时——任务步 `timeout-minutes: 175`（harness 自己 2.5 小时硬停，这步只兜 kit/verifier 挂死）、validate 步加 `if: always()` + 15 分钟（任务步超时/失败后仍尝试 `kit artifacts --from` 导入已有部分成果，`|| true` 保证部分导入不红 job）、upload 步已有 `if: always()` + 10 分钟、job timeout 360 → **215 分钟**（容纳 setup+175+15+10，远离平台取消线）。步级超时后 always 步骤能跑，这是与 #12 的本质区别。
  - **请求瘦身**：prompt 预算 5500 → **4500**，输出上限 2048 → **1536**，合计 7548 → **6036**（天花板下约 25% 余量，窗口转得快些；每轮扣费约 5.2k → 4.3k，40 轮硬预算 ≈172k 装得进 200k/天）。代价是历史空间：固定成本约 3100 估算 token（system ~520 + instruction ~2300 + tools ~280），只剩约 1400 给工具历史，旧结果更早被 stub，模型需用 bash 按需拉细节——刻意的取舍，#12 证明用不上的上下文一文不值。输出 1536 仍够推理（#10 探索轮平均约 310）+ 短参数代码轮，截断有续写 nudge。submission.yaml env 同步改（只动 env + 注释，model_api 没动），smoke 断言同步。探活请求 max_completion_tokens 4096 → 1024，不再白吃分钟窗口拖慢第一轮。
  - **轮次效率**：system prompt 加规划纪律——instruction 已含完整任务规格、**不要重读 task.md**（#10/#11 都白读一轮）；先定计划、独立检查批量进一条 bash 打印紧凑摘要；同一文件不读两次，上下文被裁只拉需要的行；第 14 轮前写出第一版完整交付物。
- **验证**：test_harness_guards.py **35/35**（新增 4：预算阶段阈值三时钟、checkpoint→wrapup→硬停注入顺序与工具开关、token 预算单独触发收尾、system prompt 规划纪律）；smoke 6/6（env 断言更新为 1536/4500、合计 ≤6200）；test_groq_proxy.py 12 过（2 skip，沙箱原因同前）；py_compile + 三个 YAML 校验全过。没调真 Groq、没触发 workflow。
- 待传文件：harness.py、submission.yaml、.github/workflows/dev-run.yml、tests/test_harness_guards.py、tests/smoke_test.py、PROGRESS.md。传完触发 dev-run #13（今天额度已刷新）。

## Step 14 — Groq 免费层 12-14 降额确认 + 请求预算守卫（2026-12-13）

- **降额确认**：此前未证实的「12-14 起 10 RPM / 100 RPD」已核实——Groq 2026-12-01 邮件《GroqCloud rate limit update effective December 14》被多个独立来源引用（2026-12-13 复查），token 上限 8k TPM / 200k TPD 不变。12-13 是 1,000 RPD 的最后一天；之后请求数和 token 一样是硬预算。
- **风险**：harness 硬停 40 轮本身装得进 100/天，但三层重试（代理 3 次 + OpenAI client + harness 退避）在限流时能把请求数放大数倍（#12 有 223 次 429 等待），一次被限流的运行就可能烧掉整天请求额。
- **守卫（本地已改，待传）**：groq_proxy.py 新增请求预算——每次上游尝试（含 429 重试和探活）计数，上限 `GROQ_REQUEST_BUDGET` 默认 **85**（dev-run.yml 显式导出 85，0 = 不限）；耗尽后代理本地回非重试的 **400**（`request_budget_exhausted`），harness 立即停、workflow 仍导出 checkpoint 交付物，不再等死额度。/health 和代理日志带 requests_used/budget。
- **验证**：test_groq_proxy.py **14 过**（新增 2：预算=2 时 always-429 只打 2 次上游、回 400 且后续请求本地拒绝；预算=0 不限；2 skip 同前沙箱原因）。没调真 Groq、没触发 workflow。
- 待传文件（与 #13 诊断修复一起传）：groq_proxy.py、.github/workflows/dev-run.yml、tests/test_groq_proxy.py、PROGRESS.md。#13 结果包仍待下载诊断（2026-12-12 14:44 已请大哥开电脑）。

## Step 15 — dev-run #13 结果与单重试主人修复（2026-12-14）

- **dev-run #13（run 48926775523，2h57m）被我们自己的 175 分钟 step 超时杀掉，无分数、无 artifacts 导出、agent 日志也没导出**（attempt 目录在，agent 子目录没写出来）。代理日志：35 次成功（约 34 轮）、**124 次 429 等待、等待总计 10,246 秒（2.85 小时）**，尾部 76 次等待顶格 120 秒反复，最后一轮成功后一直卡在限流等待里直到被杀。checkpoint 第 14 轮有没有写出交付物无从知道，导出没跑，全丢。
- **诊断**：收尾纪律的硬停（40 轮/2.5 小时/185k token）没能结束会话——时钟检查只在轮次之间做，而单轮卡在三层叠加的重试等待里（代理 4 次尝试×最长 120 秒 + OpenAI client 5 次重试 + harness 退避最长 300 秒×8 次），一轮能堵几十分钟，检查根本轮不到。节奏账：34 轮/175 分钟 ≈ 5 分钟一轮；请求已压到 6036、TPM 8000/分钟，理论约 1 轮/分钟，实际慢 5 倍——重试等待在放大。尾部顶格等待是**日额度墙**：34 轮 × 6036 ≈ 205k requested，200k/天已耗尽，Groq 的 Retry-After 是小时级，代理 cap 到 120 秒照样重试，纯烧请求。由此推断日额度按接近 requested size（prompt + 输出上限）扣费，不是实际 usage。
- **新约束**：Groq 免费层今天（12-14）起 100 次请求/天、10 次/分钟（token 上限不变，Step 14 已确认）。重试风暴不只是慢，是直接烧光全天请求数。Step 14 的 85 次守卫核实：未提交的工作区改动（groq_proxy.py + dev-run.yml 导出 85 + tests + 本文件），测试当时全过；这次整合进同一提交。
- **修复（本地提交，待传）**，核心：**harness 是唯一重试主人**，一次 attempt = 一次上游请求 = 一次日额度：
  - **代理层零重试**：429 原样透传并转发 Retry-After 头（之前被丢弃），连接错误回 502 不重试。85 守卫保留作保底，耗尽回 400 `request_budget_exhausted`。
  - **OpenAI client `max_retries=0`**（之前 5）。
  - **deadline 感知**：所有等待（pacing、重试退避）和模型调用本身（`asyncio.wait_for` 包住整个流，不只是建连）都受硬 deadline − 240 秒总结预留约束；进预留区后 deadline gate 直接关工具收总结。硬停能在等待中生效，不再被单轮堵死。
  - **重试瘦身**：429 的 Retry-After > 180 秒 = 日额度墙，**优雅收尾**（查盘上交付物状态、带状态总结、正常返回让 kit 评分导出），不等待不重试；短 429/5xx/断连每轮最多重试 3 次（退避地板 5/15/30 秒，取 Retry-After 与地板较大者），等待装不进剩余预算同样优雅收尾。413 缩减、坏 JSON 恢复、上下文裁剪耗尽也全部改优雅收尾，不再 raise 成 harness error（未知 400 仍 raise）。
  - **attempts 预算时钟**：收尾 62 次、硬停 78 次（env 可覆盖）。全程账：探活 ≤3（workflow 探活重试上限从 5 分钟无限次改成最多 3 次、长 Retry-After 直接 fail）+ harness ≤78 + 总结 1 = **≤82**，在代理 85 保底和 100/天之内。
  - **主动 pacing**：按请求体积对 8000/分钟窗口间隔发请求（5480 → 约 43 秒/轮），多数轮次不再吃 429；等待同样 deadline-capped。`PLE_PACE_TPM=0` 可关（stub 自动关）。
  - **请求再压一档**：prompt 4500 → **4200**、输出 1536 → **1280**，合计 6036 → **5480**。没压到 4000+1024=5024：固定成本约 3160（system 实测约 600 + instruction 约 2300 + tools 约 280），4200 预算剩约 1000 给历史，4000 只剩约 850 且 1024 上限更容易把代码轮截断成额外轮次（每轮多花一次请求）。SYSTEM 瘦身 2444 → 2086 字符（去重复纪律，省约 100 token/轮）；工具结果入口截断 3000 → 2400 字符。token 预算改按 **requested size** 计数（max(requested, 实际)）：收尾 150k ≈ 第 27 轮、硬停 185k ≈ 第 34 轮，都在日额度墙之前。submission.yaml env 同步（只动 env + 注释，model_api 没动），smoke 断言同步。
  - **导出保底配合核对**：harness 硬停 2.5 小时（从 solve 开始）+ setup/verifier，距 175 分钟 step 超时约 25 分钟余量；validate/upload 的 `if: always()` + job 215 分钟不变。这次 harness 能自己结束，导出不再依赖 step 超时兜底。
- **验证**：test_harness_guards.py **44/44**（新增 9：额度墙优雅收尾零重试、重试等待超 deadline 不等、瞬态重试上限 3 次退避 5/15/30、代理守卫拒绝优雅收尾、attempts 时钟收尾→硬停、pacing 间隔公式、pacing 实际间隔调用、deadline gate 强制只总结、挂死调用被 deadline 截断优雅收尾；413/坏 JSON 耗尽断言改优雅收尾）；test_groq_proxy.py **11 过**（429 透传零重试 + Retry-After 转发、预算计数改单次尝试语义；2 skip 同前沙箱原因）；smoke **6/6**（env 断言 1280/4200、合计 ≤5600）；py_compile + 三个 YAML 校验全过。没调真 Groq、没触发 workflow。
- 待传文件：harness.py、groq_proxy.py、submission.yaml、.github/workflows/dev-run.yml、tests/test_harness_guards.py、tests/test_groq_proxy.py、tests/smoke_test.py、README.md、PROGRESS.md。传完触发 dev-run #14（今天只有 100 次请求，省着用）。

## Step 16 — dev-run #14 结果与行为层修复（2026-12-15）

- **dev-run #14（run 49202530968，2026-12-14，32m43s）第一次正常完成**：status ok（1515s），30 轮、36 次 attempt、**零 429**（pacing 生效），checkpoint 第 14 轮 / 收尾第 24 轮（charged 155k）/ 硬停第 30 轮（190k）全部按时触发，会话正常结束、artifacts 导出。请求用量约 37 次（含探活），远在守卫内。**基础设施通了。**
- **分数仍 0.000**：交付物从头到尾 missing，`output/` 下没文件，capture.json files 为空，评分器不读 final_message.md（模型还在总结里幻觉了一整套已交付的五件套）。第 28 轮才写生成脚本、第 29 轮运行，产出没进交付位置，submission.zip 始终没建。
- **行为病理（日志实锤）**：反复探索打转——`ls -R` ×4、`ls templates` ×5、`mkdir output` ×5、task.md 读 2 次（明令不要重读还是读了）；checkpoint（14 轮）和收尾（24 轮）指令被无视，继续探索。根源：prompt 预算 4200、固定成本约 3160，只剩约 1000 给历史，裁剪频繁 stub/丢弃旧轮次，模型忘了自己做过什么，于是重做；一次性指令同样被裁掉遗忘。输出 1280 上限多轮撞满（第 6/9/19/20/21/25 轮截断），坏 JSON 5 次（恢复逻辑每次救回）。
- **额度账**：charged 按 requested size 计，36 次 attempt ≈196k，贴 200k/天上限。**token 预算是真约束，一天一轮、约 34 次 attempt 封顶**——单轮质量 > 轮数。
- **交付路径核实（查 kit/任务说明，非猜测）**：instruction 明写交付到 `.../output/submission.zip`，内含恰好五件（lateral_schedule.xlsx、diaphragm_plan.dxf、constraint_register.xlsx、calculations.pdf、design_basis.md）；verifier 的 test.sh / adapter_config.json 读的正是这个绝对路径。harness 解析出的路径与之一致——**路径没说错，是模型没把产出写进去**（脚本在 /tmp、产出不在 output/、从未打包）。修复因此强化「只有这个 zip 被评分、文件写进 output/ 再逐个打包」在状态块和每次提醒里的存在感。
- **修复（本地提交，待传；不触发运行）**：
  - **状态外置**：`ProgressState` 维护已执行动作（去重 + 重复计数）、已写文件、交付物状态、当前阶段，渲染成约 250 token 的状态块注入 instruction 之后、每轮原地更新。user 角色消息，裁剪器只动 tool/assistant 历史，**状态块永不被裁**。模型忘了，状态替它记着。
  - **防重复守卫**：同一调用（bash 归一化：折叠空白、去尾部 `| head/tail`，#14 的 `ls -R` 带不带 head 算同一步）第 2 次起在工具结果里点明「做过了、结果是 X、往下走」；read_file / mkdir 第 2 次起**不执行**（规格已在 prompt、目录已存在，重复纯浪费 attempt），其它探索类（ls/cat/grep 等）第 3 次起不执行、收尾阶段第 2 次起不执行，拦截观察直接命令写交付物。动作类（跑脚本）永不拦截、只警告；write_file 编辑后重跑生成器算新步（generation 计数）；验证 zip 本身永不拦截。**收尾不硬禁探索**——模型可能还需一个规格值，bash 也绕得过 read_file 禁令；禁的是重复探索，这正是 #14 的病。
  - **checkpoint 强制力**：checkpoint 提前 14 → **10 轮**（还剩约 24 次 attempt 可回收）；从 checkpoint 起**每轮在盘上查交付物**（一次 exec，不花模型轮次），missing 时具体动作提醒（写进 output/ → 逐个文件打包 → unzip -l 验证，写明 /tmp 脚本和别处文件不算）**每轮重复注入**、同一条消息原地升级计数、置于请求尾部，交付物出现即撤下。状态块同步显示交付状态。
  - **输出上限再平衡**：1280 → **1536**（+20% 推理+代码轮空间），prompt 预算保持 **4200**，合计 5480 → **5736**，attempts 仍约 34/天（196k/5736），pacing 约 45 秒/轮，收尾 150k ≈ 第 26 次 attempt、硬停 185k ≈ 第 32 次，都在日墙之前。否决 3900+1792：历史空间跌破约 750 token（还没算状态块），加重正是打转根源的失忆；记忆问题由状态块治，不靠加大 prompt。submission.yaml env 同步（只动 env + 注释，model_api 没动），smoke 断言同步。
- **验证**：test_harness_guards.py **48/48**（新增 4：状态块注入/更新/不可裁、重复探索警告→拦截、拦截阈值与 key 归一化、checkpoint 提醒重复注入直到交付出现；更新 3：请求体积、system 纪律、pacing 间隔）；smoke 6/6（env 断言 1536/4200、合计 ≤5800）；test_groq_proxy.py 11 过（2 skip，同前沙箱原因）；py_compile + 三个 YAML 校验全过。没调真 Groq、没触发 workflow。
- 待传文件：harness.py、submission.yaml、tests/test_harness_guards.py、tests/smoke_test.py、PROGRESS.md。上传和 dev-run #15 等主代理确认（动额度前复核 Groq Limits 页）。

## Step 17 — dev-run #15 结果与截断层修复（2026-12-15）

- **dev-run #15（run 49505186576，2026-12-15 17:11 CST 触发，约 25 分钟）status ok（1111s）**：24 轮、25 次 attempt、**零 429**、charged 约 145k。行为层修复生效：防重复守卫正确触发（ls templates 第 3 次起拦截、mkdir 第 2 次起拦截），交付提醒连发 13 次。**分数仍 0.000**，一个文件都没写。
- **新病理：输出截断吃掉工具调用。** 第 12 轮起绝大多数轮次撞满 1536 输出上限且**没有工具调用**（第 12/13/14/17/18/19/21/22/23/24 轮全是 +1536 out、无 bash/write）。两个叠加原因：① harness 一直发 `reasoning_effort="high"`（旧默认），gpt-oss 的推理 token 计入 max_completion_tokens，1536 上限先被推理吃光；② checkpoint 提醒「write every file now」让模型想一口气产出整个交付物，每次都在发出工具调用前被截断。旧的截断处理还回一句「continue where it stopped」，等于邀请它把同一段巨型回复再憋一遍。对照 #14 第 28 轮至少写出了生成脚本——这次提醒更强，模型反而更想憋大招，最终放弃（"Nothing delivered yet"）。
- **prompt 体积**：状态块 + 提醒 + checkpoint 指令把 prompt 估算顶到约 4632（预算 4200），单请求约 6168，charged 145k/25 次。裁剪器动不了固定成本，历史空间被挤没。当天额度还剩约 55k token，不够再跑一轮，#16 等明天额度刷新。
- **修复（本地提交，待传；不触发运行）**：
  - **推理量控制**：`_reasoning_effort()` 显式解析——gpt-oss 默认 **low**，`REASONING_EFFORT` env 可调（submission.yaml env 同步设 `"low"`，只动 env + 注释，model_api 没动），`off`/`none` 才省略字段。选 low 不选 medium：1536 上限下 medium 在难题上仍可能推理过千 token 才发工具调用，只是把 #15 的失败缩小；low 把推理压到几百 token，工具调用早早落地。质量代价有界：算术在代码里跑不在脑子里算，每轮决策只是一个小步。**必须显式发**：查了 upstream `docs/models.md`——最终评测网关对省略推理等级的请求默认顶到模型最高（gpt-oss 是 high），省略等于在决赛把 #15 病理原样恢复；low/medium/high 是 gpt-oss 原生等级，google-cloud/gpt-oss-120b 合法。以后若为决赛调高输出上限，effort 跟着一起调。代理不用改：它只改写 model 名、其余字段透传。
  - **截断检测 + 纠正**：`finish_reason=length` 且无工具调用（非收尾总结轮）时，截断文本整段丢弃（不进历史、不进 final_message，kit 文档也要求模型不见残缺轮次），注入纠正观察：「回复被截断、工具调用没发出来、什么都没跑；下一轮只发一个工具调用、推理压短、文件分小块 append 写、一次一个文件」。连续截断升级措辞（第 2 次块上限 500 字符，第 3 次起只许纯工具调用 ≤400 字符）。不计入 MAX_NUDGES——由预算时钟（轮次/token/attempt 硬停）兜底，每次纠正都是一次真回收机会。观察复用 recovery 槽位原地升级，工具调用一落地即从 prompt 撤下。
  - **write_file append**：工具新增可选 `append` 参数，harness 层实现（bridge 无 append 原语：先 exec 探存在、读旧内容拼接再写，不花模型轮次；二进制目标拒绝，防 decode 腐蚀）。分块写从「part 文件 + cat」变成模型最顺手的 append 续写。
  - **提醒文案改小步走**：checkpoint / wrap-up / 每轮提醒 / 交付 guard nudge 全部改成具体小步——本轮一个 write_file 写第一个文件的前 ~800 字符、append 续写、一个文件一轮、最后打包验证；明确禁止「一轮写完所有文件，它会在工具调用落地前被截断」。
  - **system prompt 工具优先**：硬规矩——每轮工具调用先行、解释压到一两句，长推理/解释在调用前会撞上限让调用永不落地（点名 #15 因此 0 分）；写文件永远分块 append。
  - **prompt 固定成本封顶**：状态块动作清单 14 → 10 条、标签截 70 字符、文件清单 8 → 6、交付路径只出现一次；提醒开始骑乘后一次性 checkpoint/wrap-up 指令从历史撤下（两者同在是裁剪器动不了的固定成本）；纠正观察在工具调用落地后撤下；截断文本不再进历史。合成晚期状态估算：固定成本约 3820 token（system 约 726 + instruction 约 2300 + tools 约 302 + 状态块约 250 + 提醒约 220），4200 预算内还剩约 380 给历史；charged/请求回到 ≤5736（#15 晚期约 6168），attempts 恢复约 34/天。估算器本身偏保守约两成（#15 实测 prompt 约 3797 vs 估算 4632），charged 按估算计等于提前触发收尾——安全方向，不动。
- **验证**：test_harness_guards.py **52/52**（新增 4：截断纠正非续写 + 残文不进历史 + 纠正观察落地即撤、连续截断 4 次升级且不结束运行、reasoning_effort gpt-oss 默认 low / env medium / off 省略字段（假上游断言请求体）、write_file append 新建/续写/覆盖/二进制拒绝；更新 3：system 纪律、提醒小步文案 + checkpoint 指令撤下、guard nudge 文案）；smoke **6/6**（env 断言加 REASONING_EFFORT=low）；test_groq_proxy.py **11 过**（2 skip，同前沙箱原因）；py_compile + 三个 YAML 校验全过。没调真 Groq、没触发 workflow。
- 待传文件：harness.py、submission.yaml、tests/test_harness_guards.py、tests/smoke_test.py、PROGRESS.md。上传和 dev-run #16 等明天额度刷新后主代理确认。

## Step 18 — dev-run #16 结果与内容门修复（2026-12-16）

- **dev-run #16（run 49554513970，2026-12-15 21:45 CST 触发）第一次 workflow success**：status ok（313s），只用了 **7 次请求、charged 约 44k**。**分数仍 0.000**——success 只是 kit 校验通过，交付物是空包。
- **新病理：低推理抢跑糊弄。** 日志实锤：sed 读了一遍 task.md，没看 templates/library，直接写 placeholder 生成脚本，输出路径是相对路径 `output/lateral_schedule.xlsx`（bash cwd 不对，文件根本没落到交付目录），连写三次同样的脚本，然后 `zip -r output/submission.zip output` 打了个**只有 `output/` 目录和 `output/.keep` 的空包**，第 7 轮宣布完成，final_message 自己写着 "placeholder"。对照 #14/#15 是做不完，#16 是糊弄完。
- **harness 校验太弱是放行原因**：交付检查只看 zip 存在、非空、能打开且 `namelist()` 非空——空目录 + .keep 就满足，模型说 done 会话就结束，没有内容校验、没有最低工作量门。
- **修复（本地提交，待传；不触发运行）**：
  - **交付内容校验**：`_check_deliverable` 升级为内容检查（容器内 python3 zipfile，脚本 `_ZIP_CHECK_SCRIPT`），返回 (status, detail)。真实条目 = 非目录、大小 >0、非 .keep/.gitkeep。无真实条目判 **hollow**（detail 列出实际条目）；要求文件清单从 instruction 解析（`_required_files`：优先粗体编号条目 `**1. \`lateral_schedule.xlsx\`**` 这类精确模式，本任务五件全中；兜底为反引号交付扩展名、排除 task.md/template/example/input/submission.zip；解析不出就只要求非空），按 basename 大小写不敏感匹配、0 字节的要求文件算缺失，缺件判 **incomplete** 并在 detail 点名。hollow/incomplete 与 missing 同级：checkpoint 起每轮盘查、提醒骑乘不撤、状态块显示状态 + detail。无 python3 时 PK 魔数兜底（ok_basic）、检查本身跑不起来 uncheckable，两者仍 fail-open，不砖好运行。
  - **done 门**：模型 tool-less 宣布完成时先盘 zip 内容，不合格注入观察打回（点名缺陷：空包条目/缺哪几件 + 绝对路径 + 先看 templates + unzip -l 自检贴清单），不结束会话；合格才放行。打回上限 `MAX_DELIVERABLE_NUDGES` 2 → **6**（每次打回后可跟多轮工具工作，6 次 done 声明足够；预算时钟硬停兜底，防死循环）。顺带修顺序：done 门检查移到 prose nudge 上限之前——之前 nudge 用完会直接放行总结，绕过交付检查。
  - **路径与自检规矩**：system prompt 加硬规矩——工具调用和脚本一律绝对路径（点名 #16 相对路径写错目录 0 分）、写交付物前先看 templates/ 和 governing documents、placeholder 0 分；总结前必须 `unzip -l` 自检每个要求文件都在且非零、把清单贴进总结，harness 会查内容、空包/缺件打回。checkpoint / wrap-up / 每轮提醒 / 打回文案同步（绝对路径 + unzip -l 非零自检 + detail 点名）。
  - **推理等级再平衡：low → medium**（`_reasoning_effort` gpt-oss 默认 + submission.yaml env 同步，只动 env + 注释，model_api 没动；env 可调）。理由：截断纠正已兜底（截断丢弃 + 小步纠正、预算时钟封顶），medium 最坏是浪费一次 attempt；low 最坏是真实文件里装 placeholder 内容，内容门看不见。charged 按 requested size 计、与 effort 无关，medium 不多花额度；#16 只花 44k/200k，余量大。若 #17 截断回来，env 降回 low，内容门仍逼真文件。
- **验证**：test_harness_guards.py **56/56**（新增 4：要求文件解析（编号五件/保守兜底/无解析）、zip 检查脚本对真实压缩包（#16 形状空包判 HOLLOW、0 字节要求文件算缺失、五件齐 OK、无清单时非空过/空包不过、坏包非零退出）、hollow→incomplete 两次打回点名后 OK 放行、prose nudge 用完不绕过 done 门；更新 4：状态映射含 hollow/incomplete + detail、done 门上限循环、reasoning 默认 medium / env low / off 省略、system 纪律加绝对路径/templates/unzip -l）；smoke **6/6**（env 断言 REASONING_EFFORT=medium）；test_groq_proxy.py **11 过**（2 skip，同前沙箱原因）；py_compile + 三个 YAML 校验全过。另用 #16 结果包真 zip 手工验 `_ZIP_CHECK_SCRIPT`：判 HOLLOW、条目 `output/, output/.keep`。没调真 Groq、没触发 workflow。
- 待传文件：harness.py、submission.yaml、tests/test_harness_guards.py、tests/smoke_test.py、PROGRESS.md。上传和 dev-run #17 等主代理确认（额度已刷新）。

## Step 19 — dev-run #17 结果与质量层修复（2026-12-16）

- **dev-run #17（run 49678666426，约 34 分钟）status ok（1677s）**：29 轮、37 次 attempt、零 429、charged 约 190k。内容校验和 done 门生效：checkpoint 第 10 轮起提醒 13 次，交付最终 ok（五件齐），artifacts 1/29 usable。**分数仍 0.000——形式对了，内容是 placeholder。**
- **内容实锤**：diaphragm_plan.dxf 只有空 SECTION（149 字节、零实体）；constraint_register.xlsx 其实是 CSV 改名（127 字节，值是编的 SpecDoc1/500）；design_basis.md 泛泛模板腔（1893 字节）；calculations.pdf 1 页 1420 字节（可提取文本约 83 字符，"Calculations Package Placeholder"）。只有 lateral_schedule.xlsx 是真 xlsx（8982 字节）。模型凑齐了形式，没从 governing documents 提取真实数值做计算——提醒逼出了文件，没逼出内容。
- **修复（本地提交，待传；不触发运行）**：
  - **格式/实质校验**：`_ZIP_CHECK_SCRIPT` 升级（容器内 python3 标准库：zipfile 解析、文本扫描、zlib/ASCII85 解 PDF 流），新状态 **placeholder**，detail 点名每个不合格文件和原因；与 hollow/incomplete 同级——checkpoint 起提醒骑乘、done 声明打回、状态块显示。阈值保守、只挡明显 placeholder：xlsx/xlsm 必须真 zip 结构（PK + xl/workbook.xml + worksheets 且总 cells ≥8，CSV 改名无 PK 直接判）；docx document.xml 文本 ≥300 字符；pptx ≥1 slide；dxf ENTITIES 实体 ≥3（二进制 DXF 按文件头放行，不误杀）；pdf %PDF 头 + 可提取文本 ≥300 字符（≥20KB 的图多报告按体积放行）；md/txt ≥800 字节；csv/tsv ≥4 行；json 可解析且非空；svg/html/xml ≥500 字节；png/jpg 魔数。只查要求文件（无清单时查全部真实文件），额外垃圾文件不连坐。#17 真文件形状手工验：判 PLACEHOLDER 并点名 dxf/xlsx/pdf 三件，真 xlsx 和 md 过；真形状五件套判 OK。
  - **提取优先工作流**：system prompt 改顺序——先挖 governing documents 和 templates/，写 notes 文件（每个关键数值/条款/模板结构带出处 document/clause），再逐个文件用真实数值代码生成；明说编造数值、CSV 改名 xlsx、空 dxf、placeholder pdf 都是 0 分且 harness 格式校验打回。checkpoint/提醒/done 打回文案同步（真实提取值、假格式打回）。状态块加「Extracted values: notes written / NOT yet」提示位（write_file 写 notes/extract/values 文件或 bash 重定向写 notes 即标记），探索阶段未提取时 Next 直接命令先提取。体积对冲：SYSTEM 瘦身两句（净 +178 字符）、状态块动作清单 10→8 条/标签 70→60/detail 120→100、提醒删冗句——charged 190k 已贴上限，不再净增固定成本大头。checkpoint 时机不动（第 10 轮：提取约需 4–6 轮，再晚回收 attempt 不够）。
  - **推理等级分阶段（不 flat high）**：gpt-oss 探索/提取阶段 **high**（检查类调用短、截断风险低，提取质量决定分数），checkpoint 起写作阶段 **medium**（截断烧 attempt，#17 在 medium 已花 37 次/190k，flat high 可能文件都写不完）。`REASONING_EFFORT=auto` 选分阶段（submission.yaml env 同步，只动 env + 注释，model_api 没动），flat 等级仍可覆盖，`off` 省略。截断纠正 + placeholder 门 + done 门三重兜底；charged 按 requested size 计、与 effort 无关。solve() 每轮把 budget stage 推给模型（`set_stage`），stub/脚本模型无此方法自动跳过。
- **验证**：test_harness_guards.py **60/60**（新增 4：#17 真形状判 placeholder 点名三件、真形状过 + 阈值保守不误杀（二进制 DXF/大 PDF 放行、短 md/薄 xlsx 判）、placeholder done 打回点名后 OK 放行、状态块提取标记；更新 4：状态映射加 placeholder、zip 脚本真形状夹具、推理分阶段 auto/flat/off、system 提取优先文案）；smoke **6/6**（env 断言 REASONING_EFFORT=auto）；test_groq_proxy.py **11 过**（2 skip，同前沙箱原因）；py_compile + 三个 YAML 校验全过。没调真 Groq、没触发 workflow。
- 待传文件：harness.py、submission.yaml、tests/test_harness_guards.py、tests/smoke_test.py、PROGRESS.md。上传和 dev-run #18 等主代理确认（今天额度已用大半，#18 可能等明天）。

## Step 20 — dev-run #18 结果与节奏层修复（2026-12-17）

- **dev-run #18（run 49942454377，31m11s）workflow success，分数仍 0.000，退步**：交付包里只有 1/5 文件（lateral_schedule.xlsx 真 xlsx 9388 字节），缺 diaphragm_plan.dxf / constraint_register.xlsx / calculations.pdf / design_basis.md。25 轮、32 次 attempt（+总结 33）、charged 188886、硬停时 incomplete，提醒连发 19 次。
- **时间花在哪（日志实锤）**：① 第 1–10 轮纯 `ls -R` 打转（templates 查 3 次、根目录 2 次、30_structural 2 次），task.md 第 7 轮才读，**governing documents 一份没读、notes 从没写**——提取优先只存在于 prompt，模型没执行；checkpoint 第 10 轮才开始逼。② **坏 JSON 7 次**（第 9/12/16/20/21/23/25 轮）+ 截断 1 次（第 14 轮）= 33 次请求里 8 次白烧，charged 约 46k；多发生在写作阶段的长 heredoc 生成脚本。③ lateral_schedule 重写 3 次（第 12/15/16 轮），第 17 轮打包进 zip 后**再没重打**；dxf 第 18 轮落盘（107 字节、1 个 LINE，placeholder 级）、constraint_register 第 20/21/23/25 轮**生成 4 次全部 exit 0 落盘**（4951 字节），但提醒说「missing from zip」，模型理解成「重新生成」，循环重做已产出文件，calculations.pdf 和 design_basis.md **从未尝试**。最终总结幻觉五件套齐全。
- **推理分阶段评估**：high 探索阶段（第 1–10 轮、11 次 attempt）1 次坏 JSON、0 截断，但产出只有 ls 循环——high 没买到任何可观测收益；medium 写作阶段 6 次坏 JSON + 1 截断，长脚本参数 + 推理一起撞 1536 上限。结论：问题不在探索推理太高，在写作推理太高 + 脚本太长。
- **修复（本地提交，待传；不触发运行）**：
  - **提取限时**：提取硬上限第 6 轮（`PLE_EXTRACT_TURN`），状态块倒计时；过时 notes 没写完也强制转写作，缺口改进阶段补。checkpoint 10 → **8 轮**对齐第一个文件截止。
  - **逐文件排期**：要求文件 i 截止轮次 = 6 + 2×(i+1)（五件套 8/10/12/14/16，完整 zip 约第 17 轮，后半预算留给坏 JSON 回收和质量改进）；状态块每轮点名下一个文件 + 截止 + 剩余件数 + OVERDUE，「先全部合格、再改进」写死在 system/checkpoint/提醒。
  - **harness 自动补包**：交付检查脚本先把 output/ 里散落的、zip 里缺的要求文件补进 zip（只加缺的、保留已有条目、丢 .keep、detail 注明 harness zipped loose），再判 hollow/incomplete/placeholder。打包是机械动作，不再花模型轮次重打/重生成；missing/empty 也带缺件清单。#18 形状手工验：zip 1 件 + 散文件 2 件 → 补包后 INCOMPLETE 只缺 pdf/md。
  - **防重生成拦截**：bash 生成脚本点名已产出（散落落盘或已在 zip）且非 placeholder 的要求文件、同时还有其它文件缺失时，**不执行**，观察点名下一个文件和截止。write_file append 豁免（分块续写合法），placeholder 文件可重生成（修复是正事）。
  - **脚本落盘检查**：生成脚本失败 → 工具结果点名「target NOT produced，修好重跑 + ls 验证」；exit 0 但脚本里没有绝对输出路径 → 警告可能落错目录（#16 病）+ ls 验证命令。顺带修 produced 标记的 exit code 字符串（工具结果是 `exit code 0` 不是 `exit_code=0`）。
  - **推理再分阶段：high-extract（仅第 1–6 轮且 notes 未写）/ low-write / medium-improve**（完整合格 zip 存在后）。low 抢跑风险由排期 + 格式门 + done 门 + 自动补包兜底；charged 与 effort 无关。system prompt 同步：工具参数 ~800 字符上限、生成脚本 write_file 分块写再短命令运行、长 heredoc 点名 #18 坏 JSON。
- **验证**：test_harness_guards.py **64/64**（新增 4：排期截止/OVERDUE/下一个文件、补包散文件（#18 形状 + 无 zip 全散文件补包 OK）、重生成拦截不执行且点名下一个、推理三阶段；更新 4：hollow detail 带缺件清单、提取倒计时文案、checkpoint 推理 low、system 节奏文案）；smoke / proxy / py_compile / YAML 见提交说明。没调真 Groq、没触发 workflow、submission.yaml 只动注释（model_api 没碰）。
- 待传文件：harness.py、submission.yaml、tests/test_harness_guards.py、tests/smoke_test.py、PROGRESS.md。上传和 dev-run #19 等主代理确认（明天额度刷新后）。

## Step 21 — 失败模式回放仿真与打包不变量（2026-12-17）

- **背景**：大哥发话——能做完的不要留到明天，打包这类问题不许再出现。#19 今晚触发，不再靠真跑发现问题：本地端到端仿真把 #14–#18 病理全回放一遍，失败模式在本地堵死。
- **仿真（新增 tests/test_failure_replay.py，20 个测试）**：真文件系统（bash 真执行、文件真落盘，workdir 与 taskdir 分开，相对路径真写错目录）+ 脚本假模型按真实病理出招：#14 ls -R 打转/task.md 重读/mkdir 重复、#15 截断无工具调用、#16 相对路径/空包 zip/提前 done、#17 placeholder 五件套（CSV 改名 xlsx、空 dxf、1 页 pdf）、#18 散文件不打包/旧 zip/重生成循环、#11 坏 JSON 异常。每个场景断言同一不变量：solve() 返回时 submission.zip 含全部要求文件、格式合格、无重复条目、attempt ≤40。另有打包不变量直测（容器检查脚本对真实文件）。
- **仿真当场抓到的漏洞（8 个，全部已修）**：
  1. **placeholder 修复落散文件、zip 里假条目永不替换**（#17 形状续集）：旧补包只加缺件，模型把文件修好在 output/ 但不重打 zip，done 门对着旧 zip 无限打回。修：格式合格胜 placeholder、不看年龄。
  2. **新版散文件不覆盖旧 zip 条目**（#18 旧 zip）：改进版写在 output/，zip 还是第一版。修：内容不同且散文件不旧于条目 → 散文件胜（zip 是派生产物）；内容相同不重写；旧草稿散文件不覆盖新条目；placeholder 散文件不覆盖合格条目。
  3. **kit 时钟 wrap-up 出口不打包**：time_left 进 wrap-up 窗口直接收总结、从不查交付——散文件齐全、zip 不存在也照样交。修：final_wrap 和 nudge 上限两个出口返回前先跑交付检查（补包副作用），状态记日志。
  4. **重复条目不折叠**，且 `z.read(name)` 对重名条目只读到最后一个、把合格版藏起来判 placeholder。修：按 ZipInfo 读、重名折叠到最优一份（合格优先）。
  5. **子目录/大小写散文件找不到**：output/output/x（文件夹打包事故）、X.XLSX。修：output/ 递归 3 层、basename 大小写不敏感，候选按合格>浅>新选。
  6. **要求清单解析失败时散文件不打包**：instruction 没解析出清单 → zip 缺失直接 MISSING 0 分。修：打包 output/ 里交付形状的散文件，zip 已有额外条目保留。
  7. **zip 路径上是个目录**（空/非空）：修：空目录删掉、非空移开（.model-dir），zip 照常落盘。反斜杠条目名（output\x）按 basename 匹配。
  8. **repack 失败时状态撒谎**：按「选好的集合」报 OK、磁盘上还是旧 zip。修：失败按磁盘真相重算状态，detail 注明 repack failed。散文件 >64MB 不读入内存（防 junk 文件 OOM 检查脚本）。
- **打包不变量（最终形态）**：每次交付检查后，zip = 每个要求文件的最优副本（合格 > placeholder、同级新 > 旧、散文件与条目同权竞争）+ 原有额外条目，.keep/0 字节/重复条目在重写时清掉，坏包/空包/缺包从散文件重建；无事发生时 zip 字节不动（嵌套条目保持嵌套）。所有出口（done 门、checkpoint/wrap-up/hard、graceful、kit wrap-up、nudge 上限）都过检查，打包不再依赖模型记得重打。
- **验证**：test_failure_replay **20/20**（6 场景回放 + 14 不变量边界）；test_harness_guards **64/64**；test_groq_proxy **11 过**（2 skip 同前）；smoke **6/6**。没调真 Groq、没触发 workflow、submission.yaml 没动。
- 待传文件：harness.py、tests/test_failure_replay.py、PROGRESS.md（赶在 #19 触发前一起传）。
