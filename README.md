<div align="center">

# 闲小宝 · 智能二手交易平台（后端）

**一个把 AI 导购、混合检索与人工审批闭环落到实处的 FastAPI 后端。**

FastAPI · SQLAlchemy 2.0 async · PostgreSQL/pgvector · Redis · LangGraph（可选）· SSE

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.109%2B-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![SQLAlchemy](https://img.shields.io/badge/SQLAlchemy-2.0%20async-D71F00?logo=sqlalchemy&logoColor=white)](https://docs.sqlalchemy.org/en/20/orm/extensions/asyncio.html)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-pgvector-4169E1?logo=postgresql&logoColor=white)](https://github.com/pgvector/pgvector)
[![Tests](https://img.shields.io/badge/tests-334%20passed%20%2F%204%20skipped-4C1?logo=pytest&logoColor=white)](tests/)
[![Bandit](https://img.shields.io/badge/bandit-0%20medium%2Fhigh-2E8B57)](.github/workflows/ci.yml)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

[功能](#功能) · [架构](#架构速览) · [快速开始](#快速开始) · [质量与安全](#质量与安全) · [API](#api-一览) · [已知限制](#已知限制)

</div>

---

## 关于这个项目

「闲小宝」是一个个人实践项目：把二手交易里常见的**发布 / 检索 / 收藏 / 下单**流程，和
**AI 导购 + 高风险订单人工审批**串成一个完整闭环。本仓库是它的后端，配套前端仓库为
[**N1rvana-git/secondhand-ai-marketplace**](https://github.com/N1rvana-git/secondhand-ai-marketplace)。

我尽量用接近生产环境的方式要求它——异步全链路、原子库存扣减、幂等键、SSE 断线续传、
服务端 Token 吊销、审批事务栅栏、迁移可上可下、CI 安全扫描——但它本质上仍是学习过程中的作品，
**尚未在真实生产环境长期运行**，也存在下面[已知限制](#已知限制)中列出的不足。
把它开源出来，主要是记录过程、接受指正，也希望能给同样在学 FastAPI + React 的朋友一点参考。

> 接口与文档以中文为主；代码注释中英混排。

---

## 当前状态

| 项目 | 实测结果 |
| --- | --- |
| 测试 | **334 passed / 4 skipped**（collected 338） |
| 行覆盖率 | **84.88%**（CI 门禁 ≥ 80%） |
| 静态检查 | ruff lint / ruff format / mypy 全部通过 |
| 安全扫描 | `bandit -r src/app -ll`：**0** 中高危（4 条 LOW 为误报/刻意实现）；三份锁定运行时导出均无带修复版本的 pip-audit advisory，无修复项仅告警并见[依赖与锁定](#1-安装依赖) |
| 数据库迁移 | SQLite 上 `upgrade head` / `downgrade base` 双向通过；PostgreSQL 在 CI 中验证 |
| CI | 质量、迁移、锁文件同步、安全扫描、PostgreSQL + Redis 集成、镜像构建六个 job（见 [.github/workflows/ci.yml](.github/workflows/ci.yml)） |

> 数字为本机（Windows + Python 3.11）实测，随提交可能变化；以 CI 输出为准。

---

## 功能

### Agent 智能层

| 能力 | 实现位置 / 说明 |
| --- | --- |
| 意图分流 | [intent.py](src/app/modules/chat/intent.py)：规则化识别 `chitchat / policy_qa / shopping_search / order_action`，按意图裁剪工具集，规则咨询不会挂 `create_order` |
| 混合检索 | [items/repository.py](src/app/modules/items/repository.py) + [hybrid_rrf.py](src/app/shared/hybrid_rrf.py)：pgvector 语义 Top-K 与关键词/结构化 Top-K 用 RRF（k=60）融合，结果标注 `semantic / lexical / hybrid` |
| 查询改写 | `search_items` 支持 `query / keyword / category / min_price / max_price / sort_by`，把口语拆成结构化条件 |
| 自愈反思 | 空结果/参数错误注入 `reflection_hint`（放宽价格、上位词、修正字段），最多重试 1 次 |
| 短期记忆 | 早期消息压缩为 `BuyerMemory`，写入 System Prompt 的固定槽位，保持前缀稳定 |
| 双运行时 | Native 工具循环 + 可选 LangGraph 状态机；两者共用同一套 SSE 契约、工具与 HITL 审批表 |
| 人工审批 | 高额订单挂起；审批通过后由审批服务在**一个事务内**完成下单与状态收口，避免重复扣库存 |
| 离线评测 | [eval_harness.py](src/app/modules/chat/eval_harness.py) 仅做离线确定性前置检查（`scope: offline_deterministic_prechecks_only`）；不调用 LLM、不访问数据库、不验证线上提示词注入拦截、真实 HITL 执行或订单幂等，PASS 不是安全审计结论；提供 Golden Cases、检查指标与 CLI 供本地复跑 |

### 交易与平台后端

- 注册、登录、JWT 认证、角色管理；登出可在服务端**立即吊销**全部历史 token；
- 商品发布、查询、更新、删除、标签、收藏；
- 原子库存扣减（`UPDATE ... WHERE inventory >= qty`），订单保留价格快照；
- 订单幂等键：重复请求返回已有订单，不重复扣库存；
- 图片上传、图片分析与以图搜图（视觉模型可选，未启用时优雅降级）；
- 飞书 Webhook、账号绑定、事件去重与消息通知；
- 健康检查、结构化日志、请求追踪、限流、优雅停机。

### 工程化与安全

- **架构边界**：service 层不依赖 FastAPI，HTTP 层只做参数校验与 SSE 包装；
- **异步全链路**：SQLAlchemy 2.0 async、httpx、redis asyncio，工具内部不阻塞事件循环；
- **SSE 可靠性**：事件缓冲、`Last-Event-ID` 续传、心跳、断线策略、每线程锁与 watchdog；
- **任务队列**：Redis Streams + 消费组 + 重试，API 与 worker 分离；
- **安全实践**：
  - 请求体分级限制（JSON 1 MiB，图片上传按 `MAX_UPLOAD_BYTES` 单独放行）；
  - 上传文件按扩展名 + magic bytes 校验（含 WebP 的 `RIFF....WEBP` 完整头），只读一次流；
  - 公开用户资料只返回 `id / username / created_at`，不泄露邮箱与角色；
  - token 携带 `tv`（会话代数）与 `orig_iat`（首次登录时间），支持服务端吊销与绝对会话上限；
  - 审批执行使用 CAS 栅栏：对账器抢先收口时回滚库存与订单，避免双花；
  - 列表/分页/标签查询均有显式上限；
  - SSE `error` 帧携带 `trace_id`，与响应头 `X-Trace-ID` 一致，便于前后端排障。

---

## 架构速览

```text
HTTP / SSE
   │
   ├─ middleware: trace id → access log → security headers → body-size limit → CORS
   │
   ├─ api/           健康检查、路由总装
   ├─ core/          配置、数据库、Redis、安全、中间件、任务队列、异常映射
   └─ modules/
        ├─ auth/     登录、刷新、登出（服务端吊销）
        ├─ users/    用户、角色、公开资料投影
        ├─ items/    商品、库存、标签、收藏、上传、混合检索
        ├─ orders/   下单、库存扣减、价格快照
        └─ chat/     Agent 运行时、意图、反思、记忆、SSE、HITL 审批、评测
             └─ approvals: pending → executing → approved / failed（CAS 栅栏）
```

Agent 工作流：

```text
用户消息
   │
   ├─► 历史压缩 ──► BuyerMemory（预算 / 类目 / 地址 / 拒绝商品）
   ├─► 意图分类 ──► 工具白名单
   ├─► 主模型循环
   │      ├─► search_items ──► 语义 Top-K ┐
   │      │                    关键词 Top-K ┴─► RRF 融合 ──► match_reason
   │      ├─► search_platform_policy ──► 规则检索
   │      └─► create_order ──► 金额 >= 阈值 ──► HITL 挂起 ──► /resume 审批后执行一次
   └─► 空结果/参数错误 ──► reflection_hint ──► 模型自主重试（最多 1 次）
```

SSE 会先发送 `intent`，再发送 `token / tool_start / tool_end / interrupt_required / done`；
异常时发送带 `trace_id` 的 `error` 帧。

---

## 技术栈

| 分类 | 选型 | 说明 |
| --- | --- | --- |
| 语言/框架 | Python 3.11+、FastAPI、Pydantic 2 | 应用工厂 + 生命周期管理，配置启动即校验 |
| 数据层 | SQLAlchemy 2.0（async）、Alembic | SQLite 本地，PostgreSQL + pgvector 完整环境 |
| 缓存/队列 | Redis（可选） | 限流、幂等、SSE 缓冲、任务队列；不可用时降级 |
| AI | OpenAI 兼容 LLM 网关、智谱 `embedding-2` | 无 key 时对话/语义检索自动降级 |
| Agent | Native 工具循环、LangGraph（可选） | 共用同一套 SSE / 工具 / 审批契约 |
| 质量 | pytest、Ruff、Mypy、Bandit、pip-audit、Locust | 覆盖率与安全门禁在 CI 中强制执行 |

---

## 快速开始

### 1. 安装依赖

```bash
python -m venv .venv

# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

pip install --require-hashes -r requirements-dev.lock.txt
```

`requirements-dev.lock.txt` 由 `uv.lock` 生成，包含基础依赖 + `dev` + `langgraph`
（本地开发和 CI 使用；不含 AI/torch）。可选 AI 能力使用由同一份锁导出的
`pip install --require-hashes -r requirements-ai.lock.txt`；Docker 镜像实际安装由
`uv.lock` 导出的 `requirements.lock.txt` / `requirements-ai.lock.txt` /
`requirements-langgraph.lock.txt`。

`requirements.txt`、`requirements-dev.txt`、`requirements-ai.txt`、
`requirements-langgraph.txt` 等不带 `.lock.` 的范围清单继续保留为人类升级输入与兼容开发入口
（`pip install -r requirements-dev.txt` 仍可用，但会按版本范围重新解析，不是可复现安装）。
CI 和本地可复现安装应使用锁定导出并启用 `--require-hashes`；范围和锁定导出都不是永久安全保证。

依赖升级流程（不要手改导出里的版本或 hash）：

```bash
# 1. 先修改 pyproject.toml 的依赖/extras，并同步对应范围清单
# 2. 用仓库兼容的 uv 0.13.8 更新并检查锁
uv lock
uv lock --check
# 3. 重新生成四份导出，再只读校验
python scripts/export_locks.py --write
python scripts/export_locks.py --check
# 4. 运行测试与静态检查；CI 的 lockfiles job 会重复执行 uv lock --check 与 export --check
```

Windows 下可用 `.\.venv\Scripts\uv.exe lock` / `.\.venv\Scripts\python.exe`。脚本用真实 uv
从 `uv.lock` 统一导出基础、`ai`、`langgraph`、`dev + langgraph` 四份清单；
`--check` 是默认模式，忽略 uv 自动生成的开头命令注释，其余正文有任何漂移即返回非零且不写文件。

> **当前依赖安全状态（2026-12-26 实测，不是永久结论）：** 可选 LangGraph 栈已锁到互相兼容的稳定修复系列：
> `langgraph==1.2.25`、`langchain-core==1.4.9`、`langchain-openai==1.1.16`、
> `langgraph-checkpoint==4.4.2`、`langgraph-checkpoint-postgres==3.1.3`、`langgraph-sdk==0.4.17`；
> `psycopg==3.3.9` / `psycopg-pool==3.3.3` 保持。三份锁定运行时导出均无带 `fix_versions` 的可操作项：
> 基础导出无已知漏洞；AI 仅 `pillow==13.0.0` 的 `CVE-2026-137940` 无修复；
> LangGraph 仅 `orjson==3.13.0` 的 `PYSEC-2026-4403/4404/4405/4406` 无修复。无修复项继续只告警并保留报告，
> 现有门禁、忽略列表与审计对象均未放宽（见[质量与安全](#质量与安全)）。

### 2. 配置环境变量

```bash
cp .env.example .env      # Windows: Copy-Item .env.example .env
```

至少设置一个随机 `SECRET_KEY`：

```bash
python -c "import secrets; print(secrets.token_urlsafe(48))"
```

常用配置：

```env
ENVIRONMENT=development
DATABASE_URL=sqlite+aiosqlite:///./test.db
VISION_ENABLED=false
AGENT_APPROVAL_THRESHOLD=1000
AGENT_MEMORY_ENABLED=true
```

AI 能力（可选）：

```env
CHAT_API_KEY=sk-...
CHAT_BASE_URL=https://api.deepseek.com
CHAT_MODEL=deepseek-flash

# 语义检索需要单独的 embedding key（DeepSeek / GLM 网关没有 embedding 接口）
ZHIPUAI_API_KEY=...
EMBEDDING_ENABLED=true
```

没有 LLM key 时，非 AI 接口与全部测试仍可运行；没有 embedding key 时设置
`EMBEDDING_ENABLED=false`，检索自动退化为关键词匹配。请勿提交 `.env` 或真实密钥。

### 3. 迁移并启动

```bash
alembic upgrade head
uvicorn src.main:app --reload
```

- API 文档：<http://127.0.0.1:8000/docs>
- 存活检查：<http://127.0.0.1:8000/health/live>
- 就绪检查：<http://127.0.0.1:8000/health/ready>

### 4. 启动配套前端

```bash
git clone https://github.com/N1rvana-git/secondhand-ai-marketplace.git
cd secondhand-ai-marketplace
npm install
cp .env.example .env     # VITE_API_BASE_URL=http://localhost:8000
npm run dev
```

前端默认运行在 <http://localhost:5173>。

### 5. Docker Compose（可选）

```bash
docker compose up -d --build
docker compose logs -f web worker
```

Compose 包含 PostgreSQL、Redis、迁移服务、API 与 worker。生产环境请自行管理数据库、密钥与外部 API 配置。

---

## 质量与安全

```bash
pytest                       # 334 passed / 4 skipped（本机；默认不接外部 PG/Redis，uv 在 PATH）
pytest --cov                 # 覆盖率门禁 80%
ruff check src/app tests
ruff format --check src/app tests
mypy
bandit -r src/app -ll
```

本机实测：

```text
334 passed, 4 skipped
TOTAL coverage: 84.88% (Required 80.0% reached)
ruff check: All checks passed!
ruff format --check: 130 files already formatted
mypy: Success: no issues found in 82 source files
bandit -ll: No issues identified (Medium 0 / High 0)
```

CI 中的六个 job：

| Job | 内容 |
| --- | --- |
| quality | ruff lint / format、mypy、pytest + 覆盖率 80% |
| migrations | SQLite 上 `upgrade head` + `downgrade base` |
| lockfiles | 固定 `uv==0.13.8`，执行 `uv lock --check` 与 `python scripts/export_locks.py --check`，不跑产品测试 |
| security | `bandit -r src/app -ll` + 分别对基础、AI、LangGraph 三份**锁定运行时导出**执行 `pip-audit --require-hashes`；可操作项失败，无修复项只告警留报告 |
| integration-postgres | `pgvector/pgvector:pg16` + `redis:7-alpine`，`alembic upgrade head` 后运行 `test_langgraph_pg.py`（真实 PG checkpointer）、`test_approval_key_pg.py`（真实 PostgreSQL）与 `test_task_worker_redis.py`（专用真实 Redis DB）；`tests/chaos/`、`tests/security/` 及其余默认 app 夹具仍由 conftest 固定为内存 SQLite / 无 Redis 降级 |
| image | 仅 push 时运行；必须在 quality / migrations / security / integration-postgres / lockfiles 五个前置 job 全部成功后，才构建并推送 GHCR 镜像 |

PR 应运行 quality、migrations、security、integration-postgres、lockfiles；`image` 在 PR 阶段仍按原语义跳过，只在 push 且五个前置 job 全部成功后运行。镜像输入来自锁定运行时导出，范围文件不作为 CI 安装或审计目标。

**LangGraph 主版本升级与依赖安全状态（2026-12-26 实测，不是永久结论）：** Phase 7 将旧 0.3
栈升级到互相兼容的稳定修复系列：`langgraph==1.2.25`、`langchain-core==1.4.9`、
`langchain-openai==1.1.16`、`langgraph-checkpoint==4.4.2`、
`langgraph-checkpoint-postgres==3.1.3`、`langgraph-sdk==0.4.17`（新增传递依赖
`langchain-protocol==0.0.22`、`meteorjson==3.13.0`；旧六个包的 12 条可操作 advisory 已不再命中）。
`requirements.lock.txt` 与 `requirements-ai.lock.txt` 正文未变，`requirements-langgraph.lock.txt`
与 `requirements-dev.lock.txt` 已从新 `uv.lock` 重新导出。三份运行时锁的 pip-audit 原始退出码仍为
`base=0 / AI=1 / LangGraph=1`，后两者仅因无修复项；按未修改的 CI 门禁口径，带 `fix_versions` 的
actionable 记录为 **0**，仅余下列 warning，原始 JSON 与门禁结论在本地 Phase 7 证据中：

- AI：`pillow==13.0.0`，`CVE-2026-137940`（无修复版本）；
- LangGraph：`orjson==3.13.0`，`PYSEC-2026-4403`、`PYSEC-2026-4404`、`PYSEC-2026-4405`、`PYSEC-2026-4406`（无修复版本）。

可操作项清零只代表本次查询时点，不是“永远无漏洞”的保证。本次升级未调用真实 LLM API；升级后的
`ChatOpenAI` 仅在离线环境验证了构造、配置保留与工具绑定。checkpointer 经隔离 PostgreSQL 16
实测：双方迁移列表均为 v0–v9，旧锁进程写入的带消息 pending interrupt 可由新锁进程读取并 resume；
上线前仍应备份并用真实历史 checkpoint 灰度，未声称穷尽所有旧数据形状。

仓库还附带 [.github/PULL_REQUEST_TEMPLATE.md](.github/PULL_REQUEST_TEMPLATE.md)，按 Tier 1/2/3 标注风险等级，
要求并发幂等、IDOR/PII、迁移回滚与测试反作弊（`git diff -- tests/`）逐项确认。

---

## API 一览

```text
POST /token                       登录
POST /auth/refresh                刷新 token（受绝对会话上限约束）
POST /auth/logout                 服务端吊销全部历史 token
GET  /auth/me                     当前用户
GET  /users/me                    当前用户资料
GET  /users/{user_id}             公开资料（仅 id / username / created_at）
POST /users/register              注册

GET  /items                       商品列表
POST /items                       发布商品
POST /items/{id}/buy              下单（幂等）
POST /items/upload-image          上传图片
POST /items/analyze-upload        上传并分析标签
POST /items/search-by-text        文本/混合检索
POST /items/search-by-image       以图搜图
GET  /items/tags                  标签列表
POST /items/tags                  创建标签（限流）

POST /items/ai/agent/stream       Agent SSE 对话
GET  /items/ai/history            历史消息（分页）
POST /items/ai/threads/{id}/resume  审批通过/拒绝
GET  /items/ai/approvals          待审批列表
POST /feishu/webhook              飞书回调

GET  /health/live                 存活
GET  /health/ready                就绪
```

请求/响应结构以 `/docs` 的 OpenAPI 文档为准。

---

## 项目结构

```text
.
├── src/
│   ├── app/
│   │   ├── api/              # 路由总装与健康检查
│   │   ├── core/             # 配置、数据库、Redis、安全、中间件
│   │   ├── modules/
│   │   │   ├── auth/         # 登录、刷新、登出
│   │   │   ├── users/        # 用户、角色、公开资料
│   │   │   ├── items/        # 商品、库存、标签、上传、检索
│   │   │   ├── orders/       # 下单、库存扣减
│   │   │   ├── chat/         # Agent 运行时、SSE、HITL 审批、评测
│   │   │   └── feishu/       # 飞书机器人
│   │   ├── shared/           # 依赖、embedding、RRF 融合
│   │   └── main.py           # 应用工厂与生命周期
│   ├── main.py               # 兼容入口
│   └── worker.py             # 任务 worker 入口
├── alembic/                  # 数据库迁移
├── tests/
│   ├── unit/                 # 单元测试
│   ├── integration/          # 集成测试（HTTP + 真实 SQLite/PG）
│   ├── chaos/                # 并发与故障注入
│   └── security/             # 敌对安全与边界用例
├── scripts/                  # 开发、压测、评测辅助脚本
├── .github/                  # CI 工作流与 PR 模板
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
└── uv.lock
```

> 架构说明、运行手册与历次迭代报告保存在本地 `docs/` 目录，属于工作文档，不随仓库发布。

---

## 已知限制

- 这是个人项目，未经过真实业务流量与安全审计；不要直接用于生产交易；
- AI 能力依赖外部 LLM / embedding 服务，结果具有不确定性，工具调用做了白名单与校验但不保证零幻觉；
- Redis 是单点可选依赖，进程内降级只适用于单副本场景；
- 本地测试以 SQLite 为主，PostgreSQL 的并发与 pgvector 行为在 CI 的临时服务容器中验证，二者仍有差异；
- 视觉模型（Chinese-CLIP）是否启用由 `VISION_ENABLED` 配置开关控制（`Settings` 当前默认 `True`，`.env.example` 同值；Docker Compose 默认不覆盖该值）；是否可用还取决于可选的 `torch` / `transformers` 依赖及模型加载与运行时可用性。未安装可选 AI 依赖或模型不可用时相关能力不可用并优雅降级（Compose 默认 `INSTALL_AI=0`，基础镜像不预装这些依赖），首次加载需要联网下载权重；
- 未实现支付、退款、发票、多租户隔离与数据合规能力。

---

## Roadmap

- [ ] 为 SSE / 工具调用补充端到端契约测试（前端 Playwright 已覆盖部分场景）
- [ ] 用 PostgreSQL 跑通完整测试矩阵，减少 SQLite 与线上差异
- [ ] 为 Agent 评测补充更多 Golden Cases 与回归基线
- [ ] 可观测性：补充 OpenTelemetry trace 与关键路径指标
- [ ] 依赖收敛与可选 extras 的供应链审计

---

## 贡献

这是一个个人项目，非常欢迎 Issue 与 Pull Request，尤其是 bug 报告、并发正确性与可访问性建议。
维护精力有限，回复可能不够及时，请见谅。

提交前建议至少跑通：

```bash
ruff check src/app tests
ruff format --check src/app tests
mypy
pytest
```

数据库结构变更请通过 Alembic migration 提交；涉及鉴权、订单、审批、中间件或迁移的改动，
请按 [.github/PULL_REQUEST_TEMPLATE.md](.github/PULL_REQUEST_TEMPLATE.md) 标注风险等级。

---

## License

本项目使用 [MIT License](LICENSE) 开源。

## 致谢

- [FastAPI](https://fastapi.tiangolo.com/)、[SQLAlchemy](https://www.sqlalchemy.org/)、[Pydantic](https://docs.pydantic.dev/)
- [pgvector](https://github.com/pgvector/pgvector)、[Redis](https://redis.io/)、[LangGraph](https://github.com/langchain-ai/langgraph)
- 前端与交互体验来自 [N1rvana-git/secondhand-ai-marketplace](https://github.com/N1rvana-git/secondhand-ai-marketplace)
- 项目结构与工程约定参考了 [fastapi-best-practices](https://github.com/zhanymkanov/fastapi-best-practices)、
  [full-stack-fastapi-template](https://github.com/fastapi/full-stack-fastapi-template) 等公开项目

如果这个项目对你有帮助，欢迎点个 Star；也欢迎指出问题，我会尽量修正。
