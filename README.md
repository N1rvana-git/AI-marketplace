# 闲小宝 · 智能二手交易平台

> 一个以 AI Agent 为核心体验、以 FastAPI 为支撑的二手交易平台后端。

<p>
  <img alt="Python" src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white">
  <img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-0.109%2B-009688?logo=fastapi&logoColor=white">
  <img alt="Tests" src="https://img.shields.io/badge/tests-276-4C1?logo=pytest&logoColor=white">
  <img alt="License" src="https://img.shields.io/badge/license-MIT-blue">
</p>

这是一个**个人工程实践项目**：把「会对话的导购」和「能正确扣库存的交易后端」放进同一个可运行、
可测试、可部署的代码库里，用来验证自己对异步后端、Agent 编排和并发正确性的理解。

它不是商业产品，也没有支付、风控、多租户与合规能力；README 里写到的能力，都能在仓库中找到实现与
对应测试。如果它对你有一点参考价值，欢迎直接读代码。

---

## 1. 当前状态

| 项目 | 实测结果 |
| --- | --- |
| 测试 | **276 项**（275 passed / 1 skipped） |
| 行覆盖率 | **83.85%**（CI 门禁 ≥ 80%） |
| 静态检查 | ruff lint / ruff format / mypy 全部通过 |
| 安全扫描 | `bandit -r src/app -ll`：**0** 中高危（4 条 LOW 为误报/刻意实现） |
| 数据库迁移 | SQLite 上 `alembic upgrade head` / `downgrade base` 双向通过；PostgreSQL 迁移在 CI 中验证 |
| CI | 代码质量、迁移、安全扫描、PostgreSQL + Redis 集成四个 job（见 `.github/workflows/ci.yml`） |

> 数字为本机（Windows + Python 3.11）实测，随提交可能变化；以 CI 输出为准。

---

## 2. 它解决什么问题

闲小宝不是「给 CRUD 接口套一个聊天框」，而是尝试让 Agent 真正参与交易流程：

- 用户说「两千左右想买一台打 CS2 的显示器」，Agent 会把口语拆成
  `query + category + max_price`，用**混合检索（语义 + 关键词 + RRF）**查真实在售库存，
  而不是编造商品；
- 用户问「退换货怎么规定的」，Agent 路由到**规则检索**，只挂载知识库工具，
  不会误触发下单；
- 用户要下单时，Agent 先确认地址再调用 `create_order`；金额超过阈值自动进入
  **HITL 人工审批**，审批通过后才真正扣库存，重复请求保持幂等；
- 检索为空或参数不合法时，Agent 会收到结构化的 **Reflection Hint**，自行放宽预算或修正参数，
  最多重试一次，而不是直接回答「没找到」；
- 长对话会把早期信息压缩成 `BuyerMemory`（预算、类目、地址、拒绝过的商品），
  换话题后仍然记得关键约束。

平台层负责保证这些行为不是演示脚本：库存扣减是原子 SQL、写接口有幂等键、SSE 支持断线续传、
Redis 不可用时降级到进程内实现、数据库迁移可上可下、CI 有覆盖率与安全门禁。

---

## 3. 核心能力

### 3.1 Agent 智能层

| 能力 | 实现位置 / 说明 |
| --- | --- |
| 意图分流 | `src/app/modules/chat/intent.py`：规则化识别 `chitchat / policy_qa / shopping_search / order_action`，按意图裁剪工具集，规则咨询不会挂 `create_order` |
| 混合检索 | `src/app/modules/items/repository.py` + `src/app/shared/hybrid_rrf.py`：pgvector 语义 Top-K 与关键词/结构化 Top-K 用 RRF（k=60）融合，结果标注 `semantic / lexical / hybrid` |
| 查询改写 | `search_items` 支持 `query / keyword / category / min_price / max_price / sort_by`，把口语拆成结构化条件 |
| 自愈反思 | 空结果/参数错误注入 `reflection_hint`（放宽价格、上位词、修正字段），最多重试 1 次 |
| 短期记忆 | 早期消息压缩为 `BuyerMemory`，写入 System Prompt 的固定槽位，保持前缀稳定 |
| 双运行时 | Native 工具循环 + 可选 LangGraph 状态机；两者共用同一套 SSE 契约、工具与 HITL 审批表 |
| 人工审批 | 高额订单挂起；审批通过后由审批服务在**一个事务内**完成下单与状态收口，避免重复扣库存 |
| 离线评测 | `src/app/modules/chat/eval_harness.py` 提供 Golden Cases、指标计算与 CLI，可本地复跑 |

### 3.2 交易与平台后端

- 注册、登录、JWT 认证、角色管理；登出可在服务端**立即吊销**全部历史 token；
- 商品发布、查询、更新、删除、标签、收藏；
- 原子库存扣减（`UPDATE ... WHERE inventory >= qty`），订单保留价格快照；
- 订单幂等键：重复请求返回已有订单，不重复扣库存；
- 图片上传、图片分析与以图搜图（视觉模型可选，未启用时优雅降级）；
- 飞书 Webhook、账号绑定、事件去重与消息通知；
- 健康检查、结构化日志、请求追踪、限流、优雅停机。

### 3.3 工程化与安全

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

## 4. 架构速览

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

## 5. 技术栈

- Python 3.11+、FastAPI、Pydantic 2
- SQLAlchemy 2.0（async）、Alembic
- SQLite（本地开发/测试）或 PostgreSQL + pgvector（完整环境）
- Redis（限流、幂等、SSE 缓冲、任务队列；可选，可降级）
- OpenAI 兼容 LLM 网关（DeepSeek / GLM 等）
- 智谱 `embedding-2`（1024 维；无 key 时退化为关键词检索）
- LangGraph（可选运行时）、psycopg3 checkpointer
- pytest、Ruff、Mypy、Bandit、pip-audit、Locust

---

## 6. 快速开始

### 6.1 安装

```bash
python -m venv .venv

# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

pip install -r requirements-dev.txt
```

或使用 `uv`：`uv sync`。可选依赖：

```bash
pip install -r requirements-ai.txt          # 视觉模型 / 浏览器能力
pip install -r requirements-langgraph.txt   # LangGraph 运行时 + PG checkpointer
```

### 6.2 配置

```bash
cp .env.example .env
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

### 6.3 迁移并启动

```bash
alembic upgrade head
uvicorn src.main:app --reload
```

- API 文档：<http://127.0.0.1:8000/docs>
- 存活检查：<http://127.0.0.1:8000/health/live>
- 就绪检查：<http://127.0.0.1:8000/health/ready>

### 6.4 Docker Compose

```bash
docker compose up -d --build
docker compose logs -f web worker
```

Compose 包含 PostgreSQL、Redis、迁移服务、API 与 worker。生产环境请自行管理数据库、密钥与外部 API 配置。

---

## 7. 质量与安全门禁

```bash
pytest                       # 276 项
pytest --cov                 # 覆盖率门禁 80%
ruff check src/app tests
ruff format --check src/app tests
mypy
bandit -r src/app -ll
```

本机实测：

```text
275 passed, 1 skipped
TOTAL coverage: 83.85% (Required 80.0% reached)
ruff check: All checks passed!
ruff format --check: 123 files already formatted
mypy: Success: no issues found in 82 source files
bandit -ll: No issues identified (Medium 0 / High 0)
```

CI 中的四个 job：

| Job | 内容 |
| --- | --- |
| quality | ruff lint / format、mypy、pytest + 覆盖率 80% |
| migrations | SQLite 上 `upgrade head` + `downgrade base` |
| security | `bandit -r src/app -ll` + `pip-audit`（生产依赖可操作项门禁，报告作为 artifact） |
| integration-postgres | `pgvector/pgvector:pg16` + `redis:7-alpine`，`alembic upgrade head` 后跑 LangGraph / chaos / security 测试 |

仓库还附带 `.github/PULL_REQUEST_TEMPLATE.md`，按 Tier 1/2/3 标注风险等级，要求并发幂等、
IDOR/PII、迁移回滚与测试反作弊（`git diff -- tests/`）逐项确认。

---

## 8. API 一览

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

## 9. 项目结构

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

## 10. 已知限制

- 这是个人项目，未经过真实业务流量与安全审计；不要直接用于生产交易；
- AI 能力依赖外部 LLM / embedding 服务，结果具有不确定性，工具调用做了白名单与校验但不保证零幻觉；
- Redis 是单点可选依赖，进程内降级只适用于单副本场景；
- 本地测试以 SQLite 为主，PostgreSQL 的并发与 pgvector 行为在 CI 的临时服务容器中验证，二者仍有差异；
- 视觉模型（Chinese-CLIP）体积较大，默认关闭，首次加载需要联网下载权重；
- 未实现支付、退款、发票、多租户隔离与数据合规能力。

---

## 11. 参考与致谢

项目的分层方式、依赖注入与测试组织参考了以下公开资料与 GitHub 项目（仅作为学习参考，代码为独立实现）：

- [FastAPI](https://github.com/fastapi/fastapi) 与官方文档
- [fastapi-best-practices](https://github.com/zhanymkanov/fastapi-best-practices)（项目结构与约定）
- [full-stack-fastapi-template](https://github.com/fastapi/full-stack-fastapi-template)（工程化脚手架思路）
- [SQLAlchemy 2.0 async](https://docs.sqlalchemy.org/en/20/orm/extensions/asyncio.html)（事务与连接池）
- [pgvector](https://github.com/pgvector/pgvector)（向量检索）
- [LangGraph](https://github.com/langchain-ai/langgraph)（可选状态机运行时）

---

## 12. License

MIT（见 `pyproject.toml`）。代码可自由参考，但不提供任何形式的可用性担保。
