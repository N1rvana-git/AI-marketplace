# FastAPI 项目重读笔记

这份笔记按“先看地图，再看一条请求”的方式阅读项目。当前仓库是一个二手商品平台，包含用户、商品、标签、认证、图片上传、Redis 缓存、Celery 后台任务和 PostgreSQL 数据库。

## 1. 先记住项目入口

### 1.1 当前真正的入口

当前入口是 [`src/main.py`](src/main.py)。它创建 FastAPI 应用：

```python
app = FastAPI(title="我的全栈二手平台")
```

点击查看：[创建 FastAPI 应用](src/main.py#L33)

Docker 最后执行的是：

```dockerfile
CMD ["uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

点击查看：[Docker 启动命令](Dockerfile#L26-L26)

这句话拆开读：

- `uvicorn`：运行 Python Web 应用的服务器。
- `src.main`：找到 `src/main.py`。
- `:app`：使用文件里的 `app` 对象。
- `--port 8000`：监听 8000 端口。

### 1.2 main.py 做了什么

`main.py` 主要是“总装配文件”，不是所有业务都写在这里。它负责：

1. 创建 FastAPI 应用。
2. 添加请求日志中间件。
3. 注册各个路由模块。
4. 挂载静态文件和上传文件目录。
5. 提供根路径 `/`。

路由注册证据：[main.py 注册飞书、健康检查、认证、商品、用户路由](src/main.py#L58-L89)

其中商品路由的前缀是 `/items`，定义在 [`src/posts/router.py`](src/posts/router.py)：

```python
router = APIRouter(
    prefix="/items",
    tags=["items"]
)
```

点击查看：[商品路由前缀](src/posts/router.py#L34-L37)

因此，路由函数：

```python
@router.get("/")
```

最终对应的 HTTP 地址是 `GET /items/`。点击查看：[查询商品接口](src/posts/router.py#L192-L196)

## 2. 目录结构：每个目录先负责什么

```text
fastapi-practice-jzp/
├─ src/
│  ├─ main.py                 # FastAPI 应用入口、总装配
│  ├─ config.py               # 环境变量和配置
│  ├─ database.py             # SQLAlchemy 引擎、Session、Base
│  ├─ worker.py               # Celery 应用和后台任务
│  ├─ auth/                   # 登录、JWT、鉴权依赖
│  ├─ users/                  # 用户路由、用户业务逻辑、用户 API Schema
│  ├─ posts/                  # 商品领域：路由、服务、模型、Schema、图片和 AI 逻辑
│  └─ feishu/                 # 飞书相关接口
├─ health/                    # 健康检查接口
├─ alembic/                   # 数据库结构迁移脚本
├─ tests/                     # pytest 测试
├─ static/                    # 静态文件
├─ uploads/                   # 上传文件
├─ Dockerfile                 # 构建 Web 容器
├─ docker-compose.yml         # Web、PostgreSQL、Redis、Celery 一起启动
└─ requirements.txt           # Python 依赖
```

## 3. 路由层、服务层、模型层怎么分

### 3.1 路由层：接收请求和返回响应

代表文件：[`src/posts/router.py`](src/posts/router.py)、[`src/users/router.py`](src/users/router.py)

路由层通常负责：

- 声明 HTTP 方法和 URL，例如 `@router.get("/")`。
- 接收路径参数、查询参数和请求体。
- 用 Pydantic Schema 校验输入。
- 通过 `Depends()` 获取数据库会话和当前用户。
- 调用服务层。
- 返回结果或 HTTP 错误。

商品创建接口的证据：[create_new_item 路由](src/posts/router.py#L67-L86)。它接收 `ItemCreate`、数据库 Session 和当前用户，然后调用 `service.create_item()`。

### 3.2 服务层：写可复用的业务逻辑

代表文件：[`src/posts/service.py`](src/posts/service.py)、[`src/users/service.py`](src/users/service.py)

例如商品服务层的 `create_item()` 会：

1. 把请求 Schema 转成字典。
2. 创建 SQLAlchemy 商品对象。
3. 处理标签关联。
4. `db.add()` 放入 Session。
5. `db.commit()` 提交到数据库。
6. `db.refresh()` 重新读取数据库生成的字段。

点击查看：[商品创建业务逻辑](src/posts/service.py#L22-L37)

### 3.3 模型层：描述数据库表

代表文件：[`src/posts/models.py`](src/posts/models.py)。例如：

```python
class ItemModel(Base):
    __tablename__ = "item"
```

`ItemModel` 是 Python 类，SQLAlchemy 会把它映射为数据库里的 `item` 表；`Column(...)` 描述表字段，`relationship(...)` 描述表之间的关系。点击查看：[商品和用户模型](src/posts/models.py#L8-L38)

### 3.4 Schema 层：描述 API 输入和输出

Schema 不等于数据库模型。它是“前端和后端之间的数据合同”。例如 `ItemCreate` 描述创建商品时允许传什么，`Item` 描述返回给前端什么。点击查看：[商品 Schema](src/posts/schemas.py#L12-L47)

### 3.5 这个项目不是严格的三层架构

阅读时要诚实记录：`GET /items/` 查询商品时，查询语句和结果整理直接写在 `router.py` 中，没有调用 `service.py`。点击查看：[路由内直接构造查询并执行](src/posts/router.py#L198-L229)。

所以更准确的描述是：

> 项目整体采用 Router / Service / Model / Schema 的分层意图，但部分接口仍把业务和数据库查询直接写在 Router 中。

这是一个很好的复习观察点：以后重构时，可以把 `read_items_from_db()` 里的查询移动到 `posts/service.py`。

## 4. SQLAlchemy、Alembic、Celery、Redis 各负责什么

### SQLAlchemy：程序和数据库之间的 ORM

[`src/database.py`](src/database.py) 创建异步数据库引擎和 Session 工厂：

```python
engine = create_async_engine(settings.DATABASE_URL)
AsyncSessionLocal = async_sessionmaker(bind=engine, ...)
```

点击查看：[SQLAlchemy 异步引擎和 Session](src/database.py#L22-L23)

白话：业务代码可以操作 `ItemModel`、`select(...)`、`db.commit()`，SQLAlchemy 负责把这些 Python 操作翻译成 SQL 并和 PostgreSQL 通信。

### Alembic：管理数据库结构版本

Alembic 不负责处理每一次用户请求，而是负责“数据库表结构怎么升级”。[`alembic/env.py`](alembic/env.py) 把 `Base.metadata` 交给迁移系统：

点击查看：[Alembic 的 target_metadata](alembic/env.py#L34-L36)

白话：模型字段变了，先生成迁移脚本，再执行 `alembic upgrade head`，让真实数据库跟上代码。

### Celery：把耗时任务交给后台 Worker

[`src/worker.py`](src/worker.py) 创建 Celery 应用，并定义 `inject_embedding_task`、`send_feishu_alert_task`。商品创建接口通过 `.delay()` 投递向量生成任务：

点击查看：[Celery 任务定义](src/worker.py#L15-L24)

点击查看：[商品创建后投递后台任务](src/posts/router.py#L78-L82)

白话：用户只需要等待商品基础信息保存成功；耗时的向量生成交给另一个常驻的 Celery Worker。

### Redis：缓存，也可以作为 Celery 的消息中转站

在 [`src/worker.py`](src/worker.py) 中，Redis 被配置成 Celery 的 `broker` 和 `backend`：

```python
celery_app = Celery(
    "fastapi_heavy_factory",
    broker=REDIS_URL,
    backend=REDIS_URL
)
```

点击查看：[Redis 作为 Celery Broker 和 Backend](src/worker.py#L15-L19)

同时，商品标签接口把查询结果缓存到 Redis，命中缓存时可以不访问 PostgreSQL。点击查看：[标签缓存读写](src/posts/router.py#L247-L268)

总结：

- Redis 做缓存：保存短期、可重新计算的数据，加快读取。
- Redis 做 Broker：临时保存“请 Worker 执行这个任务”的消息。
- Redis 做 Backend：保存 Celery 任务的结果。

## 5. 一次 `GET /items/` 请求的完整路径

以查询商品为例：

1. 客户端发送 `GET /items/?skip=0&limit=8`。
2. Uvicorn 接收请求，并交给 `src.main:app`。
3. `main.py` 中的 HTTP 中间件先生成 Trace ID、记录进入日志。
4. FastAPI 根据 `/items` 前缀找到 `posts.router` 的 `read_items_from_db()`。
5. FastAPI 通过 `Depends(get_db_session)` 创建一个异步 SQLAlchemy Session。点击查看：[数据库 Session 依赖](src/posts/dependencies.py#L15-L29)
6. 路由函数使用 `select(models.ItemModel)` 构造查询，并根据搜索条件、分页参数补充查询条件。
7. `await db.execute(query)` 通过 SQLAlchemy 异步访问 PostgreSQL。
8. `result.scalars().all()` 把查询结果取成 `ItemModel` 对象。
9. 路由把对象整理成只包含前端需要字段的字典，故意不返回庞大的 embedding。
10. FastAPI 把 Python 字典序列化成 JSON 响应。
11. 中间件记录状态码和耗时，并把 `X-Trace-ID` 加到响应头。
12. 客户端收到 JSON。

注意：`GET /items/` 目前没有走 `posts/service.py`，所以第 6 到第 9 步是在路由文件中完成的。这正是读代码时应该标红圈的地方。

## 6. 《后端分层架构图》

下面这张图可以直接复制到支持 Mermaid 的 Markdown 预览中，也可以照着纸笔或 draw.io 重画。红色虚线节点是“辅助设施”，不是每次请求都必经。

```mermaid
flowchart LR
    C[客户端<br/>浏览器 / 前端] --> U[Uvicorn<br/>监听 8000]
    U --> M[src/main.py<br/>FastAPI app + 中间件]
    M --> R[路由层<br/>posts/router.py<br/>users/router.py<br/>auth/router.py]
    R --> S[服务层<br/>posts/service.py<br/>users/service.py]
    S --> O[ORM / 数据访问<br/>SQLAlchemy AsyncSession]
    O --> D[(PostgreSQL<br/>item / users / tags ...)]

    R -.-> P[Schema 层<br/>Pydantic<br/>请求校验 / 响应格式]
    O -.-> A[Alembic<br/>数据库结构迁移]
    R -.-> Cache[(Redis<br/>标签缓存)]
    R -.-> Q[Celery 投递<br/>task.delay(...)]
    Q --> Broker[(Redis<br/>Broker / Backend)]
    Broker --> W[Celery Worker<br/>src/worker.py]
    W -.-> D

    T[pytest<br/>tests/] -. 测试 .-> M
    X[Docker Compose<br/>web + db + redis + celery_worker] -. 部署/编排 .-> M
    X -. 部署/编排 .-> D
    X -. 部署/编排 .-> Broker

    R -. 当前项目的例外：部分查询直接写在 router.py .-> O

    classDef helper fill:#fff3cd,stroke:#b58105,stroke-dasharray: 5 5,color:#333
    classDef warning fill:#ffe0e0,stroke:#c0392b,stroke-dasharray: 5 5,color:#8b0000
    class P,A,Cache,Q,Broker,W,T,X helper
    class R warning
```

### 纸笔版最少要画这些

```text
客户端
  ↓
Uvicorn → src/main.py（FastAPI + 中间件）
  ↓
路由层（router.py） → Schema（Pydantic 校验）
  ↓
服务层（service.py）
  ↓
SQLAlchemy ORM / AsyncSession
  ↓
PostgreSQL

旁边画：
- Alembic：管理数据库表结构版本
- Redis：缓存；也作为 Celery 消息队列和结果存储
- Celery Worker：执行向量生成、飞书通知等耗时任务
- pytest：测试代码
- Docker Compose：把 web、db、redis、celery_worker 编排在一起

红圈：GET /items/ 的查询目前直接写在 router.py，没有经过 service.py。
```

## 7. 现在的复习顺序

1. 先只读 `src/main.py`，说出它注册了哪些路由。
2. 再读 `src/posts/router.py` 的 `create_new_item()` 和 `read_items_from_db()`。
3. 再读 `src/posts/service.py` 的 `create_item()`、`get_item()`。
4. 再读 `src/posts/models.py`，把 `ItemModel` 的字段和关系画出来。
5. 最后读 `database.py`、`alembic/env.py`、`worker.py` 和 `docker-compose.yml`。

自测时，不要背文件名，尝试回答：

> 一个请求从哪里进来？谁决定它调用哪个函数？谁负责校验？谁负责查库？谁负责提交？谁负责把结果变成 JSON？耗时任务为什么不用请求线程直接做？
