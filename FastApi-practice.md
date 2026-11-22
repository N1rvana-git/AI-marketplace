# FastAPI 全栈项目开发指南 (FastApi-practice) - 极其详尽版

本文档是该项目的完整知识库与技术大纲。本项目是一个现代化的、具备高并发能力、集成 AI 视觉与向量检索的大型 FastAPI 全栈应用。除了原理分析，这里汇集了项目架构中真实落地的硬核代码细节。

---

## 1. 核心运行机制

### 1.1 Uvicorn 与 ASGI
- **Uvicorn** 是一个 **ASGI** (Asynchronous Server Gateway Interface) 服务器。
- **职责**：监听网络端口（如8000），接收 HTTP 数据包，唤起 asyncio 事件循环引擎（Event Loop）并将请求扔给 FastAPI 处理。
- **高并发前提**：在 Uvicorn 的调配下，不需要为每个请求开一个新的系统线程，而是单线程利用 wait 交出控制权，实现单节点扛住极高的并发。

### 1.2 跨级路由设计 (APIRouter)
项目中为了避免 main.py 膨胀几千行，引入了严格的分层路由表：
`python
# src/posts/router.py 内部
from fastapi import APIRouter

router = APIRouter(
    prefix="/items",
    tags=["items"] # Swagger UI 上的分类
)

@router.get("/")
async def get_items(skip: int = 0, limit: int = 100): ...
`
并在 main.py 组装拼图：
`python
# src/main.py
from src.posts.router import router as posts_router
from src.users.router import router as users_router

app = FastAPI(title="我的全栈大厂二手平台")
app.include_router(posts_router)
app.include_router(users_router)
`

---

## 2. 核心基础设施与中间件

### 2.1 全局链路追踪设计 (Trace ID)
在大厂级架构中，排查报错最怕大海捞针。我们在 main.py 加入了全局拦截器，所有的请求在进去之前都会被贴上一张号码牌。
`python
# src/main.py
@app.middleware("http")
async def add_trace_id_and_log(request: Request, call_next):
    trace_id = str(uuid.uuid4())[:8]  # 生成独一无二的 8位 Trace ID
    start_time = time.time()
    
    # 状态注入，方便后续任何视图拿出来用
    request.state.trace_id = trace_id 
    logger.info(f"🟢 [IN]  {trace_id} | 请求: {request.method} {request.url.path}")

    # 交还给路由干活
    response = await call_next(request)

    process_time = (time.time() - start_time) * 1000 
    logger.info(f"🔴 [OUT] {trace_id} | 状态: {response.status_code} | 耗时: {process_time:.2f} ms")
    
    # 并且把凭证缝合进 HTTP 响应头部返回给前端，前端报错时直接报这个码
    response.headers["X-Trace-ID"] = trace_id
    return response
`

### 2.2 WebSocket 长连接池
该应用抛弃了传统的短轮询，对**二手交易大厅**引入了 WebSocket。只要商品更新，全服广播。
`python
# src/posts/router.py
class ConnectionManager:
    def __init__(self):
        self.active_connections: list[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)

    async def broadcast(self, message: str):
        for connection in self.active_connections:
            try:
                await connection.send_text(message)
            except:
                pass # 忽略网络抖动掉线的客户端

manager = ConnectionManager()

@router.websocket("/ws/hall")
async def websocket_endpoint(websocket: WebSocket):
    await manager.connect(websocket)
`

---

## 3. Pydantic 数据拦截与数据安全 (Schema)

通过 Pydantic BaseModel 进行无死角把控，不仅做类型校验，更做数据脱敏泄露控制。

### 3.1 客户端请求验证与脱敏
`python
# src/users/schemas.py
from pydantic import BaseModel, ConfigDict, EmailStr
from typing import Union, Optional

# 进大门时校验表单 (422)
class UserCreate(BaseModel):
    username: str
    password: str
    email: EmailStr # 强大的邮件正则内置引擎
    age: Union[int, None] = None
    role: Optional[str] = "user"

# 出大门时安检验身，抹除危险要素！
class UserPublic(BaseModel):
    id: int
    username: str
    email: str
    role: str = "user"
    # 让 Pydantic 能看懂 SQLAlchemy ORM 吐出来的对象并解析成 JSON
    model_config = ConfigDict(from_attributes=True) 
`

一旦通过 @router.get(..., response_model=UserPublic) 返回模型，含有 hashed_password 的数据库映射对象就会被无情“剃毛”，绝不外泄给前端。

---

## 4. 全链路异步打通与 PostgreSQL/PGVector

### 4.1 异步 ORM 连接构建
由于传统 psycopg2 会锁住 Uvicorn，我们选用了彻底解耦协程的 syncpg。
`python
# src/database.py
from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker

engine = create_async_engine(settings.DATABASE_URL)
# 这一句是工厂模式：以后你要和数据库说话，就来这里拿 AsyncSession
AsyncSessionLocal = async_sessionmaker(bind=engine, expire_on_commit=False, autoflush=False)
`

### 4.2 路由依赖注入数据库会话
遵循 Depends() 控制反转，实现会话请求安全：
`python
# src/posts/dependencies.py
async def get_db_session() -> AsyncSession:
    async with AsyncSessionLocal() as session:
        yield session # 吐给路由用，路由运行完了，这里收网闭合 Session
`
`python
# route 使用：
@router.post("/")
async def create_item(item: Item, db: AsyncSession = Depends(get_db_session)):
    await db.execute(insert(models.ItemModel).values(...))
    await db.commit()
`

---

## 5. 高并发架构：消息队列 (Celery + Redis)

该项目引入了工业级的异步任务系统，以处理不可控的 CPU 密集型任务。把费时（甚至跨机器）任务推给后端常驻工。
`python
# src/worker.py
from celery import Celery

celery_app = Celery(
    "fastapi_heavy_factory",
    broker=REDIS_URL,
    backend=REDIS_URL
)

celery_app.conf.update(
    task_acks_late=True, # 防猝死，丢失可重爬兜底机制！
    worker_prefetch_multiplier=1 # 防止单一节点被撑破的均衡拿任务机制
)

@celery_app.task(bind=True, max_retries=3)
def inject_embedding_task(self, item_id: int, item_name: str):
    # 这里放超耗 CPU 的代码！
    time.sleep(0.1) 
    return {"status": "success", "item_id": item_id}
`
**调用侧**: inject_embedding_task.delay(item_id, item_name) - 瞬间完成将工作派发给通道。

---

## 6. AI 多模态架构与向量检索 (CN-CLIP)

### 6.1 L2 归一化投影降维
`python
# src/posts/ai_vision.py
def get_image_embedding(image_bytes: bytes) -> list[float]:
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    inputs = processor(images=image, return_tensors="pt").to(device)
    
    with torch.no_grad():
        image_features = model.get_image_features(**inputs)
        
    # 🌟 架构师细节：归一化处理。让两个不同空间属性通过几何余弦距离(Cosine)进行撞针比对！
    image_features = image_features / image_features.norm(p=2, dim=-1, keepdim=True)
    return image_features.squeeze().cpu().tolist()
`

### 6.2 Zero-shot 对齐技术
借由余弦距离的换算加上 softmax 热度评估实现不需要针对性训练也可以将用户所传照片识别为预置多分类标签，这就是强大的零样本学习！
`python
@router.post("/analyze-upload")
async def analyze_upload(file: UploadFile = File(...)):
    # 拿到图片与候选词组计算夹角... 此处即使用了 predict_image_tags 系统。
`

---

## 7. 容器化基础设施 (Docker)

`yaml
# docker-compose.yml 节选
services:
  web:
    build: .                 
    ports:
      - "8000:8000"          
    depends_on:
      - db
      - redis
    environment:
      # 非常关键，不再是localhost
      - DATABASE_URL=postgresql+asyncpg://myuser:mypassword@db:5432/mydb 

  db:
    image: pgvector/pgvector:pg15 # 支持 AI 相似度计算的黑科技拓展！
    volumes:
      - pgdata:/var/lib/postgresql/data 
`

## 8. 安全认证拦截 (JWT Authentication)
后端通过无状态 JWT (Json Web Token) 保障全服安全鉴权：
`python
# src/auth/utils.py
from jose import jwt
def create_access_token(data: dict, expires_delta: timedelta | None = None):
    # 打包用户信息和过期时间签发成一串难以破译的 Base64 口令给拦截端
    to_encode = data.copy()
    to_encode.update({"exp": datetime.now(timezone.utc) + expires_delta})
    encoded_jwt = jwt.encode(to_encode, settings.SECRET_KEY, algorithm=settings.ALGORITHM)
    return encoded_jwt
`

## 总结
本套源码结构已经满足**百万级商品库向量级检索、动态分布式扩容、严格请求风控以及可观测预警机制**的设计要求。
