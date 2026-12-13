"""FastAPI 包装层：LangGraph Agent + 企业级会话持久化。

接口：
- POST /api/chat     发起对话，SSE 流式返回工具调用、工具结果、最终回答与中断通知；
- POST /api/approve  人工审批恢复；
- GET  /api/sessions 查询会话列表；
- GET  /api/sessions/{session_id}/messages 查询会话消息；
- POST /api/sessions 新建会话。

数据库：
- ChatSession / ChatMessage 使用 SQLAlchemy ORM 映射到 PostgreSQL；
- 模块启动时自动执行 Base.metadata.create_all(engine)。
"""

from __future__ import annotations  # 启用延迟注解求值

import json  # 序列化 SSE 事件为 JSON 字符串
import logging  # 记录落库异常，避免 SSE 生成器崩溃
import re  # 校验 thread_id 格式，防止会话 ID 注入
import time  # 互斥锁等待重试使用
from datetime import datetime  # ORM 时间字段类型
from pathlib import Path  # 定位项目根目录
from typing import Any, Iterator  # 导入类型工具
from uuid import uuid4  # 生成默认 thread_id / session_id

from dotenv import load_dotenv  # 读取 .env
from fastapi import BackgroundTasks, FastAPI  # 导入 FastAPI 应用类与后台任务
from fastapi.middleware.cors import CORSMiddleware  # 导入 CORS 中间件
from fastapi.responses import JSONResponse, StreamingResponse  # 导入响应类
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage  # 缓存补写与审批拒绝标记
from starlette.requests import ClientDisconnect  # 客户端主动断开 SSE 时静默处理
from pydantic import BaseModel, ConfigDict  # Pydantic 请求/响应模型
from sqlalchemy import DateTime, ForeignKey, String, Text, create_engine, delete, desc, func  # SQLAlchemy 核心
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker  # ORM 组件

from agent_app import APPROVAL_REJECTED, agent_executor  # noqa: E402  # 复用 LangGraph 图
from utils.mock_redis import MockRedis  # 本地内存缓存，替代 Redis 服务端

BASE_DIR = Path(__file__).resolve().parent  # 项目根目录
load_dotenv(BASE_DIR / ".env")  # 显式加载 .env

import os  # noqa: E402  # 读取 DATABASE_URL

DATABASE_URL = os.getenv(  # 数据库连接串
    "DATABASE_URL",  # 优先使用环境变量
    "postgresql+psycopg://postgres:123456@localhost:5432/agent_db",  # 本地默认值
)  # 读取结束


# ---------------------------------------------------------------------------
# 1. 数据库连接与 ORM 模型
# ---------------------------------------------------------------------------
engine = create_engine(  # 创建 SQLAlchemy 引擎
    DATABASE_URL,  # 数据库连接串
    pool_pre_ping=True,  # 每次取连接前探测，避免长连接失效
)  # 创建结束

SessionLocal = sessionmaker(  # 创建会话工厂
    bind=engine,  # 绑定引擎
    autoflush=False,  # 关闭自动 flush
    autocommit=False,  # 关闭自动提交
    expire_on_commit=False,  # 提交后对象仍可用
)  # 创建结束


class Base(DeclarativeBase):
    """SQLAlchemy ORM 基类。"""


class ChatSession(Base):
    """一次对话会话。"""

    __tablename__ = "chat_sessions"  # 表名

    id: Mapped[str] = mapped_column(String(64), primary_key=True)  # 会话 ID，前端 thread_id
    title: Mapped[str] = mapped_column(String(255), nullable=False)  # 会话标题
    created_at: Mapped[datetime] = mapped_column(  # 创建时间
        DateTime(timezone=True),  # 带时区时间
        server_default=func.now(),  # 数据库默认当前时间
        nullable=False,  # 非空
    )  # 字段结束


class ChatMessage(Base):
    """会话中的一条消息。"""

    __tablename__ = "chat_messages"  # 表名

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)  # 自增主键
    session_id: Mapped[str] = mapped_column(  # 所属会话 ID
        String(64),  # 与 ChatSession.id 类型一致
        ForeignKey("chat_sessions.id", ondelete="CASCADE"),  # 外键，级联删除
        index=True,  # 建索引，加速按会话查询
        nullable=False,  # 非空
    )  # 字段结束
    role: Mapped[str] = mapped_column(String(20), nullable=False)  # user / ai
    content: Mapped[str] = mapped_column(Text, nullable=False)  # 消息正文
    created_at: Mapped[datetime] = mapped_column(  # 创建时间
        DateTime(timezone=True),  # 带时区时间
        server_default=func.now(),  # 数据库默认当前时间
        nullable=False,  # 非空
    )  # 字段结束


Base.metadata.create_all(bind=engine)  # 启动时自动建表（已存在则跳过）


# ---------------------------------------------------------------------------
# 2. FastAPI 应用与 CORS
# ---------------------------------------------------------------------------
app = FastAPI(title="weekend-agent API", version="0.1.0")  # 创建 FastAPI 应用
logger = logging.getLogger(__name__)  # 当前模块日志器

app.add_middleware(  # 添加跨域中间件
    CORSMiddleware,  # 中间件类
    allow_origins=["*"],  # 允许所有来源（本地联调）
    allow_credentials=False,  # 不携带 Cookie，避免通配符源 + 凭据的不安全组合
    allow_methods=["*"],  # 允许所有 HTTP 方法
    allow_headers=["*"],  # 允许所有请求头
)  # 添加结束

SSE_HEADERS = {  # SSE 响应头
    "Cache-Control": "no-cache",  # 禁用缓存
    "Connection": "keep-alive",  # 保持长连接
    "X-Accel-Buffering": "no",  # 禁止 Nginx 缓冲 SSE
}  # 结束

mock_redis = MockRedis()  # 进程内缓存实例，替代 Redis 服务端

ANSWER_CACHE_TTL = 3600  # 正常回答缓存 1 小时
EMPTY_RESULT_CACHE_TTL = 60  # “未检索到”空结果短缓存，防穿透
LOCK_TTL = 10  # 互斥锁自动过期时间，防止进程异常导致死锁
LOCK_WAIT_TIMEOUT = 10  # 抢锁最长等待时间，避免请求无限挂起
WARMUP_QA = {  # 冷数据预热：高频问答直接写缓存，不调用大模型
    "如何转人工": "请拨打 400-xxx",
    "订单负责人": "郑十一",
}


@app.on_event("startup")  # FastAPI 启动事件
def warmup_cache() -> None:
    """为数据库中已有会话分别预热缓存；不调用大模型，且不同会话 Key 隔离。"""
    with SessionLocal() as db:  # 打开数据库会话
        session_ids = [row[0] for row in db.query(ChatSession.id).all()]  # 读取所有历史会话 ID
    for session_id in session_ids:  # 按会话分别预热
        warmup_cache_for_session(session_id)  # 写入 thread_id 隔离的缓存 Key
    logger.info("本地缓存预热完成：%d 个会话，每会话 %d 条", len(session_ids), len(WARMUP_QA))  # 记录日志


# ---------------------------------------------------------------------------
# 3. Pydantic 请求/响应模型
# ---------------------------------------------------------------------------
class ChatRequest(BaseModel):
    """POST /api/chat 请求体。"""

    query: str  # 用户输入
    thread_id: str | None = None  # 会话 ID；不传则自动生成 UUID


class ApproveRequest(BaseModel):
    """POST /api/approve 请求体。"""

    thread_id: str  # 会话 ID
    approved: bool  # 是否批准高危工具


class CreateSessionRequest(BaseModel):
    """POST /api/sessions 请求体。"""

    title: str  # 会话标题


class SessionOut(BaseModel):
    """GET /api/sessions 响应项。"""

    model_config = ConfigDict(from_attributes=True)  # 允许从 ORM 对象序列化

    id: str  # 会话 ID
    title: str  # 标题
    created_at: datetime  # 创建时间


class MessageOut(BaseModel):
    """GET /api/sessions/{session_id}/messages 响应项。"""

    model_config = ConfigDict(from_attributes=True)  # 允许从 ORM 对象序列化

    id: int  # 消息 ID
    session_id: str  # 会话 ID
    role: str  # user / ai
    content: str  # 消息正文
    created_at: datetime  # 创建时间


class StreamCollector:
    """在 SSE 流式事件中收集最终回答与中断标记。"""

    def __init__(self) -> None:  # 初始化
        self.final_answer = ""  # 累计最终回答
        self.interrupted = False  # 是否触发人工审批中断
        self.ended = False  # 是否已经发出 end 事件，避免异常收尾时重复发送


# ---------------------------------------------------------------------------
# 4. SSE 工具函数
# ---------------------------------------------------------------------------
def sse_event(payload: dict[str, Any]) -> str:
    """把字典包装成标准 SSE 文本帧。"""
    json_str = json.dumps(payload, ensure_ascii=False)  # 中文不转义
    return f"data: {json_str}\n\n"  # 返回 SSE 帧


THREAD_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,64}$")  # 安全会话 ID 格式


def build_config(thread_id: str) -> dict[str, dict[str, str]]:
    """构造 LangGraph 调用配置。"""
    if not THREAD_ID_PATTERN.fullmatch(thread_id):  # 校验会话 ID
        raise ValueError("thread_id 只能包含字母、数字、下划线和连字符，且长度不超过 64")  # 抛错
    return {"configurable": {"thread_id": thread_id}}  # 返回配置


def pending_tool_call_ids(config: dict[str, dict[str, str]]) -> list[str]:
    """读取当前中断状态下待执行的 tool_call_id。"""
    state = agent_executor.get_state(config)  # 读取图状态
    if not state.next:  # 没有中断
        return []  # 返回空

    values = state.values or {}  # 状态值
    messages = values.get("messages", [])  # 消息列表
    for message in reversed(messages):  # 倒序查找
        tool_calls = getattr(message, "tool_calls", None)  # 工具调用
        if tool_calls:  # 找到
            return [call["id"] for call in tool_calls]  # 返回 ID 列表
    return []  # 没找到


def stream_events(
    events: Iterator[dict[str, Any]],
    config: dict[str, dict[str, str]],
    collector: StreamCollector | None = None,
) -> Iterator[str]:
    """遍历 agent_executor.stream 产生的事件并转成 SSE 事件。

    同时把最终回答与中断标记写入 collector，供流结束后持久化。
    """
    for event in events:  # 遍历流式状态
        latest_msg = event["messages"][-1]  # 最新消息

        if latest_msg.type == "ai" and latest_msg.tool_calls:  # 工具调用
            for call in latest_msg.tool_calls:  # 逐个工具调用
                yield sse_event({  # tool_call 事件
                    "type": "tool_call",  # 事件类型
                    "name": call["name"],  # 工具名
                    "args": call["args"],  # 参数
                })  # 发送结束
            continue  # 进入下一条事件

        if latest_msg.type == "tool":  # 工具结果
            yield sse_event({  # tool_result 事件
                "type": "tool_result",  # 事件类型
                "content": str(latest_msg.content),  # 结果文本
            })  # 发送结束
            continue  # 进入下一条事件

        if latest_msg.type == "ai" and latest_msg.content:  # 最终回答
            content = str(latest_msg.content)  # 回答文本
            if collector is not None:  # 收集最终回答
                collector.final_answer += content  # 累加
            yield sse_event({  # text 事件
                "type": "text",  # 事件类型
                "content": content,  # 回答正文
            })  # 发送结束

    current_state = agent_executor.get_state(config)  # 读取最终状态
    if current_state.next:  # 触发人工审批中断
        if collector is not None:  # 收集中断标记
            collector.interrupted = True  # 设置标记
        yield sse_event({  # interrupt 事件
            "type": "interrupt",  # 事件类型
            "message": "等待人工审批",  # 提示信息
        })  # 发送结束

    if collector is not None:  # 有收集器时记录已发 end
        collector.ended = True  # 标记结束事件已推送，异常收尾不再重复发
    yield sse_event({  # 明确的流结束标识，前端收到后主动关闭 reader
        "type": "end",  # 事件类型
        "content": "[DONE]",  # 固定结束标记
    })  # 结束标识发送结束


# ---------------------------------------------------------------------------
# 5. 数据库写入工具
# ---------------------------------------------------------------------------
def persist_chat_turn(
    session_id: str,
    user_query: str,
    final_answer: str,
    interrupted: bool,
) -> None:
    """在 SSE 流结束后，把用户问题与 AI 回答写入数据库。"""
    with SessionLocal() as db:  # 打开数据库会话
        session = db.get(ChatSession, session_id)  # 查询会话
        if session is None:  # 首次对话：自动创建会话
            session = ChatSession(id=session_id, title=user_query[:15])  # 前 15 字作为标题
            db.add(session)  # 加入会话
            db.flush()  # 立即写入事务，保证后续 ChatMessage 能通过外键检查
        else:  # 会话已存在
            has_message = (  # 是否已有消息
                db.query(ChatMessage)  # 查询消息表
                .filter(ChatMessage.session_id == session_id)  # 按会话过滤
                .count()  # 计数
                > 0  # 是否大于零
            )  # 判断结束
            if not has_message and (not session.title or session.title == "新对话"):  # 第一次对话
                session.title = user_query[:15]  # 用问题前 15 字更新标题

        db.add(ChatMessage(  # 写入用户消息
            session_id=session_id,  # 会话 ID
            role="user",  # 角色
            content=user_query,  # 正文
        ))  # 写入结束

        answer = final_answer or ("等待人工审批" if interrupted else "")  # 无最终回答时用占位
        db.add(ChatMessage(  # 写入 AI 消息
            session_id=session_id,  # 会话 ID
            role="ai",  # 角色
            content=answer,  # 正文
        ))  # 写入结束
        db.commit()  # 提交事务


def safe_persist_chat_turn(
    session_id: str,
    user_query: str,
    final_answer: str,
    interrupted: bool,
) -> None:
    """后台安全落库：任何数据库异常都被记录，不影响已经发出的 SSE 响应。"""
    try:  # 捕获所有落库异常
        persist_chat_turn(session_id, user_query, final_answer, interrupted)  # 执行落库
    except Exception as exc:  # noqa: BLE001  # 后台任务不能让响应崩溃
        logger.exception("聊天消息落库失败：session_id=%s, error=%s", session_id, exc)  # 记录异常


def safe_persist_approved_answer(session_id: str, final_answer: str) -> None:
    """后台安全更新审批后的 AI 回答，异常只记录日志。"""
    try:  # 捕获所有落库异常
        persist_approved_answer(session_id, final_answer)  # 执行更新
    except Exception as exc:  # noqa: BLE001  # 后台任务不能让响应崩溃
        logger.exception("审批回答落库失败：session_id=%s, error=%s", session_id, exc)  # 记录异常


def persist_approved_answer(session_id: str, final_answer: str) -> None:
    """审批完成后，把等待审批占位消息替换为真实回答；没有占位则追加。"""
    if not final_answer:  # 没有最终回答
        return  # 直接返回

    with SessionLocal() as db:  # 打开数据库会话
        placeholder = (  # 查询最近一条等待审批的 AI 消息
            db.query(ChatMessage)  # 查询消息表
            .filter(  # 过滤条件
                ChatMessage.session_id == session_id,  # 会话 ID
                ChatMessage.role == "ai",  # AI 消息
                ChatMessage.content == "等待人工审批",  # 占位文本
            )  # 过滤结束
            .order_by(desc(ChatMessage.created_at))  # 按时间倒序
            .first()  # 取最近一条
        )  # 查询结束

        if placeholder is not None:  # 找到占位消息
            placeholder.content = final_answer  # 替换为真实回答
        else:  # 没有占位消息
            db.add(ChatMessage(  # 追加 AI 消息
                session_id=session_id,  # 会话 ID
                role="ai",  # 角色
                content=final_answer,  # 正文
            ))  # 追加结束
        db.commit()  # 提交事务


# ---------------------------------------------------------------------------
# 6. 会话管理接口
# ---------------------------------------------------------------------------
@app.get("/api/sessions", response_model=list[SessionOut])  # 查询会话列表
def list_sessions() -> list[ChatSession]:
    """查询所有会话，按创建时间倒序返回。"""
    with SessionLocal() as db:  # 打开数据库会话
        return db.query(ChatSession).order_by(desc(ChatSession.created_at)).all()  # 查询并返回


@app.get("/api/sessions/{session_id}/messages", response_model=list[MessageOut])  # 查询会话消息
def list_messages(session_id: str) -> list[ChatMessage] | JSONResponse:
    """查询指定会话下的消息，按时间升序返回。

    注意：这里始终返回数据库里的全量真实消息；上下文压缩只发生在
    agent_app.call_model 组装模型 prompt 时，不会截断或改写返回给前端的历史记录。
    """
    if not THREAD_ID_PATTERN.fullmatch(session_id):  # 校验会话 ID
        return JSONResponse(status_code=400, content={"error": "非法 session_id"})  # 返回 400

    with SessionLocal() as db:  # 打开数据库会话
        return (  # 查询并返回
            db.query(ChatMessage)  # 查询消息表
            .filter(ChatMessage.session_id == session_id)  # 按会话过滤
            .order_by(ChatMessage.created_at.asc())  # 按时间升序
            .all()  # 取全部
        )  # 返回结束


@app.post("/api/sessions", response_model=SessionOut)  # 新建会话
def create_session(req: CreateSessionRequest) -> ChatSession:
    """新建会话并返回。"""
    session = ChatSession(id=str(uuid4()), title=req.title)  # 创建 ORM 对象
    with SessionLocal() as db:  # 打开数据库会话
        db.add(session)  # 加入事务
        db.commit()  # 提交
        db.refresh(session)  # 刷新 created_at
    warmup_cache_for_session(session.id)  # 新会话也做隔离预热
    return session  # 返回会话


@app.delete("/api/sessions/{session_id}", response_model=None)  # 删除会话
def delete_session(session_id: str) -> JSONResponse | dict[str, str]:
    """删除指定会话及其全部消息。"""
    if not THREAD_ID_PATTERN.fullmatch(session_id):  # 校验会话 ID
        return JSONResponse(status_code=400, content={"error": "非法 session_id"})  # 返回 400

    with SessionLocal() as db:  # 打开数据库会话
        session = db.get(ChatSession, session_id)  # 查询会话
        if session is None:  # 会话不存在
            return JSONResponse(status_code=404, content={"error": "会话不存在"})  # 返回 404

        db.execute(delete(ChatMessage).where(ChatMessage.session_id == session_id))  # 删除消息
        db.delete(session)  # 删除会话
        db.commit()  # 提交事务

    return {"message": "会话已删除"}  # 返回结果


# ---------------------------------------------------------------------------
# 7. 对话接口
# ---------------------------------------------------------------------------
def cache_key_for(thread_id: str, query: str) -> str:
    """缓存键必须包含 thread_id：不同会话即使问同样的问题也绝不共享缓存。"""
    return f"{thread_id}:{query.strip()}"  # thread_id 隔离 + 问题首尾空白规范化


def lock_key_for(cache_key: str) -> str:
    """缓存键对应的互斥锁键。"""
    return f"lock:{cache_key}"  # 加前缀，避免和真实问答键冲突


def warmup_cache_for_session(thread_id: str) -> None:
    """给指定 thread_id 预热高频问答，Key 只在该会话内可见。"""
    for question, answer in WARMUP_QA.items():  # 遍历预置问答
        mock_redis.set(cache_key_for(thread_id, question), answer, ex=ANSWER_CACHE_TTL)  # 会话隔离写入


def cached_stream_response(
    cached_answer: str,
    session_id: str,
    user_query: str,
    background_tasks: BackgroundTasks,
) -> StreamingResponse:
    """命中缓存时也返回 SSE：每 5 个字 yield 一次，保留前端打字机效果。"""
    def generate() -> Iterator[str]:  # SSE 生成器
        try:  # 只做内存迭代，不做数据库 IO
            for index in range(0, len(cached_answer), 5):  # 每次取 5 个字
                yield sse_event({  # 以普通 text 事件推送
                    "type": "text",  # 与真实模型输出保持一致
                    "content": cached_answer[index:index + 5],  # 分片内容
                })  # 推送结束
        finally:  # 缓存命中也要落库，保证刷新后历史完整
            background_tasks.add_task(  # 注册后台落库
                safe_persist_chat_turn,  # 安全落库包装
                session_id,  # 会话 ID
                user_query,  # 用户问题
                cached_answer,  # 缓存中的完整回答
                False,  # 缓存命中不会触发审批中断
            )  # 注册结束
        yield sse_event({"type": "end", "content": "[DONE]"})  # 显式结束标识

    headers = dict(SSE_HEADERS)  # 复制 SSE 响应头
    headers["X-Thread-Id"] = session_id  # 返回会话 ID 给前端
    return StreamingResponse(  # 返回 SSE 流
        generate(),  # 生成器
        media_type="text/event-stream",  # 响应类型
        headers=headers,  # 响应头
    )  # 返回结束


@app.post("/api/chat", response_model=None)  # 禁用响应模型以兼容 SSE
def chat(req: ChatRequest, background_tasks: BackgroundTasks) -> StreamingResponse | JSONResponse:
    """发起对话：先查本地缓存，未命中再抢锁调用 LangGraph；SSE 结束后写缓存并落库。"""
    session_id = req.thread_id or str(uuid4())  # 未传 thread_id 则生成 UUID
    try:  # 校验会话 ID
        config = build_config(session_id)  # 构造 LangGraph 配置
    except ValueError as exc:  # 非法 ID
        return JSONResponse(status_code=400, content={"error": str(exc)})  # 返回 400

    if agent_executor.get_state(config).next:  # 会话仍有待审批任务
        return JSONResponse(  # 防止状态串号
            status_code=409,  # Conflict
            content={"error": "该会话存在待审批操作，请先调用 /api/approve 处理"},  # 提示
        )  # 返回 409

    cache_key = cache_key_for(session_id, req.query)  # thread_id + query，会话级隔离
    lock_key = lock_key_for(cache_key)  # 互斥锁也随会话隔离

    def respond_from_cache(cached: object) -> StreamingResponse:
        """缓存命中：同步补写 LangGraph 状态，再返回分片 SSE，保证后续上下文连续。"""
        answer = str(cached)  # 统一转成字符串
        agent_executor.update_state(  # 把这一轮补进 checkpointer
            config,  # 同一 thread_id
            {"messages": [HumanMessage(content=req.query), AIMessage(content=answer)]},  # 用户问题 + 缓存回答
        )  # 补写结束
        return cached_stream_response(answer, session_id, req.query, background_tasks)  # 分片流式返回

    cached_answer = mock_redis.get(cache_key)  # 先查缓存（防穿透/预热命中）
    if cached_answer is not None:  # 命中缓存
        return respond_from_cache(cached_answer)  # 直接返回

    lock_token = uuid4().hex  # 本次抢锁的唯一标识，避免误删别人的锁
    acquired = mock_redis.setnx(lock_key, lock_token)  # 尝试抢锁（防击穿）
    waited_since = time.monotonic()  # 记录等待起点

    while not acquired:  # 锁被别人持有
        time.sleep(0.1)  # 等待 100ms 后重试
        cached_answer = mock_redis.get(cache_key)  # 别人可能已经生成并写入缓存
        if cached_answer is not None:  # 等待期间命中缓存
            return respond_from_cache(cached_answer)  # 直接返回
        if time.monotonic() - waited_since >= LOCK_WAIT_TIMEOUT:  # 等待超时
            return JSONResponse(status_code=503, content={"error": "服务繁忙，请稍后重试"})  # 避免无限挂起
        acquired = mock_redis.setnx(lock_key, lock_token)  # 再次抢锁

    mock_redis.set(lock_key, lock_token, ex=LOCK_TTL)  # 给锁加 TTL，防止异常时死锁

    events = agent_executor.stream(  # 抢到锁：执行原有 Agent 流程
        {"messages": [("user", req.query)]},  # 用户输入
        config=config,  # 会话配置
        stream_mode="values",  # 每次状态更新推送完整状态
    )  # 创建事件流

    def generate() -> Iterator[str]:  # SSE 生成器
        collector = StreamCollector()  # 收集最终回答与中断标记
        try:  # 流内只负责推送事件，不做任何数据库 IO
            yield from stream_events(events, config, collector)  # 转发 SSE 事件
        except ClientDisconnect:  # 前端收到 end 后主动 cancel，属于正常收尾
            logger.debug("SSE 客户端已断开，静默结束：session_id=%s", session_id)  # 只记 debug 日志
            return  # 不再向已断开的连接写任何事件，finally 仍会执行
        except Exception as exc:  # noqa: BLE001  # 流异常兜底
            logger.exception("SSE 流生成失败：session_id=%s, error=%s", session_id, exc)  # 记录异常
            if not collector.final_answer:  # 没有任何正常回答时才提示用户
                yield sse_event({  # 告知前端流异常结束
                    "type": "text",  # 以普通文本展示
                    "content": "回答生成过程中出现异常，请稍后重试。",  # 用户可读提示
                })  # 发送结束
            if not collector.ended:  # 正常 end 还没发出时才补发，避免重复
                yield sse_event({"type": "end", "content": "[DONE]"})  # 补发结束标识
        finally:  # 流结束后：写缓存 -> 释放锁 -> 注册后台落库
            answer = collector.final_answer  # 完整最终回答
            if answer and not collector.interrupted:  # 中断挂起的结果不缓存，避免绕过审批
                ttl = EMPTY_RESULT_CACHE_TTL if "未检索到" in answer else ANSWER_CACHE_TTL  # 空结果短缓存
                mock_redis.set(cache_key, answer, ex=ttl)  # 写入缓存
            mock_redis.compare_and_delete(lock_key, lock_token)  # 仅释放自己持有的锁
            background_tasks.add_task(  # 添加到 FastAPI 后台任务
                safe_persist_chat_turn,  # 安全落库包装
                session_id,  # 会话 ID
                req.query,  # 用户问题
                collector.final_answer,  # 最终回答
                collector.interrupted,  # 中断标记
            )  # 添加结束

    headers = dict(SSE_HEADERS)  # 复制 SSE 响应头
    headers["X-Thread-Id"] = session_id  # 返回会话 ID 给前端

    return StreamingResponse(  # 返回 SSE 流
        generate(),  # 生成器
        media_type="text/event-stream",  # 响应类型
        headers=headers,  # 响应头
    )  # 返回结束


# ---------------------------------------------------------------------------
# 8. 人工审批接口
# ---------------------------------------------------------------------------
@app.post("/api/approve", response_model=None)  # 可能返回 SSE 或普通 JSON
def approve(req: ApproveRequest, background_tasks: BackgroundTasks) -> StreamingResponse | dict[str, str] | JSONResponse:
    """人工审批：批准则恢复执行；拒绝则写入拒绝标记并清空挂起状态。"""
    try:  # 校验会话 ID
        config = build_config(req.thread_id)  # 构造配置
    except ValueError as exc:  # 非法 ID
        return JSONResponse(status_code=400, content={"error": str(exc)})  # 返回 400

    current_state = agent_executor.get_state(config)  # 读取图状态
    if not current_state.next:  # 没有待审批任务
        return JSONResponse(status_code=409, content={"error": "该会话没有待审批操作"})  # 返回 409

    if not req.approved:  # 用户拒绝
        pending_ids = pending_tool_call_ids(config)  # 读取待执行工具 ID
        if pending_ids:  # 有待拒绝调用
            rejections = [  # 构造拒绝消息
                ToolMessage(content=APPROVAL_REJECTED, tool_call_id=call_id)  # 同一 ID 覆盖
                for call_id in pending_ids  # 遍历
            ]  # 列表推导结束
            agent_executor.update_state(config, {"messages": rejections})  # 写入拒绝标记

        for _ in agent_executor.stream(  # 静默恢复到终点
            None,  # 沿用 checkpointer 状态
            config=config,  # 同一会话
            stream_mode="values",  # 流式模式
        ):
            pass  # 仅清理状态

        background_tasks.add_task(  # 拒绝结果也交给后台任务落库
            safe_persist_approved_answer,  # 安全更新包装
            req.thread_id,  # 会话 ID
            "已拒绝操作",  # 落库文本
        )  # 添加结束
        return {"type": "text", "content": "已拒绝操作"}  # 返回 JSON

    events = agent_executor.stream(  # 批准：从中断点恢复
        None,  # 沿用 checkpointer 状态
        config=config,  # 同一会话
        stream_mode="values",  # 流式模式
    )  # 创建事件流

    def generate() -> Iterator[str]:  # SSE 生成器
        collector = StreamCollector()  # 收集恢复后的回答
        try:  # 流内只负责推送事件
            yield from stream_events(events, config, collector)  # 转发 SSE 事件
        except ClientDisconnect:  # 前端主动 cancel，正常收尾
            logger.debug("审批 SSE 客户端已断开，静默结束：session_id=%s", req.thread_id)  # 只记 debug 日志
            return  # 不再写事件，finally 仍会执行
        except Exception as exc:  # noqa: BLE001  # 流异常兜底
            logger.exception("审批恢复 SSE 流生成失败：session_id=%s, error=%s", req.thread_id, exc)  # 记录异常
            if not collector.final_answer:  # 已有正常回答则不再追加错误尾巴
                yield sse_event({  # 告知前端流异常结束
                    "type": "text",  # 以普通文本展示
                    "content": "审批后回答生成出现异常，请稍后重试。",  # 用户可读提示
                })  # 发送结束
            if not collector.ended:  # 避免重复 end
                yield sse_event({"type": "end", "content": "[DONE]"})  # 补发结束标识
        finally:  # 只注册后台任务，绝不在此同步写库
            background_tasks.add_task(  # 添加到后台任务
                safe_persist_approved_answer,  # 安全更新包装
                req.thread_id,  # 会话 ID
                collector.final_answer,  # 最终回答
            )  # 添加结束

    return StreamingResponse(  # 返回 SSE 流
        generate(),  # 生成器
        media_type="text/event-stream",  # 响应类型
        headers=SSE_HEADERS,  # 响应头
    )  # 返回结束


# ---------------------------------------------------------------------------
# 9. 本地启动入口
# ---------------------------------------------------------------------------
if __name__ == "__main__":  # 直接运行文件时启动服务
    import uvicorn  # 局部导入，避免作为模块导入时产生副作用

    uvicorn.run(app, host="127.0.0.1", port=8000)  # 启动开发服务器
