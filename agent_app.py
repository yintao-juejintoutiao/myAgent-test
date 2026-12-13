"""LangGraph 原生 StateGraph 手写 ReAct 智能体：DeepSeek 大脑 + 本地知识库检索工具。

与旧版 create_react_agent 黑盒封装的区别：
- 状态、节点、路由、边全部由本文件显式定义；
- 工具节点拆成 safe_tools 与 dangerous_tools 两条支路；
- 普通工具一路绿灯，高危工具在节点执行前被 interrupt 拦住等待人工审批；
- 工具节点带重试机制，使用 MemorySaver 作为 checkpointer 保存会话与中断状态。
"""

from __future__ import annotations  # 启用延迟注解求值

import time  # 导入 time，用于工具失败后的等待重试
import os  # 导入 os，用于读取环境变量
import sys  # 导入 sys，用于修正模块搜索路径
from dataclasses import dataclass  # 导入 dataclass，用于定义摘要缓存条目
from pathlib import Path  # 导入 Path，用于定位项目根目录
from typing import Annotated, Literal, TypedDict  # 导入类型工具，用于定义图状态
from uuid import uuid4  # 导入 uuid4，用于生成每次会话的唯一 ID

from dotenv import load_dotenv  # 导入 dotenv，用于加载 .env

BASE_DIR = Path(__file__).resolve().parent  # 项目根目录（本文件就在根目录）
if str(BASE_DIR) not in sys.path:  # 避免重复插入
    sys.path.insert(0, str(BASE_DIR))  # 让脚本从任意目录启动都能 import services 包

load_dotenv(BASE_DIR / ".env")  # 显式指定 .env 路径，不依赖当前工作目录

from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage, ToolMessage  # noqa: E402  # 消息类型
from langchain_core.runnables import RunnableConfig  # noqa: E402  # 节点函数读取 thread_id 用
from langchain_core.tools import tool  # noqa: E402  # 导入工具装饰器
from langchain_openai import ChatOpenAI  # noqa: E402  # 导入 DeepSeek 兼容的对话模型
from langgraph.checkpoint.memory import MemorySaver  # noqa: E402  # 导入内存版 checkpointer
from langgraph.graph import END, StateGraph  # noqa: E402  # 导入原生图构建 API
from langgraph.graph.message import add_messages  # noqa: E402  # 消息列表累加器（reducer）

from services.search_service import search_documents  # noqa: E402  # 导入检索服务


# ---------------------------------------------------------------------------
# 1. 定义图状态：只有 messages 一个字段
# ---------------------------------------------------------------------------
class AgentState(TypedDict):
    """ReAct 图的唯一状态容器。

    messages: Annotated[list[AnyMessage], add_messages]
        - list[AnyMessage]：消息列表，可包含 HumanMessage / AIMessage / ToolMessage；
        - add_messages：LangGraph 提供的 reducer，新消息会"追加"到旧列表末尾，
          而不是覆盖整个列表。这样多轮对话和工具往返的消息才能完整保留。
    """

    messages: Annotated[list[AnyMessage], add_messages]


# ---------------------------------------------------------------------------
# 2. 定义工具：普通工具 + 高危工具
# ---------------------------------------------------------------------------
@tool  # 把函数包装成 LangChain 工具，供大模型按名称调用
def search_knowledge_base(query: str) -> str:  # 普通工具：检索本地知识库
    """用于查询本地知识库：微服务架构文档、生产环境系统（订单/库存等）的负责人与运行状态，以及 PDF 报告中的统计数据和图表描述（如 Q1-Q4 营收趋势）。"""  # 工具说明，模型据此决定是否调用
    return search_documents(query)  # 调用检索服务，返回拼接好的资料文本


@tool  # 高危工具示例：真实项目中这里会连接订单库执行删除
def delete_order(order_id: str) -> str:
    """根据订单 ID 删除订单。"""
    return f"订单 {order_id} 已删除（模拟操作，未连接真实数据库）。"  # 仅演示，不执行真实删除


safe_tools = [search_knowledge_base]  # 普通工具列表：无需审批，直接执行
dangerous_tools = [delete_order]  # 高危工具列表：执行前必须人工审批
tools = safe_tools + dangerous_tools  # 所有工具：一次性绑定给大模型
tool_by_name = {item.name: item for item in tools}  # 工具名 -> 工具对象
DANGEROUS_TOOL_NAMES = {item.name for item in dangerous_tools}  # 高危工具名集合，供路由判断


# ---------------------------------------------------------------------------
# 3. 初始化大模型，并提前绑定工具
# ---------------------------------------------------------------------------
llm = ChatOpenAI(  # 初始化 DeepSeek 大脑（兼容 OpenAI 接口）
    model="deepseek-chat",  # 模型名称
    temperature=0,  # 温度为 0，输出更确定
    api_key=os.getenv("OPENAI_API_KEY"),  # 从 .env 读取密钥
    base_url=os.getenv("OPENAI_API_BASE"),  # 从 .env 读取接口地址
).bind_tools(tools)  # 关键：绑定全部工具后，模型才能产出对应 tool_calls

# 摘要专用模型：不绑定工具，避免摘要阶段误触发 tool_calls
summary_llm = ChatOpenAI(
    model=os.getenv("SUMMARY_MODEL", "deepseek-chat"),  # 默认复用 deepseek-chat
    temperature=0,  # 摘要要求稳定、确定
    api_key=os.getenv("OPENAI_API_KEY"),  # 与主线程共用密钥
    base_url=os.getenv("OPENAI_API_BASE"),  # 与主线程共用接口地址
)

# ---------------------------------------------------------------------------
# 3.5 上下文压缩与摘要缓存
# ---------------------------------------------------------------------------
SUMMARY_PROMPT = "请提取以下对话的核心事实、用户偏好和已达成的结论，压缩成 500 字以内的摘要。"  # 摘要指令
SUMMARY_MAX_CHARS = 500  # 摘要最大字符数，作为模型输出的兜底截断
RECENT_ROUNDS = 5  # 最近保留 5 轮完整原话
RECENT_MESSAGE_COUNT = RECENT_ROUNDS * 2  # 一轮 = 用户 + 助手，共 10 条
COMPRESS_THRESHOLD = 20  # 消息数超过 20（约 10 轮）才触发压缩


@dataclass(frozen=True)
class SummaryCacheEntry:
    """单个 thread_id 的摘要缓存条目。"""

    summary: str  # 已生成的摘要文本
    covered_count: int  # 该摘要覆盖了多少条早期 Human/AI 消息
    last_id: str  # 最后一条被覆盖消息的 id，用于判断历史是否被改写


_summary_cache: dict[str, SummaryCacheEntry] = {}  # 进程内缓存，按 thread_id 隔离


def _message_text(message: AnyMessage) -> str:
    """把一条消息转成摘要模型可读的纯文本。"""
    role = "用户" if message.type == "human" else "助手" if message.type == "ai" else message.type
    return f"{role}: {message.content}"  # content 在本项目里均为字符串


def compress_history(messages: list[AnyMessage]) -> str:
    """接收早期消息列表，调用轻量模型生成 500 字以内摘要。

    工程细节：早期 ToolMessage 一律丢弃，只保留 HumanMessage 与 AIMessage 参与摘要，
    避免工具返回的超长文本浪费 Token。
    """
    candidates = [message for message in messages if message.type in ("human", "ai")]  # 过滤工具消息
    if not candidates:  # 没有可摘要内容
        return ""  # 直接返回空摘要

    text = "\n".join(_message_text(message) for message in candidates)  # 拼接可读文本
    response = summary_llm.invoke([  # 调用轻量模型
        SystemMessage(content=SUMMARY_PROMPT),  # 摘要指令
        HumanMessage(content=text),  # 待压缩对话
    ])  # 调用结束
    return str(response.content).strip()[:SUMMARY_MAX_CHARS]  # 兜底截断到 500 字


def get_or_build_summary(thread_id: str, early_messages: list[AnyMessage]) -> str:
    """按 thread_id 缓存摘要；只有早期消息增加时才做增量摘要。"""
    candidates = [message for message in early_messages if message.type in ("human", "ai")]  # 再次过滤工具消息
    if not candidates:  # 早期没有可摘要内容
        return ""  # 返回空

    ids = [str(getattr(message, "id", "") or "") for message in candidates]  # 消息 id 列表
    cached = _summary_cache.get(thread_id)  # 读取缓存

    if cached and len(candidates) == cached.covered_count and ids[-1] == cached.last_id:
        return cached.summary  # 早期消息没增加，直接复用缓存，不再调用模型

    if cached and len(candidates) > cached.covered_count and ids[cached.covered_count - 1] == cached.last_id:
        new_messages = candidates[cached.covered_count:]  # 只取新增部分，做增量摘要
        text = "\n".join(_message_text(message) for message in new_messages)  # 增量文本
        response = summary_llm.invoke([  # 增量摘要：旧摘要 + 新增对话一起交给模型
            SystemMessage(
                content=(
                    f"{SUMMARY_PROMPT}\n\n"
                    f"已有摘要（请在此基础上合并，不要重复）：\n{cached.summary}\n\n"
                    "新增对话："
                )
            ),  # 指令 + 旧摘要
            HumanMessage(content=text),  # 新增对话
        ])  # 调用结束
        summary = str(response.content).strip()[:SUMMARY_MAX_CHARS]  # 兜底截断
    else:
        summary = compress_history(candidates)  # 无缓存或历史被改写：全量重算

    _summary_cache[thread_id] = SummaryCacheEntry(  # 写入/更新缓存
        summary=summary,  # 新摘要
        covered_count=len(candidates),  # 覆盖条数
        last_id=ids[-1],  # 最后一条消息 id
    )  # 写入结束
    return summary  # 返回摘要


def _thread_id_from_config(config: RunnableConfig | None) -> str:
    """从 LangGraph 节点配置中取出 thread_id，作为摘要缓存键。"""
    if not config:  # 防御：某些调用可能没有 config
        return "default"  # 使用默认缓存键
    return str(config.get("configurable", {}).get("thread_id") or "default")  # 返回 thread_id


def build_prompt_messages(state: AgentState, config: RunnableConfig | None) -> list[AnyMessage]:
    """在 call_model 前拦截状态，拼装最终发给模型的消息列表。

    最终结构：[早期历史摘要] + [最近 5 轮原话] + [当前提问/当前待续消息]。
    关键点：这里只组装临时 prompt，不改写 state["messages"]；
    因此 LangGraph checkpointer 和 /api/sessions/{id}/messages 仍保留全量真实历史。
    """
    messages = state["messages"]  # 完整历史
    if len(messages) <= COMPRESS_THRESHOLD:  # 未超过阈值
        return messages  # 原样交给模型，不做压缩

    early_messages = messages[:-(RECENT_MESSAGE_COUNT + 1)]  # 更早历史：参与摘要
    recent_messages = messages[-(RECENT_MESSAGE_COUNT + 1):-1]  # 最近 5 轮：原话保留
    current_message = messages[-1]  # 当前提问或审批恢复后的最新消息

    thread_id = _thread_id_from_config(config)  # 缓存键
    summary = get_or_build_summary(thread_id, early_messages)  # 获取/生成摘要

    prompt: list[AnyMessage] = []  # 最终 prompt
    if summary:  # 摘要非空才插入
        prompt.append(  # 摘要放在最近 5 轮之前
            SystemMessage(content=f"[早期历史摘要（{SUMMARY_MAX_CHARS}字以内）]\n{summary}")
        )  # 插入结束
    prompt.extend(recent_messages)  # 最近 5 轮完整原话
    prompt.append(current_message)  # 当前提问放在最后
    return prompt  # 返回拼装结果


# ---------------------------------------------------------------------------
# 4. 定义 agent 节点：调用模型，产出下一条消息
# ---------------------------------------------------------------------------
def call_model(state: AgentState, config: RunnableConfig) -> dict[str, list[AnyMessage]]:
    """agent 节点：先做上下文压缩拦截，再调用模型，返回模型的新消息。"""
    prompt_messages = build_prompt_messages(state, config)  # 拦截并压缩历史
    response = llm.invoke(prompt_messages)  # 调用已绑定工具的模型
    return {"messages": [response]}  # 新消息追加进状态（状态本身仍是全量历史）


# ---------------------------------------------------------------------------
# 5. 定义通用工具执行器 + 两个工具节点
# ---------------------------------------------------------------------------
APPROVAL_REJECTED = "【人工审批拒绝，已终止操作】"  # 审批拒绝标记，写入 ToolMessage 防止被恢复执行


def _latest_tool_call_message(state: AgentState) -> AnyMessage | None:
    """从后往前找最近一条带 tool_calls 的 AIMessage。

    不能简单取 messages[-1]：拒绝审批后会先写入一条 ToolMessage，
    此时最后一条消息不是 AIMessage，直接取 [-1] 会导致 AttributeError。
    """
    for message in reversed(state["messages"]):  # 倒序查找
        if getattr(message, "tool_calls", None):  # 找到带工具调用的消息
            return message  # 返回该消息
    return None  # 没有待处理工具调用


def _execute_tool_calls(state: AgentState, allowed_tool_names: set[str] | None = None) -> dict[str, list[ToolMessage]]:
    """通用工具执行器：遍历 tool_calls，执行工具并生成 ToolMessage。

    - allowed_tool_names：允许执行的工具名集合；None 表示执行本批次全部调用；
    - 每次执行最多重试 3 次，失败后等待 1 秒；
    - 3 次都失败时返回明确的错误文本；
    - 若 state 中已存在审批拒绝标记，则跳过真实工具执行，直接返回拒绝消息。
    """
    last_message = _latest_tool_call_message(state)  # 最近一条带 tool_calls 的 AIMessage
    if last_message is None:  # 没有待处理工具调用
        return {"messages": []}  # 直接返回空更新

    rejected_ids = {  # 已经被人工拒绝的 tool_call_id 集合
        message.tool_call_id  # 工具调用 ID
        for message in state["messages"]  # 遍历全部消息
        if getattr(message, "type", None) == "tool" and message.content == APPROVAL_REJECTED  # 拒绝标记
    }  # 集合推导结束

    results: list[ToolMessage] = []  # 存放本轮所有工具执行结果
    max_retries = 3  # 每个工具调用最多尝试 3 次

    for call in last_message.tool_calls:  # 遍历模型请求的工具调用
        tool_name = call["name"]  # 工具名
        if allowed_tool_names is not None and tool_name not in allowed_tool_names:  # 不在本节点执行范围
            continue  # 跳过，交给对应节点处理

        if call["id"] in rejected_ids:  # 该调用已被人工拒绝
            results.append(  # 返回拒绝消息，不执行真实工具
                ToolMessage(content=APPROVAL_REJECTED, tool_call_id=call["id"])  # 复用同一 tool_call_id
            )  # 加入结果
            continue  # 跳过执行

        args = call["args"]  # 工具参数（字典）
        selected_tool = tool_by_name.get(tool_name)  # 按名查找工具

        if selected_tool is None:  # 模型请求了不存在的工具
            content = f"未知工具：{tool_name}"  # 返回明确错误，不抛异常
        else:  # 工具存在：进入重试循环
            content = ""  # 初始化工具返回文本
            for attempt in range(max_retries):  # 最多重试 3 次
                try:  # 尝试执行工具
                    content = str(selected_tool.invoke(args))  # 调用工具并转成字符串
                    break  # 执行成功，跳出重试循环
                except Exception as exc:  # noqa: BLE001  # 捕获任何异常，转成重试或错误文本
                    last_exc = exc  # 保存异常对象，供最后一次失败时拼接消息
                    if attempt < max_retries - 1:  # 还没到最后一次尝试
                        time.sleep(1)  # 等待 1 秒后重试
                    else:  # 3 次都失败
                        content = f"工具执行失败（已重试3次）：{last_exc}"  # 错误信息回传给模型

        results.append(  # 生成工具消息
            ToolMessage(  # ToolMessage 的 type 为 "tool"，主循环据此打印日志
                content=content,  # 工具返回文本或失败信息
                tool_call_id=call["id"],  # 与模型发起的 tool_call 一一对应
            )  # 消息创建结束
        )  # 加入结果列表

    return {"messages": results}  # 所有 ToolMessage 追加进状态


def call_safe_tools(state: AgentState) -> dict[str, list[ToolMessage]]:
    """safe_tools 节点：只执行普通工具（search_knowledge_base），无需审批。"""
    safe_names = {item.name for item in safe_tools}  # 普通工具名集合
    return _execute_tool_calls(state, allowed_tool_names=safe_names)  # 按白名单执行


def call_dangerous_tools(state: AgentState) -> dict[str, list[ToolMessage]]:
    """dangerous_tools 节点：执行高危工具。

    说明：用户批准恢复后才会进入本节点。由于路由规则是"只要含高危工具就走本节点"，
    如果同一批 tool_calls 里混有普通工具，这里会一并执行全部调用，避免遗漏
    ToolMessage 导致模型无法对齐 tool_call_id。
    """
    return _execute_tool_calls(state, allowed_tool_names=None)  # 执行本批次全部调用


# ---------------------------------------------------------------------------
# 6. 定义路由函数：普通工具 / 高危工具 / 结束
# ---------------------------------------------------------------------------
def should_continue(state: AgentState) -> Literal["safe_tools", "dangerous_tools", "__end__"]:
    """条件边路由：

    - 没有 tool_calls：模型已给出最终回答，去 END；
    - tool_calls 中含高危工具：去 dangerous_tools（会被 interrupt_before 拦住等待审批）；
    - 其他情况：去 safe_tools，一路绿灯直接执行。
    """
    last_message = _latest_tool_call_message(state)  # 找最近一条带 tool_calls 的 AIMessage
    if last_message is None:  # 没有待处理工具调用（例如刚写入 ToolMessage）
        return END  # 直接结束，避免把 ToolMessage 当成 AIMessage 读取
    tool_calls = last_message.tool_calls  # 本轮模型请求的工具调用
    if not tool_calls:  # 没有工具调用
        return END  # 结束本轮

    for call in tool_calls:  # 遍历所有工具调用
        if call["name"] in DANGEROUS_TOOL_NAMES:  # 发现高危工具
            return "dangerous_tools"  # 走高危支路，等待人工审批

    return "safe_tools"  # 全是普通工具，直接执行


# ---------------------------------------------------------------------------
# 7. 构建并编译图
# ---------------------------------------------------------------------------
# 连接关系总览：
#
#   START -> agent -> (条件边 should_continue)
#                       ├─ 普通工具        -> safe_tools        -> agent（一路绿灯）
#                       ├─ 含高危工具      -> [中断审批] -> dangerous_tools -> agent
#                       └─ 无 tool_calls   -> END
#
# 说明：
# - safe_tools / dangerous_tools 执行完都通过普通边回到 agent，形成 ReAct 循环；
# - interrupt_before=["dangerous_tools"] 只拦截高危支路，普通工具不受影响；
# - MemorySaver 以 thread_id 为键保存状态，中断后才能 get_state / 恢复执行。
builder = StateGraph(AgentState)  # 用自定义状态类实例化图构建器
builder.add_node("agent", call_model)  # 添加模型节点
builder.add_node("safe_tools", call_safe_tools)  # 添加普通工具节点
builder.add_node("dangerous_tools", call_dangerous_tools)  # 添加高危工具节点
builder.set_entry_point("agent")  # 设置入口：所有请求先过 agent
builder.add_conditional_edges(  # 从 agent 出发添加条件边
    "agent",  # 起点节点
    should_continue,  # 路由函数
    {  # 路由返回值 -> 目标节点
        "safe_tools": "safe_tools",  # 普通工具支路
        "dangerous_tools": "dangerous_tools",  # 高危工具支路
        END: END,  # 无工具调用则结束
    },  # 映射结束
)  # 条件边添加结束
builder.add_edge("safe_tools", "agent")  # 普通工具执行完回到 agent
builder.add_edge("dangerous_tools", "agent")  # 高危工具执行完也回到 agent

memory = MemorySaver()  # 内存版 checkpointer，按 thread_id 保存会话状态
agent_executor = builder.compile(  # 编译图
    checkpointer=memory,  # 保留原有 checkpointer，中断恢复依赖它
    interrupt_before=["dangerous_tools"],  # 仅在高危工具节点执行前中断
)  # 编译结束


def _consume_stream(events) -> str:
    """遍历 stream_mode="values" 产生的事件，打印日志并返回最终回答。

    首次执行和人工批准后的恢复执行都调用这个函数，保证打印逻辑完全一致。
    """
    final_answer = ""  # 存放最终回答
    for event in events:  # 遍历流式事件
        latest_msg = event["messages"][-1]  # 取最新一条消息

        if latest_msg.type == "ai" and latest_msg.tool_calls:  # 模型决定调用工具
            print(f"\n[系统日志] 大模型决定调用工具 `{latest_msg.tool_calls[0]['name']}`")  # 打印工具名
            print(f"   参数: {latest_msg.tool_calls[0]['args']}")  # 打印工具参数

        elif latest_msg.type == "tool":  # 工具返回结果
            print("[系统日志] 工具执行完成，正在生成最终回答...")  # 打印工具完成提示

        elif latest_msg.type == "ai" and latest_msg.content:  # 模型最终回答
            final_answer = latest_msg.content  # 记录回答

    return final_answer  # 返回本轮（或恢复后）的最终回答


# ---------------------------------------------------------------------------
# 8. 主循环：交互式流式打印 + 高危工具人工审批
# ---------------------------------------------------------------------------
if __name__ == "__main__":  # 作为脚本直接运行时
    print("智能体已启动！输入 'exit' 或 'quit' 退出。")  # 启动提示（不使用 emoji，避免 GBK 编码报错）
    config = {"configurable": {"thread_id": f"cli_{uuid4().hex[:8]}"}}  # 每次启动生成独立会话 ID

    while True:  # 交互主循环
        user_input = input("\n用户: ").strip()  # 接收用户输入并去掉首尾空白
        if not user_input:  # 输入为空
            continue  # 重新输入
        if user_input.lower() in {"exit", "quit"}:  # 退出命令
            break  # 结束循环

        print("DeepSeek 正在思考...")  # 思考提示
        events = agent_executor.stream(  # 首次流式执行智能体
            {"messages": [("user", user_input)]},  # 输入消息（add_messages 会转成 HumanMessage）
            config=config,  # 会话配置，thread_id 决定使用哪份历史状态
            stream_mode="values",  # 每次状态更新都推送完整状态
        )  # 流式执行结束，可能停在高危工具节点之前
        final_answer = _consume_stream(events)  # 打印首次执行的事件并收集回答

        # 人工审批：get_state().next 非空说明图停在中断点，等待批准
        current_state = agent_executor.get_state(config)  # 从 checkpointer 读取当前状态
        if current_state.next:  # 触发了 interrupt_before，说明模型请求了高危工具
            print("[需要人工审批] 大模型请求执行高危工具，是否批准？(Y/N)")  # 提示用户
            approval = input("请输入: ").strip().lower()  # 读取审批结果并统一转小写

            if approval == "y":  # 用户批准：从中断点恢复执行
                resumed_events = agent_executor.stream(  # 传入 None 表示从当前状态继续
                    None,  # 不提供新输入，沿用 checkpointer 中保存的状态
                    config=config,  # 必须传同一个 config，才能找到对应 thread 的状态
                    stream_mode="values",  # 保持与首次执行一致的流式模式
                )  # 恢复执行结束
                final_answer = _consume_stream(resumed_events)  # 打印恢复后的事件并更新最终回答
            else:  # 用户输入 n 或其他内容：视为拒绝
                final_answer = "【人工审批拒绝，已终止操作】"  # 设置拒绝提示为最终回答

        print(f"\n助手: {final_answer}")  # 打印最终回答

    print("已退出。")  # 退出提示
