"""端到端测试：复用 agent_app.py 的 ReAct Agent，验证 Excel + PDF 混合检索。"""

from __future__ import annotations

import sys
from pathlib import Path
from uuid import uuid4

BASE_DIR = Path(__file__).resolve().parent  # 项目根目录
if str(BASE_DIR) not in sys.path:  # 保证从任意目录启动都能 import 项目模块
    sys.path.insert(0, str(BASE_DIR))

from agent_app import agent_executor  # noqa: E402  # 复用与命令行入口完全相同的 Agent

QUESTIONS = [  # 待验证的两个问题
    ("A", "请问生产环境的订单服务，它的负责人是谁？当前状态怎么样？"),
    ("B", "Q1 到 Q4 的营收趋势是什么样的？"),
]


def main() -> None:
    config = {"configurable": {"thread_id": f"test_{uuid4().hex[:8]}"}}  # 独立会话 ID

    for label, question in QUESTIONS:  # 逐个提问
        print(f"\n问题{label}：{question}")
        print("-" * 70)

        final_answer = ""  # 最终回答
        events = agent_executor.stream(  # 与 agent_app.py 完全一致的流式调用
            {"messages": [("user", question)]},
            config=config,
            stream_mode="values",
        )
        for event in events:  # 遍历流式事件
            latest_msg = event["messages"][-1]

            if latest_msg.type == "ai" and latest_msg.tool_calls:  # 工具调用
                call = latest_msg.tool_calls[0]
                print(f"[系统日志] 调用工具 {call['name']}，参数：{call['args']}")

            elif latest_msg.type == "tool":  # 工具返回
                preview = str(latest_msg.content)[:300].replace("\n", " ")
                print(f"[系统日志] 检索返回预览：{preview} ...")

            elif latest_msg.type == "ai" and latest_msg.content:  # 最终回答
                final_answer = latest_msg.content

        print(f"\n助手：{final_answer}")  # 打印最终回答
        print("=" * 70)


if __name__ == "__main__":
    main()
