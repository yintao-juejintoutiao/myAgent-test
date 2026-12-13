"""检索命令行入口：交互式输入提示词并打印检索结果。"""

from __future__ import annotations  # 启用延迟注解求值

import sys  # 导入 sys，用于修正模块搜索路径
from pathlib import Path  # 导入 Path，用于定位项目根目录

PROJECT_ROOT = Path(__file__).resolve().parent.parent  # 项目根目录（scripts 的上一级）
if str(PROJECT_ROOT) not in sys.path:  # 避免重复插入
    sys.path.insert(0, str(PROJECT_ROOT))  # 让脚本可以直接 import services 包

from services.search_service import NOT_FOUND_MESSAGE, search_documents_with_scores  # noqa: E402  # 导入带分数的检索函数

EXIT_COMMANDS = {"exit", "quit", "q"}  # 退出命令集合


def main() -> None:  # 命令行交互主循环
    print("检索服务已启动，输入 exit / quit / q 退出。")  # 打印启动提示
    while True:  # 循环接收用户输入
        try:  # 捕获中断与 EOF
            query = input("\n请输入提示词：").strip()  # 读取一行提示词并去掉空白
        except (EOFError, KeyboardInterrupt):  # 用户按 Ctrl+D 或 Ctrl+C
            print("\n已退出。")  # 打印退出提示
            break  # 结束循环

        if not query:  # 输入为空
            continue  # 回到循环开头重新输入
        if query.lower() in EXIT_COMMANDS:  # 输入的是退出命令
            print("已退出。")  # 打印退出提示
            break  # 结束循环

        results = search_documents_with_scores(query)  # 调用检索服务，拿到带分数的结果
        if not results:  # 没有命中
            print(NOT_FOUND_MESSAGE)  # 打印统一提示
            continue  # 继续下一轮输入
        for rank, (score, document) in enumerate(results, start=1):  # 遍历带分数的结果
            print(f"\n--- 第 {rank} 条，重排分数 {score:.4f} ---")  # 打印排名与重排分数
            print(document)  # 打印正文


if __name__ == "__main__":  # 作为脚本直接运行时
    main()  # 启动交互循环
