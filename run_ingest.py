"""数据入库测试入口：默认入库 Markdown、Excel、PDF，也可传参只入库指定文件。

用法：
    python run_ingest.py                    # 入库全部三个样例文件
    python run_ingest.py mock_report.pdf    # 只入库 PDF
"""

from __future__ import annotations

import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent  # 项目根目录
if str(BASE_DIR) not in sys.path:  # 保证从任意目录启动都能 import services
    sys.path.insert(0, str(BASE_DIR))

from services.ingest_service import ingest_files  # noqa: E402

DEFAULT_FILES = ["test.md", "mock_data.xlsx", "mock_report.pdf"]  # 默认入库清单


def main() -> None:
    names = sys.argv[1:] or DEFAULT_FILES  # 有命令行参数则只处理指定文件
    paths = [Path(name) if Path(name).is_absolute() else BASE_DIR / name for name in names]
    print(f"开始入库：{[path.name for path in paths]}")
    total = ingest_files(paths)
    print(f"全部入库完成，本次共写入 {total} 条文档。")


if __name__ == "__main__":
    main()