"""文档加载器包：不同文件类型统一暴露 load_and_split(file_path) 接口。"""

from loaders.excel_loader import load_and_split as load_excel  # noqa: F401  # 导入 Excel 加载器
from loaders.markdown_loader import load_and_split as load_markdown  # noqa: F401  # 导入 Markdown 加载器
from loaders.pdf_loader import load_and_split as load_pdf  # noqa: F401  # 导入 PDF 加载器

__all__ = ["load_excel", "load_markdown", "load_pdf"]  # 对外暴露的加载函数列表
