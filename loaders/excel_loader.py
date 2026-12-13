"""Excel 文档加载器：按行遍历，把表头与值拼成自然语言（不使用文本分割器硬切）。

策略：
- 若 Excel 含「综合描述」列（已拼好的自然语言），直接作为 page_content；
- 否则按「列名：值，列名：值。」的格式现场拼接；
- 该行的原始数据（除「综合描述」外）存入 metadata，便于命中后溯源。
"""

import json  # 导入 json，用于把行数据转成 JSON 安全的字典
from pathlib import Path  # 导入 Path，用于处理文件路径

import pandas as pd  # 导入 pandas，用于读取 Excel
from langchain_core.documents import Document  # 导入 Document 类型

FILE_TYPE = "xlsx"  # 文件类型标记
PREFORMATTED_COLUMN = "综合描述"  # 已拼好的自然语言列名，不重复拼接


def _to_text(value: object) -> str:  # 把单元格值转成干净的字符串
    if value is None:  # None 直接视为空
        return ""  # 返回空串
    try:  # pd.isna 对某些类型可能抛异常
        if pd.isna(value):  # 判断 NaN / NaT / None
            return ""  # 空值返回空串
    except (TypeError, ValueError):  # 非标量类型跳过判空
        pass  # 继续下面的转换
    if isinstance(value, float) and value.is_integer():  # 整数被读成浮点时
        return str(int(value))  # 转成整数字符串，避免 1.0
    return str(value).strip()  # 其他类型转成字符串并去空白


def load_and_split(file_path: str | Path) -> list[Document]:  # 统一接口：读取 Excel，逐行生成 Document
    path = Path(file_path)  # 转成 Path 对象
    if not path.is_file():  # 检查文件是否存在
        raise FileNotFoundError(f"找不到待导入文件：{path}")  # 文件不存在时报错

    dataframe = pd.read_excel(path)  # 用 pandas 读取 Excel 第一个工作表
    documents: list[Document] = []  # 存放生成的文档列表
    has_preformatted = PREFORMATTED_COLUMN in dataframe.columns  # 是否已有拼好的自然语言列

    for row_index, row in dataframe.iterrows():  # 逐行遍历，绝不硬切文本
        if row.isna().all():  # 跳过全空行
            continue  # 进入下一行

        # 构造自然语言正文：优先用现成的「综合描述」列
        content = ""  # 初始化正文
        if has_preformatted:  # 存在预拼好的列
            content = _to_text(row[PREFORMATTED_COLUMN])  # 直接取该列值作为正文

        # 排除「综合描述」列后的其余字段，用于拼接兜底与 metadata
        source_row = row.drop(labels=[PREFORMATTED_COLUMN], errors="ignore")  # 删除预拼好的列
        parts = [  # 构造「列名：值」片段列表
            f"{column}：{_to_text(value)}"  # 单个片段
            for column, value in source_row.items()  # 遍历每个单元格
            if _to_text(value)  # 忽略空值单元格
        ]  # 列表推导结束
        if not content:  # 没有预拼好的正文
            content = "，".join(parts) + "。"  # 按列名+值现场拼接
        if not parts and not content:  # 该行没有任何有效内容
            continue  # 跳过

        # 原始行数据（JSON 安全），排除「综合描述」列
        row_data = json.loads(source_row.to_json(date_format="iso"))  # 转成 JSON 安全字典
        metadata = {  # 构造元数据
            "source": path.name,  # 来源文件名
            "file_type": FILE_TYPE,  # 文件类型
            "row_index": int(row_index) + 1,  # Excel 数据行号（从 1 开始）
            "row_data": row_data,  # 原始行数据，除去「综合描述」，便于溯源
        }  # 元数据结束
        document = Document(page_content=content, metadata=metadata)  # 每行一个 Document
        document.id = f"{path.name}:row:{int(row_index) + 1}"  # 稳定 ID，重复入库走 upsert
        documents.append(document)  # 加入结果列表

    return documents  # 返回文档列表
