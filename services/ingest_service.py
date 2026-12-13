"""入库服务：按文件后缀分发 loader，统一向量化后写入 PGVector。

- .md   → 集合 rag_docs
- .xlsx → 集合 rag_docs_excel
- .pdf  → 集合 rag_docs_pdf

采用分批写入（BATCH_SIZE=100），防止一次性写入 1000 条撑爆数据库连接。
"""

from __future__ import annotations  # 启用延迟注解求值

import os  # 导入 os，用于读取环境变量
from functools import lru_cache  # 导入缓存装饰器，模型只加载一次
from pathlib import Path  # 导入 Path，用于处理文件路径
from typing import Iterator, TypeVar  # 导入泛型工具，用于分批函数

from dotenv import load_dotenv  # 导入 dotenv，用于加载 .env

BASE_DIR = Path(__file__).resolve().parent.parent  # 项目根目录（services 的上一级）
load_dotenv(BASE_DIR / ".env")  # 必须先于 huggingface 导入，否则离线与镜像配置不生效

from langchain_core.documents import Document  # noqa: E402  # 导入 Document 类型
from langchain_huggingface import HuggingFaceEmbeddings  # noqa: E402  # 导入嵌入模型
from langchain_postgres import PGVector  # noqa: E402  # 导入向量库

from loaders.excel_loader import load_and_split as load_excel  # noqa: E402  # 导入 Excel 加载器
from loaders.markdown_loader import load_and_split as load_markdown  # noqa: E402  # 导入 Markdown 加载器
from loaders.pdf_loader import load_and_split as load_pdf  # noqa: E402  # 导入 PDF 加载器

DATABASE_URL = os.getenv(  # 读取数据库连接串
    "DATABASE_URL",  # 优先使用 .env 配置
    "postgresql+psycopg://postgres:123456@localhost:5432/agent_db",  # 兜底地址
)  # 读取结束
EMBEDDING_MODEL = "BAAI/bge-small-zh-v1.5"  # 统一使用的嵌入模型
BATCH_SIZE = 100  # 每批写入条数
COLLECTION_BY_SUFFIX = {".md": "rag_docs", ".xlsx": "rag_docs_excel", ".pdf": "rag_docs_pdf"}  # 后缀到集合名的映射
LOADER_BY_SUFFIX = {".md": load_markdown, ".xlsx": load_excel, ".pdf": load_pdf}  # 后缀到加载函数的映射

_T = TypeVar("_T")  # 泛型变量，用于分批函数


def _batched(items: list[_T], size: int) -> Iterator[list[_T]]:  # 把列表切成指定大小的批次
    for start in range(0, len(items), size):  # 按步长遍历起始下标
        yield items[start : start + size]  # 产出当前批次


@lru_cache(maxsize=1)  # 进程内只加载一次模型
def get_embeddings() -> HuggingFaceEmbeddings:  # 创建嵌入模型实例
    return HuggingFaceEmbeddings(  # 实例化模型
        model_name=EMBEDDING_MODEL,  # 指定模型名称
        model_kwargs={"device": "cpu"},  # 固定 CPU
        encode_kwargs={"normalize_embeddings": True},  # 归一化，匹配余弦距离
    )  # 实例创建结束


def get_loader(file_path: str | Path):  # 根据文件后缀选择对应加载器
    suffix = Path(file_path).suffix.lower()  # 取小写后缀
    if suffix not in LOADER_BY_SUFFIX:  # 判断后缀是否支持
        raise ValueError(f"不支持的文件类型：{suffix}，目前支持 {list(LOADER_BY_SUFFIX)}")  # 抛出明确错误
    return LOADER_BY_SUFFIX[suffix]  # 返回加载函数


def ingest_file(file_path: str | Path, collection_name: str | None = None) -> int:  # 统一调度：入库单个文件
    path = Path(file_path)  # 转成 Path 对象
    loader = get_loader(path)  # 按后缀选择加载器
    documents: list[Document] = loader(path)  # 调用 loader 获取 Document 列表
    if not documents:  # 没有解析出任何内容
        print(f"[跳过] {path.name} 未解析出任何文档")  # 提示用户
        return 0  # 返回零条

    suffix = path.suffix.lower()  # 取文件后缀
    collection = collection_name or COLLECTION_BY_SUFFIX.get(suffix, "rag_docs")  # 确定集合名
    embeddings = get_embeddings()  # 获取嵌入模型单例
    dimension = len(embeddings.embed_query("维度探测"))  # 探测向量维度

    store = PGVector(  # 创建向量库实例
        embeddings=embeddings,  # 绑定嵌入模型
        connection=DATABASE_URL,  # 数据库连接串
        collection_name=collection,  # 按文件类型写入不同集合
        embedding_length=dimension,  # 向量维度
        use_jsonb=True,  # 元数据用 JSONB
        create_extension=True,  # 缺少 vector 扩展时自动创建
    )  # 实例创建结束

    total = 0  # 累计写入条数
    batches = list(_batched(documents, BATCH_SIZE))  # 预先切好批次
    print(f"[入库] {path.name} → 集合 {collection}，共 {len(documents)} 条，分 {len(batches)} 批写入")  # 打印计划
    for batch_no, batch in enumerate(batches, start=1):  # 逐批写入
        ids = store.add_documents(batch)  # 写入当前批次
        total += len(ids)  # 累加条数
        print(f"  批次 {batch_no}/{len(batches)}：写入 {len(ids)} 条，累计 {total}/{len(documents)}")  # 进度
    print(f"[完成] {path.name} 写入 {total} 条")  # 打印结果
    return total  # 返回写入条数


def ingest_files(file_paths: list[str | Path]) -> int:  # 批量入库，返回总条数
    total = 0  # 累计条数
    for path in file_paths:  # 遍历文件列表
        total += ingest_file(path)  # 逐个入库
    return total  # 返回总条数
