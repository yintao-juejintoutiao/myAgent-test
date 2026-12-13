"""Markdown 文档加载器：按标题切大块、递归细切，并把章节标题拼回正文开头。"""

from pathlib import Path  # 导入 Path，用于处理文件路径

from langchain_community.document_loaders import TextLoader  # 导入文本加载器，读取本地 Markdown
from langchain_core.documents import Document  # 导入 Document 类型，表示切分后的片段
from langchain_text_splitters import MarkdownHeaderTextSplitter  # 导入按标题切分的切分器
from langchain_text_splitters import RecursiveCharacterTextSplitter  # 导入递归字符切分器

HEADERS_TO_SPLIT_ON = [("#", "h1"), ("##", "h2")]  # 按一级、二级标题切分，标题写入 h1/h2 元数据
HEADER_METADATA_KEYS = ["h1", "h2"]  # 需要拼回正文的标题元数据键，一级在前
CHUNK_SIZE = 300  # 细切阶段每块最大字符数
CHUNK_OVERLAP = 50  # 相邻块重叠字符数
SEPARATORS = ["\n## ", "\n### ", "\n\n", "\n", "。", "！", "？", ""]  # 细切分隔符优先级


def load_and_split(file_path: str | Path) -> list[Document]:  # 统一接口：读取 Markdown 并返回文档片段列表
    path = Path(file_path)  # 转成 Path 对象，兼容字符串与 Path 入参
    if not path.is_file():  # 检查文件是否存在
        raise FileNotFoundError(f"找不到待导入文件：{path}")  # 文件不存在时立即报错

    documents = TextLoader(str(path), encoding="utf-8").load()  # 以 UTF-8 读取 Markdown 文本
    markdown_text = "\n".join(doc.page_content for doc in documents)  # 合并成完整字符串供标题切分器使用

    header_splitter = MarkdownHeaderTextSplitter(  # 第一步：按标题切分语义大块
        headers_to_split_on=HEADERS_TO_SPLIT_ON,  # 指定标题级别与元数据键名
        strip_headers=True,  # 从正文移除标题行，避免与稍后拼回的标题重复
    )  # 参数结束
    header_chunks = header_splitter.split_text(markdown_text)  # 得到携带章节元数据的块

    splitter = RecursiveCharacterTextSplitter(  # 第二步：递归细切
        chunk_size=CHUNK_SIZE,  # 每块最大字符数
        chunk_overlap=CHUNK_OVERLAP,  # 重叠字符数
        separators=SEPARATORS,  # 分隔符优先级
        add_start_index=True,  # 记录片段在大块中的起始位置
    )  # 参数结束
    chunks = splitter.split_documents(header_chunks)  # 细切并继承标题元数据

    for index, chunk in enumerate(chunks):  # 遍历每个片段
        header_text = " / ".join(  # 把各级标题拼成一个字符串
            str(chunk.metadata[key])  # 转成字符串防止类型错误
            for key in HEADER_METADATA_KEYS  # 按一级、二级顺序遍历
            if chunk.metadata.get(key)  # 跳过空标题
        )  # 拼接结束
        prefix = f"【章节：{header_text}】\n" if header_text else ""  # 生成标题前缀
        if prefix:  # 有标题才修改正文
            chunk.page_content = prefix + chunk.page_content  # 标题拼到正文最前面，供向量化使用
            if "start_index" in chunk.metadata:  # 若存在起始位置
                chunk.metadata["start_index"] += len(prefix)  # 同步偏移
        chunk.metadata["source"] = path.name  # 写入来源文件名
        chunk.metadata["file_type"] = "md"  # 标记文件类型，便于分集合存储
        chunk.metadata["chunk_index"] = index  # 写入片段序号
        chunk.id = f"{path.name}:{index}"  # 稳定 ID，重复导入走 upsert
    return chunks  # 返回文档片段列表
