"""PDF 文档加载器：文本切块、表格转 Markdown、图片落盘 + 视觉模型描述。

解析策略：
- 纯文本：抽取全文后用 RecursiveCharacterTextSplitter 切块（300/50），每块一个 Document；
- 表格：用 PyMuPDF 的 page.find_tables() 识别，转成 Markdown 表格，content_type="table"；
- 图片：抽取 XObject 保存为本地图片，content_type="image" 且 metadata 记录 image_path；
- 图片描述：把图片 Base64 编码后连同 Prompt 发给视觉模型，返回文本作为独立 Document，
  content_type="image_description"。模型默认 deepseek-chat（可用 VISION_MODEL 环境变量覆盖）；
  调用失败时只记录日志并使用占位符，不中断主流程。

设置 ENABLE_VISION=0 可关闭视觉调用，仅生成占位描述，便于离线测试。
"""

from __future__ import annotations  # 启用延迟注解求值

import base64  # Base64 编码图片，用于构造 data URL
import logging  # 记录视觉模型调用失败等异常
import os  # 读取环境变量
from functools import lru_cache  # 缓存视觉模型实例，避免重复初始化
from pathlib import Path  # 处理文件路径

import fitz  # 导入 PyMuPDF（fitz 是其传统模块名）
from dotenv import load_dotenv  # 加载 .env 中的密钥与接口地址
from langchain_core.documents import Document  # 导入 Document 类型
from langchain_core.messages import HumanMessage  # 构造多模态消息
from langchain_openai import ChatOpenAI  # 兼容 OpenAI 接口的视觉模型客户端
from langchain_text_splitters import RecursiveCharacterTextSplitter  # 导入递归字符切分器

BASE_DIR = Path(__file__).resolve().parent.parent  # 项目根目录
load_dotenv(BASE_DIR / ".env")  # 显式加载 .env，保证密钥从任意启动目录都能读到

IMAGE_DIR = BASE_DIR / "temp_images"  # 图片提取后的存放目录
CHUNK_SIZE = 300  # 文本块最大字符数
CHUNK_OVERLAP = 50  # 相邻文本块重叠字符数
SEPARATORS = ["\n\n", "\n", "。", "！", "？", " ", ""]  # 中文友好的分隔符优先级

VISION_MODEL = os.getenv("VISION_MODEL", "deepseek-chat")  # 视觉模型名，可换成 qwen-vl-plus 等
VISION_API_KEY = os.getenv("VISION_API_KEY", "")  # 视觉专用 Key，独立于 Agent 的 OPENAI_API_KEY
VISION_BASE_URL = os.getenv("VISION_BASE_URL", "")  # 视觉专用 Base URL，独立于 OPENAI_API_BASE
VISION_PROMPT = "请详细描述这张图表的类型、横纵坐标、以及具体的数据趋势，输出为纯文本。"  # 图片描述提示词
VISION_TIMEOUT = 30  # 单次视觉请求超时秒数，避免卡死主流程
VISION_MOCK = os.getenv("VISION_MOCK", "0") == "1"  # 强制使用 mock 描述，方便无视觉 Key 时测试
ENABLE_VISION = os.getenv("ENABLE_VISION", "1") != "0"  # 是否调用真实视觉模型（0 则走 mock）
MOCK_IMAGE_DESCRIPTION = (  # 无视觉 Key / 调用失败时的 mock 描述
    "这是一个柱状图，显示 Q1 到 Q4 的营收分别为 120, 156, 189, 230 万元，呈上升趋势。"  # 模拟返回文本
)  # mock 结束

logger = logging.getLogger(__name__)  # 当前模块日志器


@lru_cache(maxsize=1)  # 进程内只初始化一次
def get_vision_model() -> ChatOpenAI:  # 用视觉专用环境变量初始化模型
    """初始化视觉模型；只有配置了 VISION_API_KEY / VISION_BASE_URL 才会真正调用。"""
    return ChatOpenAI(  # 创建客户端
        model=VISION_MODEL,  # 模型名，默认 deepseek-chat，可换 qwen-vl-plus
        temperature=0,  # 固定输出，便于复现
        api_key=VISION_API_KEY,  # 视觉专用 Key
        base_url=VISION_BASE_URL,  # 视觉专用 Base URL
        max_retries=0,  # 关闭内部重试，失败快速回退到 mock
        request_timeout=VISION_TIMEOUT,  # 单次请求超时
    )  # 创建结束


def _image_mime(extension: str) -> str:  # 根据文件扩展名推断 MIME 类型
    ext = extension.lower()  # 统一小写
    if ext in {"jpg", "jpeg"}:  # JPEG 特判
        return "image/jpeg"  # 返回标准 MIME
    if ext == "webp":  # WebP 特判
        return "image/webp"  # 返回标准 MIME
    return f"image/{ext}"  # 其余按 image/扩展名 处理


def _response_text(response) -> str:  # 兼容字符串与结构化块两种返回内容
    content = response.content  # 取模型返回内容
    if isinstance(content, str):  # 纯字符串
        return content.strip()  # 去首尾空白
    if isinstance(content, list):  # 多模态块列表
        parts = []  # 收集文本片段
        for block in content:  # 遍历块
            if isinstance(block, str):  # 字符串块
                parts.append(block)  # 直接收集
            elif isinstance(block, dict) and block.get("type") == "text":  # 文本块
                parts.append(str(block.get("text", "")))  # 取 text 字段
        return "\n".join(parts).strip()  # 拼接后返回
    return str(content).strip()  # 兜底转字符串


def _describe_image(  # 调用视觉模型生成图片描述；不可用时返回 mock 文本
    image_bytes: bytes,  # 图片二进制
    extension: str,  # 图片扩展名
    image_path: Path,  # 本地保存路径，仅用于日志
    file_name: str,  # 来源 PDF 文件名
    page_no: int,  # 页码
    image_index: int,  # 页内图片序号
) -> str:  # 始终返回可入库的描述文本
    if not ENABLE_VISION or VISION_MOCK:  # 关闭视觉或强制 mock
        logger.info(  # 记录走 mock 的原因
            "使用 mock 图片描述（ENABLE_VISION=%s, VISION_MOCK=%s）",  # 日志模板
            ENABLE_VISION,  # 开关状态
            VISION_MOCK,  # 强制 mock 状态
        )  # 日志结束
        return MOCK_IMAGE_DESCRIPTION  # 返回模拟描述

    if not VISION_API_KEY or not VISION_BASE_URL:  # 没有视觉专用密钥
        logger.warning("未配置 VISION_API_KEY / VISION_BASE_URL，使用 mock 图片描述")  # 提示配置
        return MOCK_IMAGE_DESCRIPTION  # 返回模拟描述

    try:  # 捕获所有异常，保证主流程不崩
        model = get_vision_model()  # 获取模型单例
        encoded = base64.b64encode(image_bytes).decode("ascii")  # 二进制转 Base64 字符串
        data_url = f"data:{_image_mime(extension)};base64,{encoded}"  # 构造 data URL

        message = HumanMessage(  # 构造多模态消息
            content=[  # 内容列表：文本 + 图片
                {"type": "text", "text": VISION_PROMPT},  # 提示词
                {"type": "image_url", "image_url": {"url": data_url}},  # 图片数据
            ]  # 列表结束
        )  # 消息创建结束

        response = model.invoke([message])  # 发起视觉请求
        description = _response_text(response)  # 提取纯文本
        if not description:  # 空描述视为失败
            raise ValueError("视觉模型返回空描述")  # 抛出异常走统一回退
        logger.info("图片描述生成成功：%s 第 %d 页第 %d 张", file_name, page_no, image_index + 1)  # 成功日志
        return description  # 返回描述
    except Exception as exc:  # noqa: BLE001  # 任何失败都不应中断 PDF 解析
        logger.warning(  # 记录失败，不影响主流程
            "视觉模型调用失败（%s 第 %d 页第 %d 张，路径 %s）：%s，使用 mock 图片描述",  # 日志模板
            file_name,  # 文件名
            page_no,  # 页码
            image_index + 1,  # 图片序号
            image_path,  # 本地路径
            exc,  # 异常信息
        )  # 日志结束
        return MOCK_IMAGE_DESCRIPTION  # 失败回退到 mock，保证有文本可检索


def _table_to_markdown(table: list[list[str | None]]) -> str:  # 把二维表格转成 Markdown 文本
    if not table:  # 空表格
        return ""  # 返回空串
    header = [str(cell or "") for cell in table[0]]  # 第一行作为表头
    lines = ["| " + " | ".join(header) + " |"]  # 表头行
    lines.append("| " + " | ".join(["---"] * len(header)) + " |")  # 分隔行
    for row in table[1:]:  # 遍历数据行
        cells = [str(cell or "") for cell in row]  # 单元格转字符串，None 视为空
        lines.append("| " + " | ".join(cells) + " |")  # 数据行
    return "\n".join(lines)  # 用换行拼成 Markdown 表格


def _extract_text(doc: fitz.Document, file_name: str) -> list[Document]:  # 抽取全文并切块
    full_text = "\n".join(page.get_text() for page in doc)  # 拼接所有页面的纯文本
    if not full_text.strip():  # 没有任何文本
        return []  # 返回空列表

    splitter = RecursiveCharacterTextSplitter(  # 创建递归切分器
        chunk_size=CHUNK_SIZE,  # 每块最大字符数
        chunk_overlap=CHUNK_OVERLAP,  # 重叠字符数
        separators=SEPARATORS,  # 分隔符优先级
        add_start_index=True,  # 记录起始位置便于溯源
    )  # 参数结束
    chunks = splitter.create_documents([full_text])  # 切分成文档片段

    for index, chunk in enumerate(chunks):  # 遍历每个文本块
        chunk.metadata.update(  # 写入元数据
            {  # 元数据字典
                "source": file_name,  # 来源文件名
                "file_type": "pdf",  # 文件类型
                "content_type": "text",  # 内容类型为纯文本
                "chunk_index": index,  # 块序号
            }  # 字典结束
        )  # 写入结束
        chunk.id = f"{file_name}:text:{index}"  # 稳定 ID，重复入库走 upsert
    return chunks  # 返回文本块列表


def _extract_tables(doc: fitz.Document, file_name: str) -> list[Document]:  # 识别表格并转 Markdown
    documents: list[Document] = []  # 存放表格文档
    for page_no, page in enumerate(doc, start=1):  # 逐页遍历
        tables = page.find_tables()  # 使用 PyMuPDF 自动识别表格
        for table_index, table in enumerate(tables.tables):  # 遍历该页识别到的表格
            markdown = _table_to_markdown(table.extract())  # 转成 Markdown 文本
            if not markdown:  # 空表格跳过
                continue  # 下一张表
            document = Document(  # 创建表格文档
                page_content=markdown,  # 正文为 Markdown 表格
                metadata={  # 元数据
                    "source": file_name,  # 来源文件名
                    "file_type": "pdf",  # 文件类型
                    "content_type": "table",  # 内容类型为表格
                    "page": page_no,  # 所在页码
                    "table_index": table_index,  # 页内表格序号
                },  # 元数据结束
            )  # 文档创建结束
            document.id = f"{file_name}:table:{page_no}:{table_index}"  # 稳定 ID
            documents.append(document)  # 加入结果
    return documents  # 返回表格文档列表


def _extract_images(doc: fitz.Document, file_name: str) -> list[Document]:  # 抽图 + 生成描述文档
    documents: list[Document] = []  # 存放图片与图片描述文档
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)  # 确保图片目录存在

    for page_no, page in enumerate(doc, start=1):  # 逐页遍历
        for image_index, image_info in enumerate(page.get_images(full=True)):  # 遍历页面图片
            xref = image_info[0]  # 取图片的 XObject 编号
            image_data = doc.extract_image(xref)  # 抽取图片二进制数据
            extension = image_data["ext"]  # 图片扩展名（png/jpeg 等）
            image_bytes = image_data["image"]  # 图片原始字节
            image_path = IMAGE_DIR / f"{Path(file_name).stem}_p{page_no}_{image_index}.{extension}"  # 本地路径
            image_path.write_bytes(image_bytes)  # 写入磁盘

            image_doc = Document(  # 图片占位文档：保留本地路径
                page_content=f"[图片] {file_name} 第 {page_no} 页，图片路径：{image_path}",  # 文本占位
                metadata={  # 元数据
                    "source": file_name,  # 来源文件名
                    "file_type": "pdf",  # 文件类型
                    "content_type": "image",  # 内容类型为图片
                    "page": page_no,  # 所在页码
                    "image_path": str(image_path),  # 图片本地路径
                },  # 元数据结束
            )  # 文档创建结束
            image_doc.id = f"{file_name}:image:{page_no}:{image_index}"  # 稳定 ID
            documents.append(image_doc)  # 加入图片文档

            description = _describe_image(  # 调用视觉模型，失败自动回退
                image_bytes,  # 图片字节
                extension,  # 扩展名
                image_path,  # 本地路径
                file_name,  # 文件名
                page_no,  # 页码
                image_index,  # 图片序号
            )  # 调用结束，失败时已回退为 mock 描述

            desc_doc = Document(  # 视觉描述文档：独立入库，可被检索
                page_content=description,  # 正文为模型返回的纯文本描述
                metadata={  # 元数据
                    "source": file_name,  # 来源文件名
                    "file_type": "pdf",  # 文件类型
                    "content_type": "image_description",  # 内容类型为图片描述
                    "page": page_no,  # 所在页码
                    "image_index": image_index,  # 页内图片序号
                    "image_path": str(image_path),  # 对应图片本地路径
                    "vision_model": VISION_MODEL,  # 记录使用的模型，便于溯源
                },  # 元数据结束
            )  # 文档创建结束
            desc_doc.id = f"{file_name}:image_description:{page_no}:{image_index}"  # 稳定 ID
            documents.append(desc_doc)  # 加入描述文档
    return documents  # 返回全部文档


def load_and_split(file_path: str | Path) -> list[Document]:  # 统一接口：解析 PDF 并返回文档列表
    path = Path(file_path)  # 转成 Path 对象
    if not path.is_file():  # 检查文件是否存在
        raise FileNotFoundError(f"找不到待导入文件：{path}")  # 文件不存在时报错

    with fitz.open(path) as doc:  # 打开 PDF，上下文管理器自动关闭
        result: list[Document] = []  # 汇总结果
        result.extend(_extract_text(doc, path.name))  # 抽取并切分纯文本
        result.extend(_extract_tables(doc, path.name))  # 抽取表格
        result.extend(_extract_images(doc, path.name))  # 抽取图片 + 视觉描述
    return result  # 返回全部文档


if __name__ == "__main__":  # 本地测试入口
    docs = load_and_split(BASE_DIR / "mock_report.pdf")  # 解析根目录下的样例 PDF
    print(f"共解析出 {len(docs)} 个 Document：")  # 打印总数
    for doc in docs:  # 遍历结果
        content_type = doc.metadata.get("content_type")  # 取内容类型
        preview = doc.page_content[:60].replace("\n", " ")  # 取正文前 60 字做预览
        print(f"  [{content_type}] {doc.id} -> {preview}")  # 打印摘要
