"""生成用于测试 RAG 系统 PDF 解析能力的样例文件 mock_report.pdf。

包含三部分：纯文本段落、性能统计表格、Q1-Q4 营收柱状图。
图表先由 matplotlib 生成临时图片，插入 PDF 后删除。
"""

from __future__ import annotations  # 启用延迟注解求值

import tempfile  # 导入 tempfile，用于创建临时图片路径
from pathlib import Path  # 导入 Path，用于处理文件路径

import matplotlib  # 导入 matplotlib

matplotlib.use("Agg")  # 使用无界面后端，避免 Windows 下弹出窗口

import matplotlib.pyplot as plt  # noqa: E402  # 导入绘图模块
from reportlab.lib import colors  # noqa: E402  # 导入颜色工具
from reportlab.lib.pagesizes import A4  # noqa: E402  # 导入 A4 页面尺寸
from reportlab.lib.styles import ParagraphStyle  # noqa: E402  # 导入段落样式
from reportlab.lib.units import cm  # noqa: E402  # 导入厘米单位
from reportlab.pdfbase import pdfmetrics  # noqa: E402  # 导入字体注册模块
from reportlab.pdfbase.ttfonts import TTFont  # noqa: E402  # 导入 TrueType 字体
from reportlab.platypus import Image  # noqa: E402  # 导入图片元素
from reportlab.platypus import Paragraph  # noqa: E402  # 导入段落元素
from reportlab.platypus import SimpleDocTemplate  # noqa: E402  # 导入 PDF 文档模板
from reportlab.platypus import Spacer  # noqa: E402  # 导入间距元素
from reportlab.platypus import Table  # noqa: E402  # 导入表格元素
from reportlab.platypus import TableStyle  # noqa: E402  # 导入表格样式

BASE_DIR = Path(__file__).resolve().parent  # 项目根目录
OUTPUT_PDF = BASE_DIR / "mock_report.pdf"  # 输出 PDF 路径
FONT_PATH = Path(r"C:\Windows\Fonts\simhei.ttf")  # Windows 黑体字体文件
FONT_NAME = "SimHei"  # 注册到 reportlab 的字体名

INTRO_TEXT = (  # 纯文本段落内容
    "企业微服务架构演进：随着业务规模的持续扩张，单体应用在开发效率、独立部署与故障隔离方面"
    "逐渐显露出瓶颈。微服务架构通过将系统拆分为一组小而自治的服务，使每个服务围绕明确的业务"
    "能力建模，拥有独立的代码库、数据存储与发布节奏。这种演进并非简单的技术拆分，而是对系统"
    "边界、团队协作与工程治理方式的重新定义。与此同时，分布式系统带来的数据一致性、服务治理"
    "与可观测性挑战，也要求企业在基础设施与组织能力上持续投入。微服务没有银弹，只有在业务"
    "复杂度与团队规模匹配的场景下，才能真正释放其价值。"
)  # 段落结束

TABLE_DATA = [  # 表格数据：4 列 3 行（不含表头则为 3 行数据）
    ["服务名称", "当前状态", "负责人", "响应延迟"],  # 表头
    ["订单服务", "运行中", "张三", "120ms"],  # 第 1 行
    ["库存服务", "已降级", "李四", "380ms"],  # 第 2 行
    ["支付网关", "熔断保护", "王五", "850ms"],  # 第 3 行
]  # 表格数据结束

QUARTERS = ["Q1", "Q2", "Q3", "Q4"]  # 横坐标季度
REVENUE = [120, 156, 189, 230]  # 模拟营收数据（万元）


def register_chinese_font() -> None:  # 给 reportlab 和 matplotlib 注册中文字体
    if not FONT_PATH.is_file():  # 字体文件不存在
        raise FileNotFoundError(f"找不到中文字体文件：{FONT_PATH}")  # 明确报错
    pdfmetrics.registerFont(TTFont(FONT_NAME, str(FONT_PATH)))  # reportlab 注册字体
    plt.rcParams["font.sans-serif"] = [FONT_NAME]  # matplotlib 使用同一字体
    plt.rcParams["axes.unicode_minus"] = False  # 正常显示负号


def build_bar_chart(image_path: Path) -> None:  # 生成 Q1-Q4 营收柱状图
    fig, ax = plt.subplots(figsize=(7, 4))  # 创建画布
    bars = ax.bar(QUARTERS, REVENUE, color="#4C72B0")  # 绘制柱状图
    ax.set_title("Q1-Q4 营收趋势（万元）", fontsize=14)  # 设置标题
    ax.set_xlabel("季度", fontsize=12)  # 设置横轴标签
    ax.set_ylabel("营收（万元）", fontsize=12)  # 设置纵轴标签
    ax.spines["top"].set_visible(False)  # 隐藏上边框
    ax.spines["right"].set_visible(False)  # 隐藏右边框
    for bar, value in zip(bars, REVENUE):  # 在柱子上方标注数值
        ax.text(  # 添加文本
            bar.get_x() + bar.get_width() / 2,  # 水平居中
            value + 3,  # 垂直位置略高于柱顶
            str(value),  # 显示数值
            ha="center",  # 水平居中对齐
            fontsize=11,  # 字号
        )  # 文本添加结束
    fig.tight_layout()  # 紧凑布局
    fig.savefig(image_path, dpi=150)  # 保存为临时图片
    plt.close(fig)  # 关闭画布，释放内存


def build_pdf() -> None:  # 组装并输出 PDF
    register_chinese_font()  # 注册中文字体
    style = ParagraphStyle(  # 创建正文段落样式
        name="ChineseBody",  # 样式名
        fontName=FONT_NAME,  # 使用中文字体
        fontSize=11,  # 字号
        leading=18,  # 行距
        firstLineIndent=22,  # 首行缩进
    )  # 样式创建结束
    title_style = ParagraphStyle(  # 创建标题样式
        name="ChineseTitle",  # 样式名
        fontName=FONT_NAME,  # 使用中文字体
        fontSize=18,  # 字号
        leading=26,  # 行距
        spaceAfter=12,  # 段后间距
    )  # 样式创建结束

    story = []  # 存放 PDF 元素
    story.append(Paragraph("企业微服务架构演进报告", title_style))  # 添加标题
    story.append(Paragraph(INTRO_TEXT, style))  # 添加纯文本段落
    story.append(Spacer(1, 0.6 * cm))  # 添加间距

    table = Table(TABLE_DATA, colWidths=[4 * cm, 3 * cm, 3 * cm, 3 * cm])  # 创建表格
    table.setStyle(  # 设置表格样式
        TableStyle(  # 表格样式对象
            [  # 样式规则列表
                ("FONTNAME", (0, 0), (-1, -1), FONT_NAME),  # 全表中文字体
                ("FONTSIZE", (0, 0), (-1, -1), 10),  # 全表字号
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#4C72B0")),  # 表头背景色
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),  # 表头文字白色
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),  # 网格线
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),  # 居中对齐
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),  # 垂直居中
                ("TOPPADDING", (0, 0), (-1, -1), 6),  # 单元格上内边距
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),  # 单元格下内边距
            ]  # 规则结束
        )  # 样式对象结束
    )  # 样式设置结束
    story.append(table)  # 添加表格
    story.append(Spacer(1, 0.6 * cm))  # 添加间距

    with tempfile.TemporaryDirectory() as tmp_dir:  # 创建临时目录，退出时自动清理
        image_path = Path(tmp_dir) / "revenue_chart.png"  # 临时图片路径
        build_bar_chart(image_path)  # 生成柱状图
        story.append(Paragraph("Q1-Q4 营收趋势", title_style))  # 添加图表标题
        story.append(Image(str(image_path), width=14 * cm, height=8 * cm))  # 插入图片
        # 临时目录在 with 结束时自动删除图片，无需手动 unlink
        document = SimpleDocTemplate(  # 创建 PDF 文档
            str(OUTPUT_PDF),  # 输出路径
            pagesize=A4,  # A4 页面
            rightMargin=2 * cm,  # 右边距
            leftMargin=2 * cm,  # 左边距
            topMargin=2 * cm,  # 上边距
            bottomMargin=2 * cm,  # 下边距
        )  # 文档创建结束
        document.build(story)  # 构建 PDF（图片此时已被读入内存）

    print(f"成功生成：{OUTPUT_PDF}")  # 打印结果


if __name__ == "__main__":  # 作为脚本直接运行时
    build_pdf()  # 生成 PDF
