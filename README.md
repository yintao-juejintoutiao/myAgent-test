# weekend-agent

基于 LangChain / LangGraph 的智能体搭建项目，使用 FastAPI 提供 HTTP 服务，可选 PostgreSQL + pgvector 作为向量存储。当前仓库已完成基础配置，业务代码可放在 `app/` 下继续开发。

## 环境要求

- Python 3.14（项目虚拟环境：`venv/`）
- 可选：PostgreSQL 14+，并启用 `vector` 扩展

## 快速开始

```powershell
# 1. 激活虚拟环境
.\venv\Scripts\Activate.ps1

# 2. 安装依赖（当前 venv 已预装，可跳过）
python -m pip install -r requirements.txt

# 3. 生成环境变量文件
Copy-Item .env.example .env
# 编辑 .env，至少填写 LLM_API_KEY（或 OPENAI_API_KEY / HF_TOKEN）

# 4. 校验配置是否可正常加载
python -c "from app.config import get_settings; s = get_settings(); print(s.app.name, s.model.provider)"
```

## 配置文件说明

| 文件 | 用途 |
| --- | --- |
| `requirements.txt` | 依赖清单，版本与当前 venv 对齐，是运行时依赖的唯一来源 |
| `pyproject.toml` | 项目元数据及 Ruff / mypy / pytest 工具配置 |
| `.env.example` | 环境变量模板，复制为 `.env` 后填写真实值 |
| `.gitignore` | 忽略虚拟环境、密钥文件、缓存与本地数据 |
| `app/config.py` | 配置加载模块，按前缀分组读取环境变量并做类型校验 |

环境变量按前缀分组：

| 前缀 | 含义 |
| --- | --- |
| `APP_*`、`LOG_LEVEL`、`HOST`、`PORT` | 应用与服务 |
| `LLM_*`、`OPENAI_API_KEY`、`HF_*` | 大模型提供方 |
| `EMBEDDING_*` | 嵌入模型 |
| `POSTGRES_*` | 数据库与向量存储 |
| `AGENT_*` | 智能体运行参数 |
| `LANGSMITH_*` | 链路追踪（可选） |

配置优先级：**系统环境变量 > `.env` 文件 > 代码默认值**。空字符串视为未设置，自动回退到默认值。

## 在代码中使用配置

```python
from app.config import get_settings

settings = get_settings()

print(settings.app.name)
print(settings.model.provider)
print(settings.model.resolved_api_key is not None)
print(settings.database.url)
```

`get_settings()` 返回进程级单例；如需重新读取环境变量，调用 `get_settings.cache_clear()`。

## 目录结构

```text
weekend-agent/
├── app/
│   ├── __init__.py
│   └── config.py        # 配置加载模块
├── venv/                # 虚拟环境（不提交）
├── .env.example
├── .gitignore
├── pyproject.toml
├── requirements.txt
└── README.md
```
