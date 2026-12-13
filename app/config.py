"""集中式应用配置。

配置来源优先级：系统环境变量 > 项目根目录 .env 文件 > 代码默认值。
使用时通过 ``from app.config import get_settings`` 获取进程级单例。
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal, TypeVar

from dotenv import load_dotenv
from pydantic import BaseModel, Field

BASE_DIR: Path = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env", override=False)

_T = TypeVar("_T", bound=BaseModel)


def _from_env(model: type[_T]) -> _T:
    """按模型字段的 alias 读取环境变量，空值回退到字段默认值。"""
    data: dict[str, str] = {}
    for name, field in model.model_fields.items():
        env_key: str = field.alias or name.upper()
        value: str | None = os.getenv(env_key)
        if value is not None and value.strip():
            data[env_key] = value
    return model.model_validate(data, by_alias=True)


class AppSettings(BaseModel):
    name: str = Field(default="weekend-agent", alias="APP_NAME")
    env: Literal["dev", "test", "prod"] = Field(default="dev", alias="APP_ENV")
    debug: bool = Field(default=False, alias="APP_DEBUG")
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = Field(default="INFO", alias="LOG_LEVEL")
    host: str = Field(default="127.0.0.1", alias="HOST")
    port: int = Field(default=8000, alias="PORT")


class ModelSettings(BaseModel):
    provider: Literal["openai", "huggingface"] = Field(default="openai", alias="LLM_PROVIDER")
    model: str = Field(default="gpt-4o-mini", alias="LLM_MODEL")
    api_key: str | None = Field(default=None, alias="LLM_API_KEY")
    base_url: str | None = Field(default=None, alias="LLM_BASE_URL")
    temperature: float = Field(default=0.0, ge=0.0, le=2.0, alias="LLM_TEMPERATURE")
    max_tokens: int | None = Field(default=None, ge=1, alias="LLM_MAX_TOKENS")
    openai_api_key: str | None = Field(default=None, alias="OPENAI_API_KEY")
    openai_api_base: str | None = Field(default=None, alias="OPENAI_API_BASE")
    hf_token: str | None = Field(default=None, alias="HF_TOKEN")
    hf_endpoint: str = Field(default="https://huggingface.co", alias="HF_ENDPOINT")

    @property
    def resolved_api_key(self) -> str | None:
        """按当前提供方返回实际可用的密钥。"""
        if self.api_key:
            return self.api_key
        return self.openai_api_key if self.provider == "openai" else self.hf_token

    @property
    def resolved_base_url(self) -> str | None:
        """DeepSeek 等 OpenAI 兼容服务的地址优先于 LLM_BASE_URL。"""
        return self.openai_api_base or self.base_url


class EmbeddingSettings(BaseModel):
    provider: Literal["sentence-transformers", "huggingface", "openai"] = Field(
        default="sentence-transformers", alias="EMBEDDING_PROVIDER"
    )
    model: str = Field(default="sentence-transformers/all-MiniLM-L6-v2", alias="EMBEDDING_MODEL")
    dimension: int = Field(default=384, ge=1, alias="EMBEDDING_DIM")


class DatabaseSettings(BaseModel):
    host: str = Field(default="localhost", alias="POSTGRES_HOST")
    port: int = Field(default=5432, alias="POSTGRES_PORT")
    user: str = Field(default="postgres", alias="POSTGRES_USER")
    password: str = Field(default="", alias="POSTGRES_PASSWORD")
    db: str = Field(default="weekend_agent", alias="POSTGRES_DB")
    dsn: str | None = Field(default=None, alias="POSTGRES_DSN")

    @property
    def url(self) -> str:
        """返回 SQLAlchemy 可用的连接串；DSN 存在时优先使用 DSN。"""
        if self.dsn:
            return self.dsn
        return f"postgresql+psycopg://{self.user}:{self.password}@{self.host}:{self.port}/{self.db}"


class AgentSettings(BaseModel):
    max_iterations: int = Field(default=10, ge=1, alias="AGENT_MAX_ITERATIONS")
    recursion_limit: int = Field(default=25, ge=1, alias="AGENT_RECURSION_LIMIT")
    verbose: bool = Field(default=False, alias="AGENT_VERBOSE")


class TracingSettings(BaseModel):
    enabled: bool = Field(default=False, alias="LANGSMITH_TRACING")
    api_key: str | None = Field(default=None, alias="LANGSMITH_API_KEY")
    project: str = Field(default="weekend-agent", alias="LANGSMITH_PROJECT")
    endpoint: str = Field(default="https://api.smith.langchain.com", alias="LANGSMITH_ENDPOINT")


class Settings(BaseModel):
    app: AppSettings = Field(default_factory=AppSettings)
    model: ModelSettings = Field(default_factory=ModelSettings)
    embedding: EmbeddingSettings = Field(default_factory=EmbeddingSettings)
    database: DatabaseSettings = Field(default_factory=DatabaseSettings)
    agent: AgentSettings = Field(default_factory=AgentSettings)
    tracing: TracingSettings = Field(default_factory=TracingSettings)

    @classmethod
    def from_env(cls) -> Settings:
        return cls(
            app=_from_env(AppSettings),
            model=_from_env(ModelSettings),
            embedding=_from_env(EmbeddingSettings),
            database=_from_env(DatabaseSettings),
            agent=_from_env(AgentSettings),
            tracing=_from_env(TracingSettings),
        )

    def apply_tracing(self) -> None:
        """将 LangSmith 配置写入环境变量，供 LangChain 自动读取。"""
        if self.tracing.enabled:
            os.environ["LANGSMITH_TRACING"] = "true"
        if self.tracing.api_key:
            os.environ["LANGSMITH_API_KEY"] = self.tracing.api_key
        if self.tracing.project:
            os.environ["LANGSMITH_PROJECT"] = self.tracing.project


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings.from_env()
    settings.apply_tracing()
    return settings
