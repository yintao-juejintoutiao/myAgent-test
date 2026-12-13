import os
from functools import lru_cache
from dotenv import load_dotenv
from FlagEmbedding import FlagReranker
from langchain_huggingface import HuggingFaceEmbeddings
from sqlalchemy import create_engine, text

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(BASE_DIR, ".env"))

DATABASE_URL = os.getenv("DATABASE_URL", "postgresql+psycopg://postgres:123456@localhost:5432/agent_db")
EMBEDDING_MODEL = "BAAI/bge-small-zh-v1.5"
RERANK_MODEL = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-base")
RERANK_SCORE_THRESHOLD = float(os.getenv("SEARCH_RERANK_THRESHOLD", "-1")) 

# 核心改造：原生 SQL，关联 collection 表，确保只查我们需要的集合，且按距离升序
# 同时查 rag_docs（Markdown）、rag_docs_excel（Excel）、rag_docs_pdf（PDF），实现混合检索
# 注意：使用 <=> (余弦距离) 匹配 HNSW 索引的 vector_cosine_ops
SQL_QUERY = text("""
    SELECT e.document, e.embedding <=> CAST(:query_vec AS vector) AS distance
    FROM langchain_pg_embedding e
    JOIN langchain_pg_collection c ON e.collection_id = c.uuid
    WHERE c.name IN ('rag_docs', 'rag_docs_excel', 'rag_docs_pdf')
    ORDER BY distance ASC
    LIMIT 20
""")

# 强制走索引：SET LOCAL 只在当前事务内生效，事务结束自动恢复，不会影响其他会话
FORCE_INDEX_SQL = text("SET LOCAL enable_seqscan = off")

@lru_cache(maxsize=1)
def get_embeddings():
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL, model_kwargs={"device": "cpu"}, encode_kwargs={"normalize_embeddings": True})

@lru_cache(maxsize=1)
def get_reranker():
    return FlagReranker(model_name_or_path=RERANK_MODEL, use_fp16=False, devices="cpu")

@lru_cache(maxsize=1)
def get_db_engine():
    # 缓存数据库引擎，防止每次调用都新建连接池
    return create_engine(DATABASE_URL)

def to_vector_literal(vector: list[float]) -> str:
    return "[" + ",".join(f"{float(x):.8f}" for x in vector) + "]"

def search_documents(query: str) -> str:
    """供 Agent 调用的检索函数，返回拼接好的文本"""
    embeddings = get_embeddings()
    vector = embeddings.embed_query(query)
    engine = get_db_engine()

    # 必须用 engine.begin() 开启事务：SET LOCAL 只在事务内生效，事务结束自动恢复默认值
    with engine.begin() as conn:
        conn.execute(FORCE_INDEX_SQL)  # 强制优化器使用 HNSW 索引，避免小表走全表扫描
        rows = conn.execute(SQL_QUERY, {"query_vec": to_vector_literal(vector)}).fetchall()

    if not rows:
        return "知识库中暂无数据。"

    reranker = get_reranker()
    pairs = [[query, row.document] for row in rows]
    scores = reranker.compute_score(pairs)
    if not isinstance(scores, list):
        scores = [scores]

    ranked = sorted(zip(scores, rows), key=lambda item: item[0], reverse=True)
    
    if float(ranked[0][0]) < RERANK_SCORE_THRESHOLD:
        return "未检索到足够相关的内容，请换一个问法。"

    result_text = ""
    for rank, (score, row) in enumerate(ranked[:3], start=1):
        result_text += f"【资料 {rank}】\n{row.document}\n\n"
        
    return result_text

# 简单的本地测试
if __name__ == "__main__":
    test_q = "生产环境的订单服务，它的负责人是谁？"
    print(f"🔍 测试查询：{test_q}")
    print("--------------------------------")
    print(search_documents(test_q))