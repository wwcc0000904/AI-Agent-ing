"""
basic-rag — 基础 RAG Pipeline

文档加载 → 分块 → Embedding → 向量存储 → 检索 → 生成
"""
import os
from pathlib import Path
import chromadb
from sentence_transformers import SentenceTransformer
import anthropic
from dotenv import load_dotenv

load_dotenv()
client = anthropic.Anthropic()

# Embedding 模型
embed_model = SentenceTransformer("BAAI/bge-small-zh-v1.5")

# ChromaDB
chroma = chromadb.PersistentClient(path="./chroma_db")
collection = chroma.get_or_create_collection("documents")


def load_documents(path: str) -> list[str]:
    """加载文档"""
    p = Path(path)
    if p.is_file():
        return [p.read_text(encoding="utf-8")]
    elif p.is_dir():
        docs = []
        for f in p.glob("**/*.md"):
            docs.append(f.read_text(encoding="utf-8"))
        return docs
    return []


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    """递归分块"""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start = end - overlap
    return chunks


def index_documents(docs: list[str]):
    """索引文档到向量库"""
    all_chunks = []
    for doc in docs:
        all_chunks.extend(chunk_text(doc))

    embeddings = embed_model.encode(all_chunks).tolist()
    ids = [f"chunk_{i}" for i in range(len(all_chunks))]

    collection.upsert(
        ids=ids,
        documents=all_chunks,
        embeddings=embeddings,
    )
    print(f"已索引 {len(all_chunks)} 个文档块")


def retrieve(query: str, top_k: int = 3) -> list[str]:
    """检索相关文档"""
    query_embedding = embed_model.encode([query]).tolist()
    results = collection.query(
        query_embeddings=query_embedding,
        n_results=top_k,
    )
    return results["documents"][0] if results["documents"] else []


def rag_query(question: str) -> str:
    """RAG 查询：检索 + 生成"""
    # 检索
    docs = retrieve(question)
    if not docs:
        return "未找到相关文档"

    # 构造 prompt
    context = "\n\n---\n\n".join(docs)
    prompt = f"""基于以下参考资料回答问题。如果资料中没有相关信息，请说明。

参考资料：
{context}

问题：{question}"""

    # 生成
    response = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=2048,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.content[0].text


if __name__ == "__main__":
    print("📚 基础 RAG 系统")
    print("1. 先索引文档: python main.py --index <文档路径>")
    print("2. 再查询: python main.py\n")

    import sys
    if len(sys.argv) > 2 and sys.argv[1] == "--index":
        docs = load_documents(sys.argv[2])
        index_documents(docs)
    else:
        while True:
            q = input("\n问题: ")
            if q.lower() == "quit": break
            print(f"\n回答: {rag_query(q)}")
