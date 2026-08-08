"""
research-rag — 研报 RAG 系统

加载 PDF 研报 → 向量化 → 智能问答
"""
import os
from pathlib import Path
import chromadb
from sentence_transformers import SentenceTransformer
from pypdf import PdfReader
import anthropic
from dotenv import load_dotenv

load_dotenv()
client = anthropic.Anthropic()
embed_model = SentenceTransformer("BAAI/bge-small-zh-v1.5")
chroma = chromadb.PersistentClient(path="./research_chroma")
collection = chroma.get_or_create_collection("research_reports")


def load_pdf(path: str) -> str:
    """加载 PDF 研报"""
    reader = PdfReader(path)
    text = ""
    for page in reader.pages:
        text += page.extract_text() + "\n"
    return text


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start = end - overlap
    return chunks


def index_report(pdf_path: str):
    """索引一份研报"""
    text = load_pdf(pdf_path)
    chunks = chunk_text(text)
    embeddings = embed_model.encode(chunks).tolist()
    ids = [f"{Path(pdf_path).stem}_{i}" for i in range(len(chunks))]
    collection.upsert(ids=ids, documents=chunks, embeddings=embeddings)
    print(f"已索引 {pdf_path}: {len(chunks)} 块")


def ask(question: str) -> str:
    """研报问答"""
    q_emb = embed_model.encode([question]).tolist()
    results = collection.query(query_embeddings=q_emb, n_results=5)
    docs = results["documents"][0] if results["documents"] else []
    context = "\n\n---\n\n".join(docs)
    prompt = f"基于以下研报内容回答：\n{context}\n\n问题：{question}"
    resp = client.messages.create(model="claude-sonnet-4-20250514", max_tokens=2048, messages=[{"role": "user", "content": prompt}])
    return resp.content[0].text


if __name__ == "__main__":
    print("📊 研报 RAG 系统")
    print("用法: python main.py --index <pdf路径>  或  直接提问")
    import sys
    if len(sys.argv) > 2 and sys.argv[1] == "--index":
        index_report(sys.argv[2])
    else:
        while True:
            q = input("\n问题: ")
            if q.lower() == "quit": break
            print(f"\n回答: {ask(q)}")
