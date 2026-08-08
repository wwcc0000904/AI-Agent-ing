# 阶段 4：RAG 与记忆系统

> **AI Agent 工程师养成计划 · 阶段 4 / 共 6 阶段**
>
> 掌握检索增强生成（RAG）的核心原理与工程实践，构建 Agent 的长期记忆能力。
> 本阶段结束后，你将能独立设计并实现一个生产级 RAG 系统。

---

## 本阶段概览（4 周）

### 学习目标

| 层次 | 目标 |
|------|------|
| 理解 | 掌握 RAG 的原理、Embedding 语义空间、向量检索的数学本质 |
| 实践 | 能独立搭建完整 RAG Pipeline，包含文档处理、分块、嵌入、检索、生成 |
| 进阶 | 掌握 Agentic RAG、Corrective RAG、Self-RAG 等高级范式 |
| 工程 | 能设计三层记忆系统（短期/长期/工作记忆），并集成到 Agent 中 |
| 评估 | 能用 RAGAS 等框架对 RAG 系统进行自动化评估 |

### 每周安排

```
第 1 周：基础概念
  ├── Day 1-2: 什么是 RAG（第 1 章）
  ├── Day 3-4: Embedding 原理与选型（第 2 章）
  ├── Day 5-6: 向量数据库（第 3 章）
  └── Day 7:   文档处理与分块（第 4 章）

第 2 周：基础 RAG
  ├── Day 1-3: 构建基础 RAG Pipeline（第 5 章）
  ├── Day 4-5: 检索策略与重排序
  └── Day 6-7: 阶段项目 01 - basic-rag

第 3 周：高级 RAG
  ├── Day 1-3: 高级 RAG 技术（第 6 章）
  ├── Day 4-5: RAG 评估（第 7 章）
  └── Day 6-7: 阶段项目 02 - research-rag

第 4 周：记忆系统
  ├── Day 1-3: 记忆系统设计（第 8 章）
  ├── Day 4-5: pi-agent 对照学习（第 9 章）
  └── Day 6-7: 复习 + 总结 Checklist
```

### 知识地图

```
                        ┌─────────────────────────────────────┐
                        │         RAG 与记忆系统              │
                        └──────────────┬──────────────────────┘
                                       │
          ┌────────────────────────────┼────────────────────────────┐
          │                            │                            │
    ┌─────▼─────┐              ┌───────▼───────┐            ┌──────▼──────┐
    │  RAG 核心  │              │  高级 RAG     │            │  记忆系统    │
    └─────┬─────┘              └───────┬───────┘            └──────┬──────┘
          │                            │                            │
    ┌─────┼─────┐            ┌────────┼────────┐           ┌───────┼───────┐
    │     │     │            │        │        │           │       │       │
  Embedding │  文档处理    Agentic  Corrective Self-RAG  短期   长期    工作
    │     │     │    RAG      RAG       │      记忆    记忆    记忆
  向量DB 检索策略 分块       │        Graph RAG         │
    │     │              Multi-Query                   pi-agent
  Chroma 混合检索                                        对照
  Qdrant  重排序
```

### 环境准备

```bash
# 创建虚拟环境
python -m venv .venv-rag
source .venv-rag/bin/activate   # macOS/Linux
# .venv-rag\Scripts\activate    # Windows

# 安装核心依赖
pip install openai>=1.30.0
pip install chromadb>=0.5.0
pip install langchain>=0.2.0
pip install langchain-community>=0.2.0
pip install langchain-openai>=0.1.0
pip install langchain-text-splitters>=0.2.0
pip install pypdf>=4.0.0
pip install tiktoken>=0.7.0
pip install sentence-transformers>=3.0.0
pip install ragas>=0.1.0
pip install datasets>=2.19.0
pip install numpy>=1.26.0
pip install rich>=13.0.0

# 设置 API Key
export OPENAI_API_KEY="sk-your-key-here"

# 验证安装
python -c "import chromadb; import openai; print('环境就绪')"
```

---

## 第 1 章：什么是 RAG

### 1.1 为什么 LLM 需要外部知识

大语言模型（LLM）虽然强大，但存在三个根本性限制：

**限制 1：知识截止（Knowledge Cutoff）**

LLM 的训练数据有截止日期。例如 GPT-4 的知识截止到 2023 年 4 月，
它无法回答 2024 年发生的事情。

```python
# 问一个训练截止后的问题
prompt = "2024 年诺贝尔物理学奖颁给了谁？"
# LLM 可能回答："我不确定..." 或编造一个错误答案
```

**限制 2：幻觉（Hallucination）**

LLM 有时会一本正经地胡说八道——生成看似合理但完全错误的内容。

```python
# LLM 可能自信地回答一个编造的论文
prompt = "请介绍 Zhang et al. 2023 年发表在 Nature 上的论文"
# LLM 可能编造一个完全不存在的论文标题和摘要
```

**限制 3：私有数据（Private Data）**

企业内部文档、个人笔记、专有数据库——这些数据从未出现在训练集中。

```python
# LLM 不可能知道你的公司内部文档
prompt = "我们公司 Q3 的营收目标是多少？"
# LLM 无法回答，因为它从未见过这些数据
```

### 1.2 RAG 的基本原理：检索 -> 增强 -> 生成

RAG（Retrieval-Augmented Generation，检索增强生成）的核心思想非常简洁：

```
用户问题
    │
    ▼
┌──────────┐    ┌──────────┐    ┌──────────┐
│  检索     │───▶│  增强     │───▶│  生成     │
│ Retrieval │    │ Augment   │    │ Generate  │
└──────────┘    └──────────┘    └──────────┘
    │               │               │
    ▼               ▼               ▼
 从知识库中      将检索到的       LLM 基于
 找到相关        文档拼接到       增强后的
 文档片段        Prompt 中        Prompt 回答
```

**用一个比喻理解：**

- **闭卷考试**：纯 LLM，只能靠记忆回答
- **开卷考试**：RAG，先翻书找到相关内容，再基于书中内容回答

### 1.3 RAG vs 微调 vs 长上下文的对比

| 维度 | RAG | 微调（Fine-tuning） | 长上下文 |
|------|-----|---------------------|---------|
| 原理 | 检索外部文档注入 Prompt | 用特定数据继续训练模型 | 将所有内容放入上下文窗口 |
| 成本 | 低（只需向量数据库） | 高（需要 GPU、训练数据） | 高（长上下文费用高） |
| 更新 | 实时（更新文档即可） | 慢（需要重新训练） | 每次都要传入全部数据 |
| 上限 | 受检索质量限制 | 受训练数据限制 | 受窗口大小限制（128K-1M） |
| 可解释性 | 高（可追溯到源文档） | 低（黑盒） | 中（在上下文中但难追踪） |
| 适用场景 | 知识密集型问答 | 风格/格式/能力适配 | 少量文档精确分析 |
| 幻觉控制 | 较好（有证据支撑） | 较差（可能加重幻觉） | 中等 |

**实际工程中，三者经常组合使用：**

```python
# 一个典型的企业级方案
strategy = {
    "RAG": "用于知识库问答，覆盖 90% 的日常查询",
    "微调": "用于特定领域的术语理解和输出格式规范",
    "长上下文": "用于单篇长文档的深度分析（如整本合同审查）",
}
```

### 1.4 RAG 的典型应用场景

```python
# 场景清单
applications = {
    "企业知识库问答": "员工手册、产品文档、FAQ 自动回答",
    "研报分析": "金融研报、行业报告的智能问答和摘要",
    "客服系统": "基于产品文档的智能客服",
    "法律助手": "法规条文检索、案例分析",
    "代码助手": "基于代码仓库的技术问答",
    "教育助手": "教材内容的问答和辅导",
    "医疗问答": "基于医学文献的辅助诊断参考",
}
```

---

## 第 2 章：Embedding 原理与选型

### 2.1 什么是 Embedding

Embedding 是将文本映射到高维向量空间的技术。语义相似的文本在向量空间中距离更近。

```
"猫"  ──▶ [0.2, 0.8, -0.1, ...] ─┐
                                     ├── 距离近（语义相似）
"小猫" ──▶ [0.3, 0.7, -0.2, ...] ─┘

"汽车" ──▶ [-0.5, 0.1, 0.9, ...] ── 距离远（语义不同）
```

**直观理解：**

想象一个巨大的多维空间。每个词、每句话都是这个空间中的一个点。
语义相近的词（"快乐" 和 "高兴"）在这个空间中靠得很近，
而语义不同的词（"快乐" 和 "汽车"）则相距很远。

```python
import numpy as np

# 简化示例：将文本映射到 2D 空间便于理解
# 实际 Embedding 维度通常是 768 ~ 3072
embeddings_demo = {
    "猫":   np.array([0.8, 0.6]),
    "小猫": np.array([0.85, 0.55]),
    "狗":   np.array([0.7, 0.65]),
    "汽车": np.array([-0.9, 0.1]),
    "飞机": np.array([-0.8, 0.2]),
}
```

### 2.2 相似度计算

**余弦相似度（Cosine Similarity）** — 最常用的相似度指标：

```python
import numpy as np

def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """计算两个向量的余弦相似度。

    余弦相似度衡量两个向量的方向相似性，值域 [-1, 1]：
    - 1: 完全相同方向（语义一致）
    - 0: 正交（无关）
    - -1: 完全相反（语义对立）
    """
    dot_product = np.dot(a, b)
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot_product / (norm_a * norm_b)


def dot_product(a: np.ndarray, b: np.ndarray) -> float:
    """点积相似度 — 当向量已归一化时，等价于余弦相似度。"""
    return float(np.dot(a, b))


# 演示
a = np.array([0.8, 0.6])
b = np.array([0.85, 0.55])
c = np.array([-0.9, 0.1])

print(f"'猫' vs '小猫': {cosine_similarity(a, b):.4f}")   # ~0.9991 非常相似
print(f"'猫' vs '汽车': {cosine_similarity(a, c):.4f}")    # ~-0.87 差异很大
```

### 2.3 主流 Embedding 模型对比

| 模型 | 维度 | 最大 Token | 中文支持 | 特点 |
|------|------|-----------|---------|------|
| OpenAI text-embedding-3-small | 1536 | 8191 | 好 | 性价比高，API 调用 |
| OpenAI text-embedding-3-large | 3072 | 8191 | 好 | 精度最高，API 调用 |
| BGE-M3 (BAAI) | 1024 | 8192 | 优秀 | 开源，多语言，支持稀疏+稠密 |
| Jina Embeddings v3 | 1024 | 8192 | 好 | 开源，多任务适配 |
| text2vec-large-chinese | 1024 | 512 | 优秀 | 专注中文，本地部署 |

```python
"""
Embedding 模型选择建议：

1. 快速原型 → OpenAI text-embedding-3-small（便宜、好用）
2. 追求精度 → OpenAI text-embedding-3-large 或 BGE-M3
3. 私有化部署 → BGE-M3 或 text2vec-large-chinese
4. 多语言场景 → BGE-M3（中英日韩全支持）
5. 预算敏感 → 开源模型 + 本地部署
"""
```

### 2.4 代码示例：生成和比较 Embedding

```python
"""
完整示例：使用 OpenAI API 生成 Embedding 并计算相似度。

运行前提：
  pip install openai numpy rich
  export OPENAI_API_KEY="sk-xxx"
"""

import os
import numpy as np
from openai import OpenAI
from rich.console import Console
from rich.table import Table

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
console = Console()


def get_embedding(text: str, model: str = "text-embedding-3-small") -> list[float]:
    """获取单条文本的 Embedding 向量。"""
    response = client.embeddings.create(
        input=text,
        model=model,
    )
    return response.data[0].embedding


def get_embeddings_batch(texts: list[str], model: str = "text-embedding-3-small") -> list[list[float]]:
    """批量获取 Embedding（OpenAI 支持一次请求多条文本）。"""
    response = client.embeddings.create(
        input=texts,
        model=model,
    )
    # 按 index 排序确保顺序正确
    return [item.embedding for item in sorted(response.data, key=lambda x: x.index)]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """余弦相似度。"""
    a_np, b_np = np.array(a), np.array(b)
    return float(np.dot(a_np, b_np) / (np.linalg.norm(a_np) * np.linalg.norm(b_np)))


# === 演示：语义相似度 ===

documents = [
    "Python 是一种流行的编程语言",
    "Python 是广泛使用的脚本语言",
    "今天天气真好，适合出去玩",
    "机器学习需要大量的计算资源",
    "深度学习是机器学习的一个子领域",
]

query = "Python 编程语言怎么样"

console.print(f"\n[bold cyan]查询：[/bold cyan] {query}\n")

# 批量生成 Embedding
all_texts = [query] + documents
all_embeddings = get_embeddings_batch(all_texts)
query_embedding = all_embeddings[0]
doc_embeddings = all_embeddings[1:]

# 计算相似度并展示
table = Table(title="语义相似度排序")
table.add_column("文档", style="white")
table.add_column("相似度", style="green", justify="right")

scores = [(doc, cosine_similarity(query_embedding, emb))
          for doc, emb in zip(documents, doc_embeddings)]
scores.sort(key=lambda x: x[1], reverse=True)

for doc, score in scores:
    table.add_row(doc, f"{score:.4f}")

console.print(table)

# 预期输出（相似度从高到低）：
# 1. "Python 是一种流行的编程语言"       ~0.90
# 2. "Python 是广泛使用的脚本语言"       ~0.87
# 3. "机器学习需要大量的计算资源"        ~0.45
# 4. "深度学习是机器学习的一个子领域"    ~0.40
# 5. "今天天气真好，适合出去玩"          ~0.15
```

```python
"""
进阶示例：使用 sentence-transformers 在本地生成 Embedding（无需 API）。

运行前提：
  pip install sentence-transformers numpy
"""

import numpy as np
from sentence_transformers import SentenceTransformer

# 加载模型（首次运行会自动下载，约 500MB）
model = SentenceTransformer("BAAI/bge-small-zh-v1.5")  # 中文小模型，约 90MB

# 生成 Embedding
texts = [
    "RAG 是检索增强生成的缩写",
    "RAG 全称是 Retrieval-Augmented Generation",
    "今天中午吃什么",
]

embeddings = model.encode(texts)
print(f"Embedding 维度: {embeddings.shape}")  # (3, 512)

# 计算相似度矩阵
similarity_matrix = np.inner(embeddings, embeddings)
for i in range(len(texts)):
    for j in range(len(texts)):
        print(f"[{i}] vs [{j}]: {similarity_matrix[i][j]:.4f}  |  {texts[i][:15]}... vs {texts[j][:15]}...")
```

---

## 第 3 章：向量数据库

### 3.1 为什么需要向量数据库

传统数据库用精确匹配查询（`WHERE name = '张三'`），
但语义搜索需要"找最相似的 Top-K 个结果"——这是向量数据库的核心能力。

```
传统数据库：  SELECT * FROM docs WHERE content LIKE '%Python%'
             → 只能精确匹配关键词

向量数据库：  找出与查询向量最相似的 Top-5 文档向量
             → 语义理解，"Python语言" 也能匹配到 "编程"
```

**主流向量数据库对比：**

| 特性 | ChromaDB | Qdrant | Milvus | Weaviate | Pinecone |
|------|----------|--------|--------|----------|----------|
| 类型 | 嵌入式 | 独立服务 | 独立服务 | 独立服务 | 云服务 |
| 部署 | 零配置 | Docker | Docker/K8s | Docker | SaaS |
| 适合 | 原型/小规模 | 中大规模 | 大规模 | 中大规模 | 不想运维 |
| Python SDK | 优秀 | 好 | 好 | 好 | 好 |
| 元数据过滤 | 支持 | 强 | 强 | 强 | 支持 |
| 最大规模 | 百万级 | 十亿级 | 十亿级 | 十亿级 | 十亿级 |

### 3.2 ChromaDB 从入门到精通

```python
"""
ChromaDB 完整教程：从安装到高级用法。

运行前提：
  pip install chromadb openai
  export OPENAI_API_KEY="sk-xxx"
"""

import chromadb
from chromadb.utils import embedding_functions
import os

# ============================================================
# 1. 创建客户端
# ============================================================

# 内存模式（开发测试，数据不持久化）
client = chromadb.Client()

# 持久化模式（数据保存到磁盘）
# client = chromadb.PersistentClient(path="./chroma_data")

print("ChromaDB 客户端已创建")


# ============================================================
# 2. 创建集合（Collection）
# ============================================================

# 使用 OpenAI Embedding 函数
openai_ef = embedding_functions.OpenAIEmbeddingFunction(
    api_key=os.getenv("OPENAI_API_KEY"),
    model_name="text-embedding-3-small",
)

# 创建集合
collection = client.get_or_create_collection(
    name="my_documents",
    embedding_function=openai_ef,
    metadata={"description": "我的文档集合"},
)

print(f"集合已创建: {collection.name}")


# ============================================================
# 3. 添加文档
# ============================================================

# ChromaDB 会自动将文本转为 Embedding
collection.add(
    documents=[
        "Python 是一种解释型、面向对象的高级编程语言",
        "JavaScript 是 Web 前端开发的核心语言",
        "机器学习是人工智能的一个分支",
        "深度学习使用多层神经网络处理复杂数据",
        "RAG 将检索与生成结合，增强 LLM 的回答质量",
    ],
    ids=["doc1", "doc2", "doc3", "doc4", "doc5"],
    metadatas=[
        {"source": "wiki", "topic": "programming"},
        {"source": "wiki", "topic": "programming"},
        {"source": "textbook", "topic": "ai"},
        {"source": "textbook", "topic": "ai"},
        {"source": "blog", "topic": "ai"},
    ],
)

print(f"已添加 {collection.count()} 条文档")


# ============================================================
# 4. 查询（最常用的功能）
# ============================================================

# 基本查询：找最相似的 3 条
results = collection.query(
    query_texts=["什么是编程语言"],
    n_results=3,
)

print("\n--- 基本查询：'什么是编程语言' ---")
for i, (doc, dist) in enumerate(zip(results["documents"][0], results["distances"][0])):
    print(f"  [{i+1}] 相似度={1-dist:.4f}  {doc}")


# ============================================================
# 5. 带元数据过滤的查询
# ============================================================

# 只在 AI 相关文档中搜索
results_filtered = collection.query(
    query_texts=["神经网络"],
    n_results=3,
    where={"topic": "ai"},  # 元数据过滤
)

print("\n--- 过滤查询（topic='ai'）：'神经网络' ---")
for i, doc in enumerate(results_filtered["documents"][0]):
    print(f"  [{i+1}] {doc}")


# 复合过滤条件
results_complex = collection.query(
    query_texts=["人工智能"],
    n_results=5,
    where={
        "$and": [
            {"topic": "ai"},
            {"source": {"$in": ["textbook", "blog"]}},
        ]
    },
)


# ============================================================
# 6. 更新和删除
# ============================================================

# 更新文档
collection.update(
    ids=["doc1"],
    documents=["Python 是一种极其流行的编程语言，广泛用于 AI 和数据科学"],
    metadatas=[{"source": "wiki", "topic": "programming", "updated": True}],
)

# 删除文档
# collection.delete(ids=["doc2"])

# 查看集合统计
print(f"\n集合统计: {collection.count()} 条文档")


# ============================================================
# 7. 获取文档（非语义搜索）
# ============================================================

# 直接按 ID 获取
docs = collection.get(ids=["doc1", "doc3"])
print("\n--- 按 ID 获取 ---")
for doc, meta in zip(docs["documents"], docs["metadatas"]):
    print(f"  {doc}  |  {meta}")

# 获取所有文档
all_docs = collection.get()
print(f"\n全部文档数: {len(all_docs['ids'])}")
```

### 3.3 ChromaDB 高级用法

```python
"""
ChromaDB 高级特性：自定义 Embedding、批量操作、持久化管理。
"""

import chromadb
from chromadb.config import Settings
import numpy as np


# ============================================================
# 自定义 Embedding 函数
# ============================================================

class CustomEmbeddingFunction(chromadb.EmbeddingFunction):
    """使用 sentence-transformers 的自定义 Embedding 函数。"""

    def __init__(self, model_name: str = "BAAI/bge-small-zh-v1.5"):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name)

    def __call__(self, input: chromadb.Documents) -> chromadb.Embeddings:
        embeddings = self.model.encode(input)
        return embeddings.tolist()


# 使用自定义 Embedding
client = chromadb.PersistentClient(path="./chroma_data_custom")
custom_ef = CustomEmbeddingFunction()

collection = client.get_or_create_collection(
    name="custom_embed_docs",
    embedding_function=custom_ef,
)


# ============================================================
# 批量操作（大量数据时推荐分批添加）
# ============================================================

def batch_add(collection, documents, ids, metadatas=None, batch_size=100):
    """分批添加文档，避免单次请求过大。"""
    total = len(documents)
    for i in range(0, total, batch_size):
        end = min(i + batch_size, total)
        kwargs = {
            "documents": documents[i:end],
            "ids": ids[i:end],
        }
        if metadatas:
            kwargs["metadatas"] = metadatas[i:end]
        collection.add(**kwargs)
        print(f"  已添加 {end}/{total}")


# 模拟大量文档
docs = [f"这是第 {i} 条测试文档，内容编号 {i}" for i in range(500)]
ids = [f"doc_{i}" for i in range(500)]
metadatas = [{"batch": i // 100, "index": i} for i in range(500)]

batch_add(collection, docs, ids, metadatas, batch_size=50)
print(f"总共添加 {collection.count()} 条文档")


# ============================================================
# 持久化管理
# ============================================================

# 列出所有集合
collections = client.list_collections()
print(f"现有集合: {[c.name for c in collections]}")

# 删除集合
# client.delete_collection("old_collection")

# 重命名集合（ChromaDB 0.4+ 支持）
# client.rename_collection("old_name", "new_name")
```

---

## 第 4 章：文档处理与分块

### 4.1 文档加载

```python
"""
支持多种格式的文档加载器。
"""

import os
from pathlib import Path


def load_txt(file_path: str) -> str:
    """加载纯文本文件。"""
    with open(file_path, "r", encoding="utf-8") as f:
        return f.read()


def load_markdown(file_path: str) -> str:
    """加载 Markdown 文件（与 TXT 类似，但保留格式标记）。"""
    with open(file_path, "r", encoding="utf-8") as f:
        return f.read()


def load_pdf(file_path: str) -> str:
    """加载 PDF 文件并提取文本。"""
    from pypdf import PdfReader
    reader = PdfReader(file_path)
    text_parts = []
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text_parts.append(page_text)
    return "\n\n".join(text_parts)


def load_html(file_path: str) -> str:
    """加载 HTML 文件并提取纯文本。"""
    from langchain_community.document_loaders import BSHTMLLoader
    loader = BSHTMLLoader(file_path)
    docs = loader.load()
    return "\n\n".join(doc.page_content for doc in docs)


def load_directory(dir_path: str, extensions: list[str] = None) -> list[dict]:
    """批量加载目录下的所有指定类型文件。"""
    if extensions is None:
        extensions = [".txt", ".md", ".pdf"]

    results = []
    dir_path = Path(dir_path)

    for ext in extensions:
        for file_path in dir_path.rglob(f"*{ext}"):
            try:
                if ext == ".pdf":
                    content = load_pdf(str(file_path))
                elif ext in (".txt", ".md"):
                    content = load_txt(str(file_path))
                else:
                    continue
                results.append({
                    "content": content,
                    "source": str(file_path),
                    "filename": file_path.name,
                })
            except Exception as e:
                print(f"加载失败 {file_path}: {e}")

    return results


# 使用示例
# docs = load_directory("./my_documents")
# for doc in docs:
#     print(f"{doc['filename']}: {len(doc['content'])} 字符")
```

### 4.2 分块策略详解

分块（Chunking）是 RAG 中最关键的环节之一。分块质量直接影响检索效果。

**为什么需要分块？**

```
完整文档（如 100 页 PDF）
  ├── 太长，超出 Embedding 模型的 Token 限制
  ├── 太长，检索粒度太粗，返回整篇文档没有意义
  └── 需要切分成较小的片段，每个片段聚焦一个主题
```

**分块策略对比：**

| 策略 | 优点 | 缺点 | 适用场景 |
|------|------|------|---------|
| 固定大小 | 实现简单、速度快 | 可能切断语义 | 快速原型 |
| 递归字符 | 按自然分隔符切分 | 仍可能切断语义 | 通用场景（推荐起步） |
| 语义分块 | 基于语义相似度分组 | 计算量大 | 高质量要求 |
| 按标题/段落 | 保留文档结构 | 依赖文档格式 | 结构化文档 |

### 4.3 代码示例：4 种分块实现

```python
"""
4 种分块策略的完整实现。
"""

import re
from typing import Optional


# ============================================================
# 策略 1：固定大小分块（Fixed-size Chunking）
# ============================================================

def fixed_size_chunks(
    text: str,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
) -> list[str]:
    """按固定字符数切分文本。

    Args:
        text: 原始文本
        chunk_size: 每个块的最大字符数
        chunk_overlap: 相邻块的重叠字符数

    Returns:
        分块后的文本列表
    """
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start = end - chunk_overlap
    return chunks


# ============================================================
# 策略 2：递归字符分块（Recursive Character Splitting）
# ============================================================

def recursive_character_chunks(
    text: str,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
    separators: Optional[list[str]] = None,
) -> list[str]:
    """递归地按分隔符切分文本。

    优先使用大粒度分隔符（如段落分隔符），如果切分后仍然太大，
    则递归使用更小粒度的分隔符。

    Args:
        text: 原始文本
        chunk_size: 每个块的目标大小
        chunk_overlap: 重叠大小
        separators: 分隔符列表（从大粒度到小粒度）

    Returns:
        分块后的文本列表
    """
    if separators is None:
        separators = ["\n\n", "\n", "。", "！", "？", ". ", " ", ""]

    def _split_text(text: str, separators: list[str]) -> list[str]:
        """递归切分。"""
        if len(text) <= chunk_size:
            return [text]

        # 尝试每个分隔符
        for sep in separators:
            if sep == "":
                # 最后手段：按字符切分
                return [text[i:i+chunk_size] for i in range(0, len(text), chunk_size - chunk_overlap)]

            splits = text.split(sep)
            if len(splits) <= 1:
                continue

            # 合并小块
            merged = []
            current = ""
            for split in splits:
                candidate = current + sep + split if current else split
                if len(candidate) <= chunk_size:
                    current = candidate
                else:
                    if current:
                        merged.append(current)
                    current = split
            if current:
                merged.append(current)

            # 递归处理仍然过大的块
            result = []
            for m in merged:
                if len(m) > chunk_size:
                    result.extend(_split_text(m, separators[1:]))
                else:
                    result.append(m)
            return result

        return [text]

    raw_chunks = _split_text(text, separators)

    # 添加重叠
    if chunk_overlap > 0 and len(raw_chunks) > 1:
        overlapped = [raw_chunks[0]]
        for i in range(1, len(raw_chunks)):
            prev_tail = raw_chunks[i-1][-chunk_overlap:]
            overlapped.append(prev_tail + raw_chunks[i])
        return overlapped

    return raw_chunks


# ============================================================
# 策略 3：语义分块（Semantic Chunking）
# ============================================================

def semantic_chunks(
    text: str,
    embed_fn,
    similarity_threshold: float = 0.75,
    max_chunk_size: int = 1000,
) -> list[str]:
    """基于语义相似度的分块。

    思路：先按句子切分，计算相邻句子的 Embedding 相似度，
    当相似度低于阈值时断开，形成新的块。

    Args:
        text: 原始文本
        embed_fn: Embedding 函数，接受 str 返回 list[float]
        similarity_threshold: 相似度阈值，低于此值则断开
        max_chunk_size: 单块最大字符数

    Returns:
        分块后的文本列表
    """
    import numpy as np

    # 按句子切分
    sentences = re.split(r'(?<=[。！？.!?])\s*', text)
    sentences = [s.strip() for s in sentences if s.strip()]

    if len(sentences) <= 1:
        return [text]

    # 计算每个句子的 Embedding
    embeddings = [embed_fn(s) for s in sentences]

    # 计算相邻句子的相似度
    similarities = []
    for i in range(len(embeddings) - 1):
        a, b = np.array(embeddings[i]), np.array(embeddings[i+1])
        sim = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
        similarities.append(sim)

    # 在相似度低于阈值处断开
    chunks = []
    current_chunk = [sentences[0]]

    for i, sim in enumerate(similarities):
        current_text = " ".join(current_chunk + [sentences[i+1]])
        if sim < similarity_threshold or len(current_text) > max_chunk_size:
            chunks.append(" ".join(current_chunk))
            current_chunk = [sentences[i+1]]
        else:
            current_chunk.append(sentences[i+1])

    if current_chunk:
        chunks.append(" ".join(current_chunk))

    return chunks


# ============================================================
# 策略 4：按标题/段落分块（Structural Chunking）
# ============================================================

def markdown_header_chunks(text: str, max_chunk_size: int = 1500) -> list[dict]:
    """按 Markdown 标题结构分块。

    保留文档的层次结构信息，每个块包含其所属的标题路径。

    Args:
        text: Markdown 文本
        max_chunk_size: 单块最大字符数（超过则用递归分块进一步切分）

    Returns:
        分块列表，每个元素包含 content 和 metadata（标题路径）
    """
    lines = text.split("\n")
    chunks = []
    current_headers = {}  # {level: header_text}
    current_content = []

    def _flush():
        if current_content:
            content = "\n".join(current_content).strip()
            if content:
                # 构建标题路径
                header_path = " > ".join(
                    current_headers[k] for k in sorted(current_headers.keys())
                )
                if len(content) <= max_chunk_size:
                    chunks.append({
                        "content": content,
                        "metadata": {"header_path": header_path},
                    })
                else:
                    # 过大的块进一步切分
                    sub_chunks = recursive_character_chunks(content, max_chunk_size)
                    for i, sc in enumerate(sub_chunks):
                        chunks.append({
                            "content": sc,
                            "metadata": {"header_path": header_path, "sub_index": i},
                        })

    for line in lines:
        # 检测 Markdown 标题
        header_match = re.match(r'^(#{1,6})\s+(.+)$', line)
        if header_match:
            _flush()
            current_content = []
            level = len(header_match.group(1))
            header_text = header_match.group(2).strip()
            # 清除更低层级的标题
            current_headers = {k: v for k, v in current_headers.items() if k < level}
            current_headers[level] = header_text
        else:
            current_content.append(line)

    _flush()
    return chunks


# ============================================================
# 演示对比
# ============================================================

sample_text = """
# 第一章：人工智能概述

人工智能（Artificial Intelligence，AI）是计算机科学的一个分支。
它试图理解智能的本质，并在此基础上生产出能以人类智能方式做出反应的智能机器。

## 1.1 什么是机器学习

机器学习是人工智能的核心技术之一。
它使计算机能够从数据中学习，而无需被显式编程。
常见的机器学习方法包括监督学习、无监督学习和强化学习。

## 1.2 什么是深度学习

深度学习是机器学习的一个子领域。
它使用多层神经网络来处理复杂的模式识别任务。
近年来，深度学习在图像识别、自然语言处理等领域取得了突破性进展。

# 第二章：RAG 技术

RAG（Retrieval-Augmented Generation）是一种增强大语言模型的技术。
它通过检索外部知识库来提供更准确、更有据可依的回答。
"""

print("=== 策略 1: 固定大小分块 ===")
chunks = fixed_size_chunks(sample_text, chunk_size=200, chunk_overlap=30)
for i, c in enumerate(chunks):
    print(f"  块 {i} ({len(c)} 字符): {c[:60]}...")

print("\n=== 策略 2: 递归字符分块 ===")
chunks = recursive_character_chunks(sample_text, chunk_size=200, chunk_overlap=30)
for i, c in enumerate(chunks):
    print(f"  块 {i} ({len(c)} 字符): {c[:60]}...")

print("\n=== 策略 4: 按标题分块 ===")
chunks = markdown_header_chunks(sample_text, max_chunk_size=500)
for i, c in enumerate(chunks):
    print(f"  块 {i} [{c['metadata']['header_path']}]: {c['content'][:60]}...")
```

### 4.4 分块大小和重叠的选择

```python
"""
分块参数选择指南（经验值）。

参考数据：
- Embedding 模型通常处理 256-512 Token 效果最好
- 1 个中文字 ≈ 1-2 个 Token
- 1 个英文单词 ≈ 1 个 Token
"""

CHUNKING_GUIDELINES = {
    "快速问答": {
        "chunk_size": 200,
        "chunk_overlap": 20,
        "说明": "小块，检索精确，适合短问题",
    },
    "通用文档": {
        "chunk_size": 500,
        "chunk_overlap": 50,
        "说明": "平衡大小，适合大多数场景（推荐起步）",
    },
    "长文档分析": {
        "chunk_size": 1000,
        "chunk_overlap": 100,
        "说明": "大块，保留更多上下文，适合深度分析",
    },
    "学术论文": {
        "chunk_size": 800,
        "chunk_overlap": 100,
        "说明": "中大块，保留论证链条",
    },
    "代码仓库": {
        "chunk_size": 1500,
        "chunk_overlap": 100,
        "说明": "大块，按函数/类切分",
    },
}

# 经验法则
rules = """
分块选择经验法则：
1. chunk_size: 从 500 开始，根据效果调整
2. chunk_overlap: 通常设为 chunk_size 的 10%-20%
3. 太小 → 丢失上下文，检索到的片段缺乏足够信息
4. 太大 → 检索不精确，噪声多，且消耗更多 Token
5. 始终用实际问题测试你的分块效果
"""
```

---

## 第 5 章：构建基础 RAG Pipeline

### 5.1 完整流程概览

```
┌──────────┐    ┌──────────┐    ┌──────────┐    ┌──────────┐
│  加载文档  │───▶│  分块     │───▶│  嵌入     │───▶│  存储     │
│  Load     │    │  Chunk    │    │  Embed    │    │  Store    │
└──────────┘    └──────────┘    └──────────┘    └──────────┘
                                                      │
                                                      ▼
┌──────────┐    ┌──────────┐    ┌──────────┐    ┌──────────┐
│  生成回答  │◀──│  增强     │◀──│  检索     │◀──│  查询     │
│  Generate │    │  Augment  │    │  Retrieve │    │  Query    │
└──────────┘    └──────────┘    └──────────┘    └──────────┘
```

### 5.2 完整 RAG Pipeline（可运行）

```python
"""
完整 RAG Pipeline 实现 —— 从零构建一个可运行的问答系统。

运行前提：
  pip install openai chromadb numpy rich
  export OPENAI_API_KEY="sk-xxx"

用法：
  python basic_rag.py                    # 使用示例数据
  python basic_rag.py --dir ./docs      # 加载指定目录的文档
"""

import os
import re
import argparse
import numpy as np
from typing import Optional
from dataclasses import dataclass, field
from openai import OpenAI
import chromadb
from chromadb.utils import embedding_functions
from rich.console import Console
from rich.panel import Panel
from rich.markdown import Markdown

console = Console()


# ============================================================
# 数据结构
# ============================================================

@dataclass
class Chunk:
    """文档块。"""
    content: str
    source: str = ""
    metadata: dict = field(default_factory=dict)


@dataclass
class SearchResult:
    """检索结果。"""
    chunk: Chunk
    score: float


# ============================================================
# 文档处理模块
# ============================================================

class DocumentProcessor:
    """文档加载和分块。"""

    @staticmethod
    def load_text(text: str, source: str = "manual") -> list[Chunk]:
        """从文本字符串创建文档块。"""
        return [Chunk(content=text, source=source)]

    @staticmethod
    def load_file(file_path: str) -> list[Chunk]:
        """从文件加载文档。"""
        with open(file_path, "r", encoding="utf-8") as f:
            text = f.read()
        return [Chunk(content=text, source=file_path)]

    @staticmethod
    def chunk_text(
        chunks: list[Chunk],
        chunk_size: int = 500,
        chunk_overlap: int = 50,
    ) -> list[Chunk]:
        """将文档块切分为更小的块（递归字符分块策略）。"""
        separators = ["\n\n", "\n", "。", "！", "？", ". ", " "]
        result = []

        for chunk in chunks:
            text = chunk.content
            if len(text) <= chunk_size:
                result.append(chunk)
                continue

            # 递归切分
            sub_chunks = _recursive_split(text, separators, chunk_size, chunk_overlap)
            for i, sc in enumerate(sub_chunks):
                result.append(Chunk(
                    content=sc,
                    source=chunk.source,
                    metadata={**chunk.metadata, "chunk_index": i},
                ))

        return result


def _recursive_split(text, separators, chunk_size, chunk_overlap):
    """递归切分辅助函数。"""
    if len(text) <= chunk_size:
        return [text]

    for sep in separators:
        if sep == "":
            result = []
            for i in range(0, len(text), chunk_size - chunk_overlap):
                result.append(text[i:i + chunk_size])
            return result

        parts = text.split(sep)
        if len(parts) <= 1:
            continue

        merged = []
        current = ""
        for part in parts:
            candidate = current + sep + part if current else part
            if len(candidate) <= chunk_size:
                current = candidate
            else:
                if current:
                    merged.append(current)
                current = part
        if current:
            merged.append(current)

        result = []
        for m in merged:
            if len(m) > chunk_size:
                result.extend(_recursive_split(m, separators[1:], chunk_size, chunk_overlap))
            else:
                result.append(m)
        return result

    return [text]


# ============================================================
# 向量存储模块
# ============================================================

class VectorStore:
    """基于 ChromaDB 的向量存储。"""

    def __init__(self, collection_name: str = "rag_collection", persist_dir: Optional[str] = None):
        openai_ef = embedding_functions.OpenAIEmbeddingFunction(
            api_key=os.getenv("OPENAI_API_KEY"),
            model_name="text-embedding-3-small",
        )

        if persist_dir:
            self.client = chromadb.PersistentClient(path=persist_dir)
        else:
            self.client = chromadb.Client()

        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            embedding_function=openai_ef,
        )

    def add_chunks(self, chunks: list[Chunk]) -> None:
        """将文档块添加到向量存储。"""
        documents = [c.content for c in chunks]
        ids = [f"chunk_{i}_{hash(c.content) % 100000}" for i, c in enumerate(chunks)]
        metadatas = [
            {"source": c.source, **c.metadata}
            for c in chunks
        ]
        self.collection.add(documents=documents, ids=ids, metadatas=metadatas)

    def search(self, query: str, top_k: int = 5) -> list[SearchResult]:
        """语义检索。"""
        results = self.collection.query(query_texts=[query], n_results=top_k)
        search_results = []
        for doc, dist, meta in zip(
            results["documents"][0],
            results["distances"][0],
            results["metadatas"][0],
        ):
            chunk = Chunk(content=doc, source=meta.get("source", ""), metadata=meta)
            search_results.append(SearchResult(chunk=chunk, score=1 - dist))
        return search_results


# ============================================================
# 生成模块
# ============================================================

class RAGGenerator:
    """RAG 生成器。"""

    def __init__(self, model: str = "gpt-4o-mini"):
        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        self.model = model

    def generate(self, query: str, context_chunks: list[SearchResult]) -> str:
        """基于检索结果生成回答。"""
        # 构建上下文
        context_parts = []
        for i, result in enumerate(context_chunks):
            context_parts.append(
                f"[文档 {i+1}] (来源: {result.chunk.source}, 相关度: {result.score:.2f})\n"
                f"{result.chunk.content}"
            )
        context = "\n\n".join(context_parts)

        prompt = f"""你是一个知识问答助手。请基于以下参考文档回答用户的问题。

要求：
1. 只基于提供的文档内容回答，不要编造信息
2. 如果文档中没有相关信息，请明确说明
3. 在回答中标注信息来源（如"根据文档1"）

参考文档：
{context}

用户问题：{query}

回答："""

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": "你是一个准确、有帮助的知识问答助手。"},
                {"role": "user", "content": prompt},
            ],
            temperature=0.1,  # 低温度，追求准确性
            max_tokens=1000,
        )
        return response.choices[0].message.content


# ============================================================
# RAG Pipeline（组装所有模块）
# ============================================================

class RAGPipeline:
    """完整的 RAG Pipeline。"""

    def __init__(self, persist_dir: Optional[str] = None):
        self.processor = DocumentProcessor()
        self.store = VectorStore(persist_dir=persist_dir)
        self.generator = RAGGenerator()

    def ingest(self, texts: list[str], sources: Optional[list[str]] = None) -> int:
        """摄入文档：加载 → 分块 → 嵌入 → 存储。"""
        if sources is None:
            sources = [f"doc_{i}" for i in range(len(texts))]

        # 加载
        all_chunks = []
        for text, source in zip(texts, sources):
            all_chunks.extend(self.processor.load_text(text, source))

        # 分块
        chunks = self.processor.chunk_text(all_chunks, chunk_size=500, chunk_overlap=50)
        console.print(f"[green]已分块: {len(chunks)} 个块[/green]")

        # 嵌入 + 存储
        self.store.add_chunks(chunks)
        console.print(f"[green]已存入向量数据库[/green]")

        return len(chunks)

    def query(self, question: str, top_k: int = 3) -> dict:
        """查询：检索 → 增强 → 生成。"""
        # 检索
        results = self.store.search(question, top_k=top_k)
        console.print(f"[blue]检索到 {len(results)} 个相关块[/blue]")
        for r in results:
            console.print(f"  - [{r.score:.3f}] {r.chunk.content[:80]}...")

        # 生成
        answer = self.generator.generate(question, results)

        return {
            "question": question,
            "answer": answer,
            "sources": [
                {"content": r.chunk.content[:200], "score": r.score, "source": r.chunk.source}
                for r in results
            ],
        }


# ============================================================
# 主程序
# ============================================================

def main():
    """运行 RAG Demo。"""
    # 示例知识库
    knowledge_base = [
        """Python 是一种广泛使用的高级编程语言，由 Guido van Rossum 于 1991 年创建。
Python 以其简洁的语法和丰富的库生态而闻名。它支持多种编程范式，包括面向对象、
函数式和过程式编程。Python 在数据科学、人工智能、Web 开发、自动化运维等领域
都有广泛应用。""",

        """机器学习是人工智能的核心分支，使计算机能够从数据中自动学习和改进。
主要分为三类：监督学习（如分类和回归）、无监督学习（如聚类和降维）
和强化学习（如游戏 AI 和机器人控制）。常见的机器学习算法包括决策树、
随机森林、支持向量机、K 近邻和神经网络。""",

        """RAG（Retrieval-Augmented Generation，检索增强生成）是一种将信息检索与
文本生成相结合的技术。它的工作流程是：首先从知识库中检索与用户问题相关的文档片段，
然后将这些片段作为上下文提供给大语言模型，最终由模型基于检索到的信息生成回答。
RAG 的优势在于可以减少幻觉、提供可追溯的信息来源、支持实时知识更新。""",

        """向量数据库是专门用于存储和检索高维向量的数据库系统。
与传统关系型数据库不同，向量数据库支持基于相似度的近似最近邻（ANN）搜索。
主流的向量数据库包括 ChromaDB、Milvus、Qdrant、Weaviate 和 Pinecone。
ChromaDB 以其零配置和 Python 友好而适合快速原型开发。""",

        """Embedding 是将文本映射到高维向量空间的技术。在这个空间中，语义相似的
文本向量距离更近。常用的 Embedding 模型包括 OpenAI 的 text-embedding-3-small
（1536 维）、BAAI 的 BGE 系列（1024 维）和 Jina 的 Embeddings 系列。
选择 Embedding 模型时需要考虑维度、最大 Token 数、多语言支持和部署方式。""",
    ]

    sources = ["python_intro", "machine_learning", "rag_intro", "vector_db", "embedding_intro"]

    # 构建 Pipeline
    console.print(Panel("[bold]RAG Pipeline Demo[/bold]", style="cyan"))
    pipeline = RAGPipeline()

    # 摄入文档
    console.print("\n[bold yellow]Step 1: 摄入文档[/bold yellow]")
    num_chunks = pipeline.ingest(knowledge_base, sources)
    console.print(f"共摄入 {num_chunks} 个文档块\n")

    # 交互式问答
    console.print("[bold yellow]Step 2: 开始问答[/bold yellow]")

    questions = [
        "什么是 RAG？它有什么优势？",
        "Python 是谁创建的？主要用在哪些领域？",
        "推荐一个适合快速原型的向量数据库",
        "Embedding 模型怎么选？",
    ]

    for q in questions:
        console.print(f"\n[bold cyan]Q: {q}[/bold cyan]")
        result = pipeline.query(q)
        console.print(Panel(Markdown(result["answer"]), title="回答", border_style="green"))


if __name__ == "__main__":
    main()
```

### 5.3 检索策略详解

```python
"""
3 种检索策略实现：向量检索、关键词检索、混合检索。
"""

import re
import numpy as np
from collections import Counter


# ============================================================
# 策略 1：向量检索（Vector Search）
# ============================================================

class VectorSearch:
    """基于 Embedding 的语义检索。"""

    def __init__(self, collection):
        self.collection = collection

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        """语义相似度检索。"""
        results = self.collection.query(query_texts=[query], n_results=top_k)
        return [
            {"content": doc, "score": 1 - dist, "method": "vector"}
            for doc, dist in zip(results["documents"][0], results["distances"][0])
        ]


# ============================================================
# 策略 2：关键词检索（BM25 / TF-IDF）
# ============================================================

class BM25Search:
    """基于 BM25 的关键词检索（简化实现）。"""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.documents = []
        self.doc_freqs = []  # 每个文档的词频
        self.idf = {}
        self.avg_dl = 0

    def fit(self, documents: list[str]) -> None:
        """建立索引。"""
        self.documents = documents
        n = len(documents)

        # 分词（中文简单按字符分，实际项目建议用 jieba）
        tokenized_docs = [self._tokenize(doc) for doc in documents]

        # 计算平均文档长度
        self.avg_dl = sum(len(d) for d in tokenized_docs) / n

        # 计算 IDF
        df = Counter()  # 文档频率
        self.doc_freqs = []
        for doc_tokens in tokenized_docs:
            tf = Counter(doc_tokens)
            self.doc_freqs.append(tf)
            for token in set(doc_tokens):
                df[token] += 1

        self.idf = {
            token: np.log((n - freq + 0.5) / (freq + 0.5) + 1)
            for token, freq in df.items()
        }

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        """BM25 检索。"""
        query_tokens = self._tokenize(query)
        scores = []

        for i, tf in enumerate(self.doc_freqs):
            score = 0
            dl = sum(tf.values())
            for token in query_tokens:
                if token not in tf:
                    continue
                term_freq = tf[token]
                idf = self.idf.get(token, 0)
                # BM25 公式
                numerator = term_freq * (self.k1 + 1)
                denominator = term_freq + self.k1 * (1 - self.b + self.b * dl / self.avg_dl)
                score += idf * numerator / denominator
            scores.append(score)

        # 取 Top-K
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [
            {"content": self.documents[i], "score": scores[i], "method": "bm25"}
            for i in top_indices if scores[i] > 0
        ]

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        """简单分词（中文按字符，英文按空格）。"""
        # 去除标点
        text = re.sub(r'[^\w\s一-鿿]', '', text)
        tokens = []
        for char in text:
            if '一' <= char <= '鿿':
                tokens.append(char)  # 中文单字
            elif char.isalnum():
                tokens.append(char.lower())
        # 合并连续英文字符
        merged = []
        current_en = ""
        for t in tokens:
            if t.isascii() and t.isalpha():
                current_en += t
            else:
                if current_en:
                    merged.append(current_en)
                    current_en = ""
                merged.append(t)
        if current_en:
            merged.append(current_en)
        return merged


# ============================================================
# 策略 3：混合检索（Hybrid Search）
# ============================================================

class HybridSearch:
    """融合向量检索和 BM25 的混合检索。"""

    def __init__(self, collection, documents: list[str], alpha: float = 0.7):
        """
        Args:
            collection: ChromaDB 集合
            documents: 文档列表（用于 BM25）
            alpha: 向量检索权重（1-alpha 为 BM25 权重）
                   alpha=1 纯向量检索，alpha=0 纯 BM25
        """
        self.vector_search = VectorSearch(collection)
        self.bm25_search = BM25Search()
        self.bm25_search.fit(documents)
        self.alpha = alpha

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        """混合检索：融合向量检索和 BM25 的结果。"""
        # 获取两种检索结果
        vector_results = self.vector_search.search(query, top_k=top_k * 2)
        bm25_results = self.bm25_search.search(query, top_k=top_k * 2)

        # 归一化分数
        vector_scores = {r["content"]: r["score"] for r in vector_results}
        bm25_scores = {r["content"]: r["score"] for r in bm25_results}

        all_contents = set(vector_scores.keys()) | set(bm25_scores.keys())

        # 归一化到 [0, 1]
        max_v = max(vector_scores.values()) if vector_scores else 1
        max_b = max(bm25_scores.values()) if bm25_scores else 1

        combined = []
        for content in all_contents:
            v_score = vector_scores.get(content, 0) / max_v if max_v > 0 else 0
            b_score = bm25_scores.get(content, 0) / max_b if max_b > 0 else 0
            final_score = self.alpha * v_score + (1 - self.alpha) * b_score
            combined.append({
                "content": content,
                "score": final_score,
                "vector_score": v_score,
                "bm25_score": b_score,
                "method": "hybrid",
            })

        combined.sort(key=lambda x: x["score"], reverse=True)
        return combined[:top_k]


# ============================================================
# 重排序（Reranking）
# ============================================================

class CrossEncoderReranker:
    """使用交叉编码器进行重排序。

    思路：检索返回 Top-K 个候选，然后用更精确的模型对 (query, doc) 对
    进行重新打分，得到更准确的排序。
    """

    def __init__(self, model_name: str = "BAAI/bge-reranker-base"):
        from sentence_transformers import CrossEncoder
        self.model = CrossEncoder(model_name)

    def rerank(self, query: str, documents: list[dict], top_k: int = 3) -> list[dict]:
        """对检索结果进行重排序。"""
        pairs = [(query, doc["content"]) for doc in documents]
        scores = self.model.predict(pairs)

        for i, score in enumerate(scores):
            documents[i]["rerank_score"] = float(score)

        documents.sort(key=lambda x: x["rerank_score"], reverse=True)
        return documents[:top_k]


def demo_retrieval_strategies():
    """演示 3 种检索策略的对比。"""
    documents = [
        "Python 是一种流行的编程语言，广泛用于数据科学和人工智能",
        "机器学习需要大量训练数据和计算资源",
        "深度学习是机器学习的子领域，使用神经网络处理复杂任务",
        "自然语言处理是 AI 的重要分支，处理人类语言",
        "计算机视觉让机器能够理解和分析图像",
        "RAG 技术结合检索和生成来增强大语言模型",
        "向量数据库用于存储和检索高维向量",
        "ChromaDB 是一个轻量级的开源向量数据库",
    ]

    query = "人工智能相关的编程技术"

    print(f"查询: {query}\n")

    # BM25 检索
    bm25 = BM25Search()
    bm25.fit(documents)
    bm25_results = bm25.search(query, top_k=3)
    print("BM25 检索结果:")
    for r in bm25_results:
        print(f"  [{r['score']:.4f}] {r['content'][:50]}")

    print("\n提示: 向量检索和混合检索需要先初始化 ChromaDB，参考上方完整代码。")
```

---

## 第 6 章：高级 RAG 技术

### 6.1 Agentic RAG

让 Agent 自主决定是否需要检索、检索什么、以及如何使用检索结果。

```python
"""
Agentic RAG：Agent 控制检索流程。

核心思想：不是每次都检索，而是让 Agent 判断：
  1. 这个问题需要检索吗？（有些问题 LLM 自己就能回答）
  2. 应该检索什么？（可能需要改写查询）
  3. 检索结果够用吗？（不够就换个角度再检索）
"""

import os
import json
from openai import OpenAI

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


class AgenticRAG:
    """Agentic RAG 实现。"""

    def __init__(self, vector_store, llm_model: str = "gpt-4o-mini"):
        self.store = vector_store
        self.model = llm_model
        self.tools = [
            {
                "type": "function",
                "function": {
                    "name": "search_knowledge_base",
                    "description": "从知识库中检索相关文档。当你不确定答案或需要查找具体信息时使用。",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": "检索查询，可以是改写后的查询",
                            },
                            "top_k": {
                                "type": "integer",
                                "description": "返回结果数量，默认3",
                            },
                        },
                        "required": ["query"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "generate_answer",
                    "description": "基于已有的信息生成最终回答。",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "answer": {
                                "type": "string",
                                "description": "最终回答内容",
                            },
                            "confidence": {
                                "type": "string",
                                "enum": ["high", "medium", "low"],
                                "description": "回答的置信度",
                            },
                        },
                        "required": ["answer", "confidence"],
                    },
                },
            },
        ]

    def search_knowledge_base(self, query: str, top_k: int = 3) -> str:
        """检索知识库。"""
        results = self.store.search(query, top_k=top_k)
        docs = []
        for r in results:
            docs.append(f"[相关度:{r.score:.2f}] {r.chunk.content}")
        return "\n\n".join(docs) if docs else "未找到相关文档"

    def generate_answer(self, answer: str, confidence: str) -> str:
        """生成最终回答。"""
        return f"[置信度: {confidence}] {answer}"

    def query(self, question: str, max_iterations: int = 3) -> dict:
        """Agent 式问答：LLM 自主决定检索策略。"""
        messages = [
            {
                "role": "system",
                "content": (
                    "你是一个智能问答助手。你可以使用 search_knowledge_base 工具检索知识库。\n"
                    "策略：\n"
                    "1. 先判断问题是否需要检索（常识性问题可直接回答）\n"
                    "2. 如果需要检索，思考最佳检索查询（可以改写原始问题）\n"
                    "3. 评估检索结果是否足够回答问题\n"
                    "4. 如果不够，尝试不同的查询重新检索\n"
                    "5. 最后用 generate_answer 给出最终回答"
                ),
            },
            {"role": "user", "content": question},
        ]

        trace = []  # 记录 Agent 的推理过程

        for iteration in range(max_iterations):
            response = client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=self.tools,
                tool_choice="auto",
            )

            message = response.choices[0].message
            messages.append(message)

            if message.tool_calls:
                for tool_call in message.tool_calls:
                    func_name = tool_call.function.name
                    args = json.loads(tool_call.function.arguments)

                    trace.append({
                        "iteration": iteration,
                        "action": func_name,
                        "args": args,
                    })

                    if func_name == "search_knowledge_base":
                        result = self.search_knowledge_base(
                            args["query"],
                            args.get("top_k", 3),
                        )
                    elif func_name == "generate_answer":
                        result = self.generate_answer(
                            args["answer"],
                            args["confidence"],
                        )
                        return {
                            "answer": args["answer"],
                            "confidence": args["confidence"],
                            "trace": trace,
                            "iterations": iteration + 1,
                        }
                    else:
                        result = "未知工具"

                    messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": result,
                    })
            else:
                # LLM 直接回答（没有调用工具）
                return {
                    "answer": message.content,
                    "confidence": "medium",
                    "trace": trace,
                    "iterations": iteration + 1,
                }

        return {
            "answer": "抱歉，经过多次尝试仍无法给出满意的回答。",
            "confidence": "low",
            "trace": trace,
            "iterations": max_iterations,
        }


# 使用示例
"""
# 初始化（假设已有 vector_store）
agentic = AgenticRAG(vector_store)

# 问一个需要检索的问题
result = agentic.query("RAG 技术的核心原理是什么？")
print(f"回答: {result['answer']}")
print(f"置信度: {result['confidence']}")
print(f"检索次数: {result['iterations']}")

# 问一个常识问题（Agent 可能直接回答，不检索）
result = agentic.query("1 + 1 等于几？")
print(f"回答: {result['answer']}")  # 直接回答，不走检索
"""
```

### 6.2 Corrective RAG

```python
"""
Corrective RAG：检索后评估结果质量，不合格则采取纠正措施。

流程：
  1. 检索文档
  2. 评估每个文档与问题的相关性
  3. 过滤掉不相关的文档
  4. 如果剩余文档不够，触发补充检索（如网络搜索）
  5. 基于高质量文档生成回答
"""


class CorrectiveRAG:
    """Corrective RAG 实现。"""

    def __init__(self, vector_store, llm_client: OpenAI, model: str = "gpt-4o-mini"):
        self.store = vector_store
        self.client = llm_client
        self.model = model

    def grade_documents(self, query: str, documents: list[dict]) -> list[dict]:
        """评估文档相关性（使用 LLM 打分）。"""
        graded = []
        for doc in documents:
            prompt = f"""请判断以下文档是否与用户问题相关。只回答 "relevant" 或 "irrelevant"。

用户问题: {query}
文档内容: {doc['content'][:500]}

回答（只写 relevant 或 irrelevant）："""

            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
                max_tokens=10,
            )
            grade = response.choices[0].message.content.strip().lower()
            doc["grade"] = "relevant" if "relevant" in grade and "irrelevant" not in grade else "irrelevant"
            graded.append(doc)

        return graded

    def query(self, question: str, top_k: int = 5, min_relevant: int = 2) -> dict:
        """带纠正的 RAG 查询。"""
        # Step 1: 检索
        results = self.store.search(question, top_k=top_k)
        documents = [
            {"content": r.chunk.content, "score": r.score}
            for r in results
        ]

        # Step 2: 评估相关性
        graded_docs = self.grade_documents(question, documents)
        relevant_docs = [d for d in graded_docs if d["grade"] == "relevant"]

        # Step 3: 纠正措施
        correction_applied = False
        if len(relevant_docs) < min_relevant:
            correction_applied = True
            # 改写查询，再次检索
            rewrite_prompt = f"请将以下问题改写为更适合搜索的形式（只输出改写后的问题）：\n{question}"
            rewrite_response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": rewrite_prompt}],
                temperature=0,
                max_tokens=100,
            )
            rewritten_query = rewrite_response.choices[0].message.content.strip()

            # 用改写后的查询重新检索
            new_results = self.store.search(rewritten_query, top_k=top_k)
            new_documents = [
                {"content": r.chunk.content, "score": r.score}
                for r in new_results
            ]
            new_graded = self.grade_documents(question, new_documents)
            relevant_docs.extend([d for d in new_graded if d["grade"] == "relevant"])

        # Step 4: 生成回答
        if not relevant_docs:
            return {
                "answer": "抱歉，在知识库中未找到与您问题相关的文档。",
                "relevant_count": 0,
                "correction_applied": correction_applied,
            }

        context = "\n\n".join(d["content"] for d in relevant_docs)
        prompt = f"""基于以下经过筛选的高质量文档回答问题。

文档：
{context}

问题：{question}

回答："""

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
        )

        return {
            "answer": response.choices[0].message.content,
            "relevant_count": len(relevant_docs),
            "total_retrieved": len(documents),
            "correction_applied": correction_applied,
        }
```

### 6.3 Self-RAG（自反思检索）

```python
"""
Self-RAG：生成过程中自我反思，决定是否需要更多检索。

核心思想：在生成每个部分时，模型自我评估：
  1. 是否需要检索？（[Retrieve] token）
  2. 检索结果是否相关？（[IsRel] token）
  3. 检索结果是否支持回答？（[IsSup] token）
  4. 回答是否有用？（[IsUse] token）
"""

import os
from openai import OpenAI

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


class SelfRAG:
    """Self-RAG 的简化实现。"""

    def __init__(self, vector_store, model: str = "gpt-4o-mini"):
        self.store = vector_store
        self.model = model

    def query(self, question: str) -> dict:
        """Self-RAG 式查询。"""
        reflections = []

        # Step 1: 判断是否需要检索
        need_retrieval = self._check_retrieval_need(question)
        reflections.append({"step": "retrieval_check", "need_retrieval": need_retrieval})

        if not need_retrieval:
            answer = self._direct_answer(question)
            return {"answer": answer, "retrieval_used": False, "reflections": reflections}

        # Step 2: 检索
        results = self.store.search(question, top_k=5)

        # Step 3: 评估检索结果的相关性
        relevant_results = []
        for r in results:
            is_relevant = self._check_relevance(question, r.chunk.content)
            reflections.append({
                "step": "relevance_check",
                "content_preview": r.chunk.content[:100],
                "is_relevant": is_relevant,
            })
            if is_relevant:
                relevant_results.append(r)

        # Step 4: 基于相关结果生成回答
        if not relevant_results:
            answer = self._direct_answer(question)
            reflections.append({"step": "fallback", "reason": "no relevant docs"})
            return {"answer": answer, "retrieval_used": True, "reflections": reflections}

        context = "\n\n".join(r.chunk.content for r in relevant_results)
        answer = self._generate_with_context(question, context)

        # Step 5: 自我评估回答质量
        is_supported = self._check_support(answer, context)
        reflections.append({"step": "support_check", "is_supported": is_supported})

        if not is_supported:
            # 回答可能有幻觉，添加警告
            answer = f"[注意：以下回答可能不完全基于提供的文档]\n{answer}"

        return {"answer": answer, "retrieval_used": True, "reflections": reflections}

    def _check_retrieval_need(self, question: str) -> bool:
        """判断问题是否需要检索。"""
        prompt = f"""判断以下问题是否需要查阅外部资料才能准确回答。
只回答 "yes" 或 "no"。

问题: {question}"""
        response = client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0, max_tokens=5,
        )
        return "yes" in response.choices[0].message.content.lower()

    def _check_relevance(self, question: str, document: str) -> bool:
        """判断文档与问题是否相关。"""
        prompt = f"""判断以下文档是否有助于回答问题。只回答 "yes" 或 "no"。

问题: {question}
文档: {document[:500]}"""
        response = client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0, max_tokens=5,
        )
        return "yes" in response.choices[0].message.content.lower()

    def _check_support(self, answer: str, context: str) -> bool:
        """判断回答是否有文档支持。"""
        prompt = f"""判断以下回答是否完全基于提供的文档内容。
只回答 "supported" 或 "unsupported"。

文档: {context[:1000]}
回答: {answer}"""
        response = client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0, max_tokens=15,
        )
        return "supported" in response.choices[0].message.content.lower()

    def _direct_answer(self, question: str) -> str:
        """直接用 LLM 回答（不检索）。"""
        response = client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": question}],
            temperature=0.3, max_tokens=500,
        )
        return response.choices[0].message.content

    def _generate_with_context(self, question: str, context: str) -> str:
        """基于上下文生成回答。"""
        prompt = f"""基于以下文档回答问题。只使用文档中的信息。

文档：
{context}

问题：{question}

回答："""
        response = client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1, max_tokens=500,
        )
        return response.choices[0].message.content
```

### 6.4 Multi-Query RAG

```python
"""
Multi-Query RAG：从多个角度改写查询，综合检索结果。

问题：用户的原始查询可能不够全面，遗漏某些相关内容。
解决：用 LLM 从不同角度生成多个查询，分别检索，合并去重。
"""


class MultiQueryRAG:
    """Multi-Query RAG 实现。"""

    def __init__(self, vector_store, model: str = "gpt-4o-mini"):
        self.store = vector_store
        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        self.model = model

    def generate_queries(self, question: str, num_queries: int = 3) -> list[str]:
        """从不同角度生成多个查询。"""
        prompt = f"""请从 {num_queries} 个不同角度改写以下问题，使其更全面。
每行一个改写后的问题，不要编号。

原始问题: {question}"""

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.7,
            max_tokens=200,
        )
        queries = response.choices[0].message.content.strip().split("\n")
        queries = [q.strip() for q in queries if q.strip()]
        return [question] + queries  # 加上原始查询

    def query(self, question: str, top_k: int = 3) -> dict:
        """Multi-Query 检索 + 生成。"""
        # 生成多角度查询
        queries = self.generate_queries(question)

        # 分别检索
        all_results = {}
        for q in queries:
            results = self.store.search(q, top_k=top_k)
            for r in results:
                content = r.chunk.content
                if content not in all_results or r.score > all_results[content]["score"]:
                    all_results[content] = {"content": content, "score": r.score, "query": q}

        # 按分数排序
        sorted_results = sorted(all_results.values(), key=lambda x: x["score"], reverse=True)
        context_docs = sorted_results[:top_k * 2]  # 取更多文档

        # 生成回答
        context = "\n\n".join(f"[来源查询: {d['query']}]\n{d['content']}" for d in context_docs)
        prompt = f"""基于以下从多个角度检索到的文档回答问题。

文档：
{context}

问题：{question}

回答："""

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
        )

        return {
            "answer": response.choices[0].message.content,
            "generated_queries": queries,
            "total_docs_retrieved": len(all_results),
            "docs_used": len(context_docs),
        }
```

### 6.5 Graph RAG 简介

```python
"""
Graph RAG：结合知识图谱增强 RAG。

核心思想：
  1. 从文档中提取实体和关系，构建知识图谱
  2. 查询时不仅做向量检索，还做图检索（找到相关实体的邻居）
  3. 将图结构信息融入回答

适用场景：
  - 需要理解实体间复杂关系的问题
  - 多跳推理（"A 的老板的公司的竞争对手是谁？"）
  - 事实核查（需要验证实体关系）

图构建示例：
"""

# 知识图谱示例结构
knowledge_graph = {
    "entities": {
        "python": {"type": "language", "description": "编程语言"},
        "guido": {"type": "person", "description": "Python 创始人"},
        "openai": {"type": "company", "description": "AI 公司"},
        "gpt4": {"type": "model", "description": "大语言模型"},
    },
    "relations": [
        ("guido", "created", "python"),
        ("openai", "developed", "gpt4"),
        ("gpt4", "supports", "python"),
    ],
}


class SimpleGraphRAG:
    """简化的 Graph RAG 实现（不依赖图数据库）。"""

    def __init__(self, vector_store, graph: dict = None):
        self.store = vector_store
        self.graph = graph or knowledge_graph

    def find_related_entities(self, query: str) -> list[dict]:
        """从查询中识别实体，查找图中的相关实体。"""
        # 简化实现：关键词匹配实体
        query_lower = query.lower()
        related = []

        for entity_id, entity_info in self.graph["entities"].items():
            if entity_id in query_lower or entity_info["description"] in query:
                # 找到匹配的实体，收集其关系
                neighbors = []
                for src, rel, tgt in self.graph["relations"]:
                    if src == entity_id:
                        neighbors.append(f"{entity_id} --{rel}--> {tgt}")
                    elif tgt == entity_id:
                        neighbors.append(f"{src} --{rel}--> {entity_id}")

                related.append({
                    "entity": entity_id,
                    "info": entity_info,
                    "relationships": neighbors,
                })

        return related

    def query(self, question: str, top_k: int = 3) -> dict:
        """Graph + Vector 混合检索。"""
        # 1. 向量检索
        vector_results = self.store.search(question, top_k=top_k)

        # 2. 图检索
        graph_results = self.find_related_entities(question)

        # 3. 合并上下文
        context_parts = []

        if vector_results:
            context_parts.append("=== 文档检索结果 ===")
            for r in vector_results:
                context_parts.append(r.chunk.content)

        if graph_results:
            context_parts.append("\n=== 知识图谱关系 ===")
            for entity in graph_results:
                context_parts.append(f"实体: {entity['entity']} ({entity['info']['description']})")
                for rel in entity["relationships"]:
                    context_parts.append(f"  {rel}")

        context = "\n".join(context_parts)

        return {
            "context": context,
            "vector_docs": len(vector_results),
            "graph_entities": len(graph_results),
        }
```

---

## 第 7 章：RAG 评估

### 7.1 评估指标体系

```python
"""
RAG 系统的 4 大核心评估指标。

┌─────────────────────────────────────────────────────────┐
│                    RAG 评估指标                          │
├──────────────────┬──────────────────────────────────────┤
│ 指标             │ 含义                                 │
├──────────────────┼──────────────────────────────────────┤
│ Faithfulness     │ 忠实度：回答是否忠于检索到的文档       │
│ Answer Relevance │ 回答相关性：回答是否切题              │
│ Context Precision│ 上下文精确度：检索到的文档是否相关     │
│ Context Recall   │ 上下文召回率：相关文档是否都被检索到了 │
└──────────────────┴──────────────────────────────────────┘

直觉理解：
- Faithfulness: "回答有没有编造文档中没有的内容？"
- Answer Relevance: "回答是不是在回答我问的问题？"
- Context Precision: "检索到的文档中，有多少是真正有用的？"
- Context Recall: "所有有用的文档，是不是都检索到了？"
"""
```

### 7.2 使用 RAGAS 进行自动化评估

```python
"""
使用 RAGAS 框架进行 RAG 系统的自动化评估。

运行前提：
  pip install ragas datasets openai
  export OPENAI_API_KEY="sk-xxx"
"""

import os
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
)


def create_evaluation_dataset() -> Dataset:
    """创建评估数据集。

    RAGAS 需要以下字段：
    - question: 用户问题
    - answer: RAG 系统生成的回答
    - contexts: 检索到的文档列表
    - ground_truth: 标准答案（用于 context_recall）
    """
    eval_data = {
        "question": [
            "什么是 RAG？",
            "Python 是什么时候创建的？",
            "推荐一个适合初学者的向量数据库？",
        ],
        "answer": [
            "RAG（检索增强生成）是一种结合信息检索和文本生成的技术。它从知识库中检索相关文档，然后将这些文档作为上下文提供给大语言模型来生成回答。",
            "Python 由 Guido van Rossum 于 1991 年创建，是一种高级编程语言。",
            "ChromaDB 是一个适合初学者的向量数据库，它零配置、Python 友好，适合快速原型开发。",
        ],
        "contexts": [
            [
                "RAG（Retrieval-Augmented Generation，检索增强生成）是一种将信息检索与文本生成相结合的技术。",
                "RAG 的优势在于可以减少幻觉、提供可追溯的信息来源、支持实时知识更新。",
            ],
            [
                "Python 是一种广泛使用的高级编程语言，由 Guido van Rossum 于 1991 年创建。",
            ],
            [
                "ChromaDB 是一个轻量级的开源向量数据库。",
                "ChromaDB 以其零配置和 Python 友好而适合快速原型开发。",
            ],
        ],
        "ground_truth": [
            "RAG 是检索增强生成技术，通过检索外部知识库文档并将其作为上下文来增强大语言模型的生成质量。",
            "Python 由 Guido van Rossum 于 1991 年创建。",
            "ChromaDB 适合初学者，零配置、Python 友好。",
        ],
    }
    return Dataset.from_dict(eval_data)


def run_evaluation():
    """运行 RAGAS 评估。"""
    dataset = create_evaluation_dataset()

    results = evaluate(
        dataset=dataset,
        metrics=[
            faithfulness,
            answer_relevancy,
            context_precision,
            context_recall,
        ],
    )

    # 打印结果
    print("\n===== RAG 评估结果 =====")
    print(f"忠实度 (Faithfulness):     {results['faithfulness']:.4f}")
    print(f"回答相关性 (Answer Relevancy): {results['answer_relevancy']:.4f}")
    print(f"上下文精确度 (Context Precision): {results['context_precision']:.4f}")
    print(f"上下文召回率 (Context Recall):   {results['context_recall']:.4f}")

    # 详细结果（每条数据的得分）
    df = results.to_pandas()
    print("\n===== 详细结果 =====")
    print(df.to_string(index=False))

    return results


if __name__ == "__main__":
    run_evaluation()
```

### 7.3 自定义评估 Pipeline

```python
"""
不依赖 RAGAS 的自定义评估实现（理解底层原理）。
"""

import os
import numpy as np
from openai import OpenAI

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


def llm_evaluate(prompt: str, model: str = "gpt-4o-mini") -> str:
    """调用 LLM 进行评估。"""
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        max_tokens=500,
    )
    return response.choices[0].message.content


def evaluate_faithfulness(answer: str, contexts: list[str]) -> dict:
    """评估忠实度：回答是否基于检索到的文档。

    步骤：
    1. 从回答中提取所有声明（claims）
    2. 检查每个声明是否被上下文支持
    3. 计算被支持的声明比例
    """
    context_text = "\n".join(contexts)

    # Step 1: 提取声明
    claims_prompt = f"""从以下回答中提取所有事实性声明。每行一个声明，不要编号。

回答: {answer}"""
    claims_response = llm_evaluate(claims_prompt)
    claims = [c.strip() for c in claims_response.strip().split("\n") if c.strip()]

    if not claims:
        return {"score": 1.0, "claims": [], "supported": [], "unsupported": []}

    # Step 2: 检查每个声明
    supported = []
    unsupported = []
    for claim in claims:
        check_prompt = f"""判断以下声明是否被提供的文档支持。只回答 "supported" 或 "unsupported"。

文档: {context_text}
声明: {claim}"""
        result = llm_evaluate(check_prompt)
        if "supported" in result.lower() and "unsupported" not in result.lower():
            supported.append(claim)
        else:
            unsupported.append(claim)

    score = len(supported) / len(claims) if claims else 1.0

    return {
        "score": score,
        "total_claims": len(claims),
        "supported_count": len(supported),
        "supported": supported,
        "unsupported": unsupported,
    }


def evaluate_relevance(question: str, answer: str) -> float:
    """评估回答相关性：回答是否回答了问题。

    返回 1-5 的评分。
    """
    prompt = f"""评估以下回答对问题的相关性。给出 1-5 的分数：
5=完美回答 4=基本回答 3=部分回答 2=略微相关 1=完全不相关

问题: {question}
回答: {answer}

只输出分数（1-5）："""
    result = llm_evaluate(prompt)
    try:
        score = int(result.strip()[0])
        return max(1, min(5, score)) / 5.0
    except (ValueError, IndexError):
        return 0.5


def evaluate_context_quality(question: str, contexts: list[str]) -> dict:
    """评估检索到的上下文质量。"""
    precision_scores = []
    for ctx in contexts:
        prompt = f"""判断以下文档是否与问题相关。只回答 "relevant" 或 "irrelevant"。

问题: {question}
文档: {ctx[:500]}"""
        result = llm_evaluate(prompt)
        is_relevant = "relevant" in result.lower() and "irrelevant" not in result.lower()
        precision_scores.append(1.0 if is_relevant else 0.0)

    precision = np.mean(precision_scores) if precision_scores else 0.0

    return {
        "context_precision": precision,
        "total_contexts": len(contexts),
        "relevant_count": sum(precision_scores),
    }


def full_evaluation(question: str, answer: str, contexts: list[str]) -> dict:
    """完整的 RAG 评估。"""
    faith = evaluate_faithfulness(answer, contexts)
    relevance = evaluate_relevance(question, answer)
    ctx_quality = evaluate_context_quality(question, contexts)

    return {
        "faithfulness": faith["score"],
        "answer_relevance": relevance,
        "context_precision": ctx_quality["context_precision"],
        "overall": (faith["score"] + relevance + ctx_quality["context_precision"]) / 3,
        "details": {
            "faithfulness": faith,
            "context_quality": ctx_quality,
        },
    }
```

---

## 第 8 章：记忆系统设计

### 8.1 为什么 Agent 需要记忆

```
没有记忆的 Agent：
  用户: "我叫张三"
  Agent: "你好，张三！"
  用户: "我叫什么？"
  Agent: "抱歉，我不知道你叫什么。"  ← 每轮对话都是独立的

有记忆的 Agent：
  用户: "我叫张三"
  Agent: "你好，张三！"
  用户: "我叫什么？"
  Agent: "你叫张三。"  ← 记住了之前的对话
```

**记忆的三种类型：**

```
┌─────────────────────────────────────────────────────────┐
│                   Agent 记忆系统                         │
├──────────────┬──────────────────┬───────────────────────┤
│   短期记忆    │    工作记忆       │     长期记忆           │
│  (Short-term) │  (Working)       │   (Long-term)         │
├──────────────┼──────────────────┼───────────────────────┤
│ 当前对话历史  │ 当前任务的上下文   │ 跨对话的持久信息       │
│ 会话级别      │ 任务级别          │ 永久存储               │
│ 列表/窗口     │ 摘要/结构化       │ 向量数据库/知识图谱    │
│ 快速读写      │ 频繁更新          │ 按需检索               │
│ 例: 最近20轮  │ 例: 当前搜索结果   │ 例: 用户偏好、历史摘要  │
└──────────────┴──────────────────┴───────────────────────┘
```

### 8.2 三层记忆系统实现

```python
"""
完整的三层记忆系统实现。

包含：
  - 短期记忆：对话历史管理（滑动窗口）
  - 工作记忆：当前任务上下文（结构化）
  - 长期记忆：持久化存储（向量 + 摘要）
"""

import os
import json
import time
import hashlib
from datetime import datetime
from typing import Optional
from dataclasses import dataclass, field
from openai import OpenAI

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


# ============================================================
# 数据结构
# ============================================================

@dataclass
class Message:
    """对话消息。"""
    role: str        # "user" / "assistant" / "system"
    content: str
    timestamp: float = field(default_factory=time.time)
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"role": self.role, "content": self.content}


@dataclass
class MemoryItem:
    """长期记忆条目。"""
    content: str
    category: str        # "fact" / "preference" / "summary"
    importance: float    # 0.0 ~ 1.0
    created_at: float = field(default_factory=time.time)
    last_accessed: float = field(default_factory=time.time)
    access_count: int = 0


# ============================================================
# 短期记忆（Short-term Memory）
# ============================================================

class ShortTermMemory:
    """短期记忆：管理当前对话的历史记录。

    策略：滑动窗口 + Token 限制
    - 保留最近 N 轮对话
    - 总 Token 数不超过上限
    - 超出时丢弃最早的对话
    """

    def __init__(self, max_messages: int = 20, max_tokens: int = 4000):
        self.messages: list[Message] = []
        self.max_messages = max_messages
        self.max_tokens = max_tokens

    def add(self, role: str, content: str, **kwargs) -> None:
        """添加消息。"""
        msg = Message(role=role, content=content, **kwargs)
        self.messages.append(msg)
        self._trim()

    def get_history(self, include_system: bool = True) -> list[dict]:
        """获取对话历史（用于 LLM 调用）。"""
        msgs = self.messages
        if not include_system:
            msgs = [m for m in msgs if m.role != "system"]
        return [m.to_dict() for m in msgs]

    def get_recent(self, n: int = 5) -> list[Message]:
        """获取最近 n 条消息。"""
        return self.messages[-n:]

    def clear(self) -> None:
        """清空对话历史。"""
        self.messages = []

    def _trim(self) -> None:
        """裁剪超出限制的消息。"""
        # 保留 system 消息
        system_msgs = [m for m in self.messages if m.role == "system"]
        non_system_msgs = [m for m in self.messages if m.role != "system"]

        # 按数量限制
        if len(non_system_msgs) > self.max_messages:
            non_system_msgs = non_system_msgs[-self.max_messages:]

        # 按 Token 限制（简化：按字符数估算，1 中文字 ≈ 2 Token）
        total_chars = sum(len(m.content) for m in non_system_msgs)
        estimated_tokens = total_chars // 2
        while estimated_tokens > self.max_tokens and len(non_system_msgs) > 2:
            removed = non_system_msgs.pop(0)
            estimated_tokens -= len(removed.content) // 2

        self.messages = system_msgs + non_system_msgs

    @property
    def token_count(self) -> int:
        """估算当前 Token 数。"""
        return sum(len(m.content) for m in self.messages) // 2


# ============================================================
# 工作记忆（Working Memory）
# ============================================================

class WorkingMemory:
    """工作记忆：管理当前任务的上下文信息。

    用于存储：
    - 当前正在处理的文档
    - 中间计算结果
    - 工具调用的返回值
    - 临时状态信息
    """

    def __init__(self):
        self.data: dict = {}
        self.stack: list[str] = []  # 任务栈（支持嵌套任务）

    def set(self, key: str, value, task: str = "default") -> None:
        """设置工作记忆条目。"""
        full_key = f"{task}:{key}"
        self.data[full_key] = {
            "value": value,
            "task": task,
            "timestamp": time.time(),
        }

    def get(self, key: str, task: str = "default", default=None):
        """获取工作记忆条目。"""
        full_key = f"{task}:{key}"
        item = self.data.get(full_key)
        return item["value"] if item else default

    def push_task(self, task_name: str) -> None:
        """推入新任务上下文。"""
        self.stack.append(task_name)

    def pop_task(self) -> Optional[str]:
        """弹出当前任务上下文。"""
        return self.stack.pop() if self.stack else None

    @property
    def current_task(self) -> str:
        return self.stack[-1] if self.stack else "default"

    def clear_task(self, task: str) -> None:
        """清除指定任务的所有工作记忆。"""
        keys_to_remove = [k for k, v in self.data.items() if v["task"] == task]
        for key in keys_to_remove:
            del self.data[key]

    def clear_all(self) -> None:
        """清空所有工作记忆。"""
        self.data.clear()
        self.stack.clear()

    def snapshot(self) -> dict:
        """获取当前工作记忆快照。"""
        return {
            "current_task": self.current_task,
            "task_stack": self.stack.copy(),
            "items": {
                k: {"value": str(v["value"])[:200], "task": v["task"]}
                for k, v in self.data.items()
            },
        }


# ============================================================
# 长期记忆（Long-term Memory）
# ============================================================

class LongTermMemory:
    """长期记忆：持久化的跨对话记忆。

    存储方式：
    1. 结构化记忆（JSON）：用户偏好、关键事实
    2. 摘要记忆（文本）：对话摘要
    3. 向量记忆（Embedding）：语义检索历史信息
    """

    def __init__(self, persist_path: str = "./memory_store", use_vector: bool = True):
        self.persist_path = persist_path
        os.makedirs(persist_path, exist_ok=True)

        # 结构化记忆
        self.facts: list[MemoryItem] = []
        self.preferences: list[MemoryItem] = []
        self.summaries: list[MemoryItem] = []

        # 向量记忆（可选）
        self.use_vector = use_vector
        self.vector_collection = None
        if use_vector:
            self._init_vector_store()

        # 加载已有记忆
        self._load()

    def _init_vector_store(self):
        """初始化向量存储。"""
        try:
            import chromadb
            from chromadb.utils import embedding_functions
            ef = embedding_functions.OpenAIEmbeddingFunction(
                api_key=os.getenv("OPENAI_API_KEY"),
                model_name="text-embedding-3-small",
            )
            self._chroma_client = chromadb.PersistentClient(
                path=os.path.join(self.persist_path, "vector_db")
            )
            self.vector_collection = self._chroma_client.get_or_create_collection(
                name="long_term_memory",
                embedding_function=ef,
            )
        except ImportError:
            self.use_vector = False

    def remember(self, content: str, category: str = "fact", importance: float = 0.5) -> None:
        """存储一条长期记忆。"""
        item = MemoryItem(
            content=content,
            category=category,
            importance=importance,
        )

        if category == "fact":
            self.facts.append(item)
        elif category == "preference":
            self.preferences.append(item)
        elif category == "summary":
            self.summaries.append(item)

        # 同时存入向量存储
        if self.use_vector and self.vector_collection:
            item_id = hashlib.md5(content.encode()).hexdigest()[:16]
            self.vector_collection.add(
                documents=[content],
                ids=[item_id],
                metadatas=[{
                    "category": category,
                    "importance": importance,
                    "created_at": item.created_at,
                }],
            )

        self._save()

    def recall(self, query: str, top_k: int = 5) -> list[MemoryItem]:
        """根据查询回忆相关记忆。"""
        if self.use_vector and self.vector_collection:
            results = self.vector_collection.query(
                query_texts=[query], n_results=top_k
            )
            memories = []
            for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
                item = MemoryItem(
                    content=doc,
                    category=meta.get("category", "fact"),
                    importance=meta.get("importance", 0.5),
                    created_at=meta.get("created_at", time.time()),
                )
                item.last_accessed = time.time()
                item.access_count += 1
                memories.append(item)
            return memories

        # 降级：关键词匹配
        query_lower = query.lower()
        all_items = self.facts + self.preferences + self.summaries
        scored = []
        for item in all_items:
            # 简单关键词匹配
            overlap = sum(1 for word in query_lower.split() if word in item.content.lower())
            if overlap > 0:
                scored.append((overlap * item.importance, item))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [item for _, item in scored[:top_k]]

    def get_all_facts(self) -> list[str]:
        """获取所有事实记忆。"""
        return [f.content for f in self.facts]

    def get_all_preferences(self) -> list[str]:
        """获取所有偏好记忆。"""
        return [p.content for p in self.preferences]

    def get_summary(self) -> str:
        """获取所有对话摘要。"""
        return "\n".join(s.content for s in self.summaries)

    def _save(self) -> None:
        """持久化到文件。"""
        data = {
            "facts": [
                {"content": f.content, "importance": f.importance, "created_at": f.created_at}
                for f in self.facts
            ],
            "preferences": [
                {"content": p.content, "importance": p.importance, "created_at": p.created_at}
                for p in self.preferences
            ],
            "summaries": [
                {"content": s.content, "importance": s.importance, "created_at": s.created_at}
                for s in self.summaries
            ],
        }
        filepath = os.path.join(self.persist_path, "memory.json")
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def _load(self) -> None:
        """从文件加载。"""
        filepath = os.path.join(self.persist_path, "memory.json")
        if not os.path.exists(filepath):
            return
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                data = json.load(f)
            for f_data in data.get("facts", []):
                self.facts.append(MemoryItem(content=f_data["content"], category="fact", importance=f_data.get("importance", 0.5)))
            for p_data in data.get("preferences", []):
                self.preferences.append(MemoryItem(content=p_data["content"], category="preference", importance=p_data.get("importance", 0.5)))
            for s_data in data.get("summaries", []):
                self.summaries.append(MemoryItem(content=s_data["content"], category="summary", importance=s_data.get("importance", 0.5)))
        except (json.JSONDecodeError, KeyError):
            pass


# ============================================================
# 完整的 Agent 记忆管理器
# ============================================================

class AgentMemoryManager:
    """Agent 记忆管理器：整合三层记忆系统。"""

    def __init__(
        self,
        system_prompt: str = "你是一个有帮助的助手。",
        persist_path: str = "./agent_memory",
        max_history: int = 20,
        auto_summarize_threshold: int = 15,  # 对话超过 N 轮时自动摘要
    ):
        self.short_term = ShortTermMemory(max_messages=max_history)
        self.working = WorkingMemory()
        self.long_term = LongTermMemory(persist_path=persist_path)
        self.model = "gpt-4o-mini"
        self.auto_summarize_threshold = auto_summarize_threshold
        self.conversation_turns = 0

        # 设置系统提示
        if system_prompt:
            self.short_term.add("system", system_prompt)

    def user_message(self, content: str) -> None:
        """处理用户消息。"""
        self.short_term.add("user", content)
        self.conversation_turns += 1

    def assistant_message(self, content: str) -> None:
        """处理助手消息。"""
        self.short_term.add("assistant", content)

    def build_prompt(self) -> list[dict]:
        """构建完整的 LLM Prompt（整合三层记忆）。"""
        messages = []

        # 1. 系统提示 + 长期记忆
        system_parts = []

        # 添加用户偏好
        preferences = self.long_term.get_all_preferences()
        if preferences:
            system_parts.append("用户偏好：\n" + "\n".join(f"- {p}" for p in preferences))

        # 添加关键事实
        facts = self.long_term.get_all_facts()
        if facts:
            system_parts.append("已知事实：\n" + "\n".join(f"- {f}" for f in facts[-10:]))

        # 添加历史摘要
        summary = self.long_term.get_summary()
        if summary:
            system_parts.append(f"历史对话摘要：\n{summary}")

        # 工作记忆
        working_snapshot = self.working.snapshot()
        if working_snapshot["items"]:
            system_parts.append("当前任务上下文：\n" + json.dumps(working_snapshot, ensure_ascii=False, indent=2))

        if system_parts:
            messages.append({
                "role": "system",
                "content": self.short_term.messages[0].content + "\n\n---\n\n" + "\n\n".join(system_parts),
            })

        # 2. 短期记忆（对话历史）
        for msg in self.short_term.get_history(include_system=False):
            messages.append(msg)

        return messages

    def extract_and_remember(self, conversation_pair: tuple[str, str]) -> None:
        """从对话中提取值得记忆的信息。"""
        user_msg, assistant_msg = conversation_pair

        prompt = f"""分析以下对话，提取值得长期记忆的信息。
输出 JSON 数组，每项包含 type (fact/preference) 和 content。
如果没有值得记忆的信息，输出空数组 []。

用户: {user_msg}
助手: {assistant_msg}"""

        try:
            response = client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
                max_tokens=300,
            )
            content = response.choices[0].message.content.strip()
            # 提取 JSON
            import re
            json_match = re.search(r'\[.*\]', content, re.DOTALL)
            if json_match:
                items = json.loads(json_match.group())
                for item in items:
                    self.long_term.remember(
                        content=item.get("content", ""),
                        category=item.get("type", "fact"),
                        importance=0.7,
                    )
        except Exception:
            pass  # 提取失败不影响正常流程

    def auto_summarize(self) -> None:
        """自动摘要旧对话。"""
        if self.conversation_turns < self.auto_summarize_threshold:
            return

        history = self.short_term.get_history(include_system=False)
        if len(history) < 10:
            return

        # 对前半部分对话生成摘要
        old_messages = history[:len(history)//2]
        conversation_text = "\n".join(
            f"{m['role']}: {m['content']}" for m in old_messages
        )

        prompt = f"""请用 2-3 句话总结以下对话的要点：

{conversation_text}"""

        try:
            response = client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
                max_tokens=200,
            )
            summary = response.choices[0].message.content.strip()
            self.long_term.remember(summary, category="summary", importance=0.8)

            # 移除已摘要的旧消息
            keep_count = len(history) - len(old_messages) + 2
            system_msgs = [m for m in self.short_term.messages if m.role == "system"]
            recent_msgs = [m for m in self.short_term.messages if m.role != "system"][-keep_count:]
            self.short_term.messages = system_msgs + recent_msgs

        except Exception:
            pass


# ============================================================
# 演示
# ============================================================

def demo_memory_system():
    """演示三层记忆系统。"""
    # 初始化
    memory = AgentMemoryManager(
        system_prompt="你是一个知识渊博的助手，能记住用户的偏好和历史信息。",
        persist_path="./demo_memory",
    )

    print("=== 三层记忆系统演示 ===\n")

    # 模拟对话
    conversations = [
        ("我叫张三，我喜欢用 Python 编程", "你好，张三！很高兴认识你。Python 是一门很棒的语言。"),
        ("帮我介绍一下机器学习", "机器学习是人工智能的核心分支..."),
    ]

    for user_msg, expected_reply in conversations:
        memory.user_message(user_msg)
        memory.assistant_message(expected_reply)
        memory.extract_and_remember((user_msg, expected_reply))

    # 手动存储一些记忆
    memory.long_term.remember("用户名叫张三", category="fact", importance=0.9)
    memory.long_term.remember("用户喜欢 Python", category="preference", importance=0.8)

    # 测试记忆检索
    print("长期记忆中的事实：")
    for fact in memory.long_term.get_all_facts():
        print(f"  - {fact}")

    print("\n长期记忆中的偏好：")
    for pref in memory.long_term.get_all_preferences():
        print(f"  - {pref}")

    # 测试语义检索
    print("\n语义检索 '用户身份'：")
    results = memory.long_term.recall("用户身份信息")
    for r in results:
        print(f"  - [{r.category}] {r.content}")

    # 构建完整 Prompt
    print("\n构建完整 Prompt（包含三层记忆）：")
    prompt = memory.build_prompt()
    for msg in prompt:
        content_preview = msg["content"][:100] + "..." if len(msg["content"]) > 100 else msg["content"]
        print(f"  [{msg['role']}] {content_preview}")


if __name__ == "__main__":
    demo_memory_system()
```

### 8.3 记忆的读写和更新策略

```python
"""
记忆管理的高级策略。
"""

# ============================================================
# 策略 1：重要性衰减（Memory Decay）
# ============================================================

import math
import time


class MemoryDecay:
    """记忆衰减：越久没访问的记忆，重要性越低。

    使用 Ebbinghaus 遗忘曲线的简化模型：
    保留率 R = e^(-t/S)
    其中 t 是时间间隔，S 是记忆强度
    """

    @staticmethod
    def retention_score(item: "MemoryItem", current_time: float = None) -> float:
        """计算当前保留分数。"""
        if current_time is None:
            current_time = time.time()

        time_since_access = current_time - item.last_accessed
        hours = time_since_access / 3600

        # 记忆强度随访问次数增加
        strength = 1.0 + item.access_count * 0.5

        # 保留率
        retention = math.exp(-hours / (strength * 24))

        # 结合原始重要性
        return item.importance * retention


# ============================================================
# 策略 2：记忆压缩（Memory Consolidation）
# ============================================================

class MemoryConsolidator:
    """记忆压缩：将多条相关记忆合并为更精炼的摘要。"""

    def __init__(self, model: str = "gpt-4o-mini"):
        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        self.model = model

    def consolidate(self, memories: list[str]) -> str:
        """将多条记忆压缩为一条摘要。"""
        if len(memories) <= 1:
            return memories[0] if memories else ""

        memory_text = "\n".join(f"- {m}" for m in memories)
        prompt = f"""将以下多条信息合并为一条简洁、信息密度高的摘要。
保留所有关键信息，去除冗余。

信息：
{memory_text}

合并后的摘要："""

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            max_tokens=200,
        )
        return response.choices[0].message.content.strip()


# ============================================================
# 策略 3：记忆冲突解决
# ============================================================

class MemoryConflictResolver:
    """记忆冲突解决：当新信息与旧信息矛盾时。"""

    def __init__(self, model: str = "gpt-4o-mini"):
        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        self.model = model

    def resolve(self, old_memory: str, new_info: str) -> dict:
        """判断新旧信息是否冲突，并给出解决建议。"""
        prompt = f"""分析以下两条信息是否存在冲突。回答 JSON：
{{"conflict": true/false, "resolution": "keep_old/keep_new/merge", "result": "合并后的信息"}}

旧信息: {old_memory}
新信息: {new_info}"""

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            max_tokens=200,
            response_format={"type": "json_object"},
        )

        try:
            return json.loads(response.choices[0].message.content)
        except json.JSONDecodeError:
            return {"conflict": False, "resolution": "keep_new", "result": new_info}
```

---

## 第 9 章：pi-agent 对照

### 9.1 Session 持久化机制

pi-agent 使用 JSONL 文件持久化对话会话。每个会话对应一个 `.jsonl` 文件，
每行一条消息记录。

```python
"""
pi-agent 的 Session 持久化机制分析。
JSONL 格式：每行一个 JSON 对象，方便流式追加和逐行读取。
"""

import json
from datetime import datetime


class SessionManager:
    """模拟 pi-agent 的 Session 管理。"""

    def __init__(self, session_dir: str = "./sessions"):
        self.session_dir = session_dir

    def create_session(self, session_id: str) -> str:
        """创建新会话。"""
        import os
        os.makedirs(self.session_dir, exist_ok=True)
        filepath = f"{self.session_dir}/{session_id}.jsonl"
        # 写入元信息
        meta = {
            "type": "session_meta",
            "session_id": session_id,
            "created_at": datetime.now().isoformat(),
            "model": "gpt-4o-mini",
        }
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(json.dumps(meta, ensure_ascii=False) + "\n")
        return filepath

    def append_message(self, filepath: str, role: str, content: str, **extra) -> None:
        """追加一条消息到会话文件。"""
        record = {
            "type": "message",
            "role": role,
            "content": content,
            "timestamp": datetime.now().isoformat(),
            **extra,
        }
        with open(filepath, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def load_session(self, filepath: str) -> list[dict]:
        """加载完整会话。"""
        messages = []
        with open(filepath, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    messages.append(json.loads(line))
        return messages

    def get_messages(self, filepath: str) -> list[dict]:
        """只获取消息记录（不含元信息）。"""
        all_records = self.load_session(filepath)
        return [r for r in all_records if r.get("type") == "message"]


# 演示
sm = SessionManager("./demo_sessions")
session_path = sm.create_session("test_session_001")

sm.append_message(session_path, "user", "你好")
sm.append_message(session_path, "assistant", "你好！有什么可以帮助你的？")
sm.append_message(session_path, "user", "介绍一下 RAG")
sm.append_message(session_path, "assistant", "RAG 是检索增强生成技术...")

# 加载并查看
messages = sm.get_messages(session_path)
for msg in messages:
    print(f"[{msg['role']}] {msg['content']}")
```

### 9.2 Compaction（上下文压缩）

当对话历史过长时，pi-agent 会进行 Compaction：将旧对话压缩为摘要，
释放上下文空间。

```python
"""
pi-agent 的 Compaction 机制：上下文压缩。

触发条件：
  - 对话 Token 数接近模型上下文窗口上限
  - 或对话轮次超过阈值

压缩策略：
  1. 保留最近 N 轮对话（不压缩）
  2. 对更早的对话生成摘要
  3. 用摘要替换原始对话
"""

from openai import OpenAI

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


class ContextCompactor:
    """上下文压缩器。"""

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        keep_recent: int = 6,         # 保留最近 N 条消息
        trigger_threshold: int = 20,  # 超过 N 条消息时触发压缩
    ):
        self.model = model
        self.keep_recent = keep_recent
        self.trigger_threshold = trigger_threshold

    def should_compact(self, messages: list[dict]) -> bool:
        """判断是否需要压缩。"""
        non_system = [m for m in messages if m["role"] != "system"]
        return len(non_system) >= self.trigger_threshold

    def compact(self, messages: list[dict]) -> list[dict]:
        """执行压缩。

        Returns:
            压缩后的消息列表
        """
        system_msgs = [m for m in messages if m["role"] == "system"]
        non_system = [m for m in messages if m["role"] != "system"]

        if len(non_system) <= self.keep_recent:
            return messages

        # 分离需要压缩的旧消息和需要保留的新消息
        old_messages = non_system[:-self.keep_recent]
        recent_messages = non_system[-self.keep_recent:]

        # 生成摘要
        conversation_text = "\n".join(
            f"{m['role']}: {m['content']}" for m in old_messages
        )

        summary_prompt = f"""请将以下对话历史压缩为简洁的摘要。
保留所有关键信息、决策和未完成的任务。摘要控制在 200 字以内。

对话历史：
{conversation_text}

摘要："""

        response = client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": summary_prompt}],
            temperature=0,
            max_tokens=300,
        )
        summary = response.choices[0].message.content.strip()

        # 构建压缩后的消息列表
        compacted = system_msgs.copy()
        compacted.append({
            "role": "system",
            "content": f"[以下是之前对话的摘要]\n{summary}",
        })
        compacted.extend(recent_messages)

        return compacted

    def estimate_tokens(self, messages: list[dict]) -> int:
        """估算消息列表的 Token 数。"""
        total_chars = sum(len(m.get("content", "")) for m in messages)
        return total_chars // 2  # 粗略估算


# 演示
compactor = ContextCompactor(keep_recent=4, trigger_threshold=8)

# 模拟长对话
long_conversation = [
    {"role": "system", "content": "你是助手。"},
    {"role": "user", "content": "什么是 Python？"},
    {"role": "assistant", "content": "Python 是一种编程语言..."},
    {"role": "user", "content": "什么是机器学习？"},
    {"role": "assistant", "content": "机器学习是 AI 的分支..."},
    {"role": "user", "content": "什么是深度学习？"},
    {"role": "assistant", "content": "深度学习使用神经网络..."},
    {"role": "user", "content": "什么是 NLP？"},
    {"role": "assistant", "content": "NLP 是自然语言处理..."},
    {"role": "user", "content": "什么是 RAG？"},
    {"role": "assistant", "content": "RAG 是检索增强生成..."},
]

print(f"压缩前: {len(long_conversation)} 条消息")
print(f"是否需要压缩: {compactor.should_compact(long_conversation)}")

if compactor.should_compact(long_conversation):
    compacted = compactor.compact(long_conversation)
    print(f"压缩后: {len(compacted)} 条消息")
    for msg in compacted:
        content_preview = msg["content"][:60] + "..." if len(msg["content"]) > 60 else msg["content"]
        print(f"  [{msg['role']}] {content_preview}")
```

### 9.3 JSONL 存储格式

```python
"""
pi-agent JSONL 存储格式详解。

JSONL (JSON Lines) 的优势：
1. 流式追加：每次对话只追加一行，不需要重写整个文件
2. 崩溃安全：即使程序崩溃，已写入的行不会丢失
3. 逐行解析：可以流式读取，内存友好
4. 人可读：可以直接用文本编辑器查看
"""

import json
import os
from datetime import datetime


class JSONLSessionStore:
    """JSONL 格式的会话存储。"""

    def __init__(self, filepath: str):
        self.filepath = filepath

    def write_record(self, record: dict) -> None:
        """追加一条记录。"""
        with open(self.filepath, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")

    def read_records(self) -> list[dict]:
        """读取所有记录。"""
        records = []
        with open(self.filepath, "r", encoding="utf-8") as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as e:
                    print(f"警告: 第 {line_num} 行解析失败: {e}")
        return records

    def write_conversation_turn(
        self,
        user_message: str,
        assistant_message: str,
        metadata: dict = None,
    ) -> None:
        """写入一轮对话（user + assistant）。"""
        base_meta = metadata or {}
        timestamp = datetime.now().isoformat()

        self.write_record({
            "type": "user_message",
            "content": user_message,
            "timestamp": timestamp,
            **base_meta,
        })
        self.write_record({
            "type": "assistant_message",
            "content": assistant_message,
            "timestamp": timestamp,
            **base_meta,
        })

    def write_compaction(self, summary: str, replaced_range: tuple[int, int]) -> None:
        """写入压缩记录。"""
        self.write_record({
            "type": "compaction",
            "summary": summary,
            "replaced_message_range": list(replaced_range),
            "timestamp": datetime.now().isoformat(),
        })

    def get_uncompacted_messages(self) -> list[dict]:
        """获取未经压缩的原始消息（用于构建上下文）。"""
        records = self.read_records()
        messages = []
        compacted_up_to = 0

        # 找到最后一次压缩的位置
        for i, record in enumerate(records):
            if record.get("type") == "compaction":
                compacted_up_to = i + 1

        # 获取最后一次压缩的摘要（如果有）
        last_summary = None
        for record in records:
            if record.get("type") == "compaction":
                last_summary = record.get("summary")

        # 获取压缩后的消息
        for record in records[compacted_up_to:]:
            if record.get("type") in ("user_message", "assistant_message"):
                role = "user" if record["type"] == "user_message" else "assistant"
                messages.append({"role": role, "content": record["content"]})

        return messages, last_summary


# 演示：JSONL 格式
store = JSONLSessionStore("./demo_session.jsonl")

# 写入对话
store.write_conversation_turn(
    "帮我写一个 Python 快速排序",
    "好的，这是一个快速排序的实现...",
    metadata={"model": "gpt-4o-mini", "tokens_used": 150},
)

store.write_conversation_turn(
    "能解释一下递归的原理吗？",
    "递归是函数调用自身的编程技巧...",
    metadata={"model": "gpt-4o-mini", "tokens_used": 200},
)

# 模拟压缩
store.write_compaction(
    summary="用户询问了 Python 快速排序实现和递归原理，助手给出了代码和解释。",
    replaced_range=(0, 3),
)

# 读取并查看
print("=== JSONL 文件内容 ===")
for record in store.read_records():
    print(json.dumps(record, ensure_ascii=False, indent=2)[:200])

# 获取构建上下文所需的对话
messages, summary = store.get_uncompacted_messages()
print(f"\n=== 压缩摘要 ===\n{summary}")
print(f"\n=== 剩余对话 ({len(messages)} 条) ===")
for msg in messages:
    print(f"  [{msg['role']}] {msg['content'][:50]}...")
```

---

## 阶段项目指引

### 项目 1：01-basic-rag（完整 RAG Pipeline）

```
项目目标：构建一个完整的文档问答系统。

目录结构：
01-basic-rag/
  ├── main.py           # 主入口
  ├── ingest.py         # 文档摄入脚本
  ├── rag_pipeline.py   # RAG Pipeline 核心
  ├── retriever.py      # 检索模块
  ├── generator.py      # 生成模块
  ├── evaluator.py      # 评估模块
  ├── config.py         # 配置
  ├── requirements.txt
  └── data/             # 测试文档

功能要求：
  1. 支持加载 PDF / TXT / Markdown 文档
  2. 实现递归字符分块（可配置 chunk_size 和 overlap）
  3. 使用 ChromaDB 存储向量
  4. 实现 3 种检索策略：向量检索、BM25、混合检索
  5. 支持重排序（CrossEncoder）
  6. 生成回答时标注来源文档
  7. 包含评估脚本（用 RAGAS 或自定义指标）

验收标准：
  - 能加载至少 10 篇文档并正确分块
  - 查询返回的回答有文档支撑
  - 混合检索优于纯向量检索（用评估指标验证）
  - 代码有完整注释和类型标注
```

```python
"""
01-basic-rag 项目骨架。
"""

import os
from dataclasses import dataclass
from typing import Optional


@dataclass
class RAGConfig:
    """RAG 配置。"""
    # 文档处理
    chunk_size: int = 500
    chunk_overlap: int = 50

    # Embedding
    embedding_model: str = "text-embedding-3-small"
    embedding_dim: int = 1536

    # 向量存储
    collection_name: str = "documents"
    persist_dir: str = "./chroma_data"

    # 检索
    retrieval_strategy: str = "hybrid"  # "vector" / "bm25" / "hybrid"
    top_k: int = 5
    hybrid_alpha: float = 0.7  # 向量检索权重

    # 重排序
    use_reranker: bool = True
    reranker_model: str = "BAAI/bge-reranker-base"

    # 生成
    llm_model: str = "gpt-4o-mini"
    temperature: float = 0.1
    max_tokens: int = 1000

    # API
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")


def main():
    """主入口。"""
    config = RAGConfig()

    # 1. 初始化组件
    # processor = DocumentProcessor(config)
    # store = VectorStore(config)
    # retriever = Retriever(config, store)
    # generator = Generator(config)

    # 2. 摄入文档
    # processor.ingest_directory("./data", store)

    # 3. 交互式问答
    # while True:
    #     question = input("\n请输入问题（输入 quit 退出）: ")
    #     if question.lower() == "quit":
    #         break
    #     results = retriever.search(question)
    #     answer = generator.generate(question, results)
    #     print(f"\n回答: {answer}")

    print("请参照第 5 章代码实现完整的 RAG Pipeline")


if __name__ == "__main__":
    main()
```

### 项目 2：02-research-rag（研报问答系统）

```
项目目标：构建一个金融研报智能问答系统。

在 01-basic-rag 的基础上增加：
  1. PDF 研报的结构化解析（保留表格、图表标题）
  2. 元数据管理（报告日期、机构、行业、作者）
  3. 按元数据过滤的检索
  4. Multi-Query RAG（多角度检索）
  5. 引用溯源（回答中标注具体报告来源和页码）
  6. 评估指标：引用准确率

目录结构：
02-research-rag/
  ├── main.py
  ├── ingest.py           # 研报解析和摄入
  ├── rag_pipeline.py
  ├── retriever.py         # 支持元数据过滤的检索
  ├── multi_query.py       # Multi-Query RAG
  ├── generator.py         # 带引用的生成
  ├── evaluator.py
  ├── metadata_manager.py  # 元数据管理
  ├── config.py
  └── data/                # 研报 PDF

扩展挑战：
  - 添加 Graph RAG：从研报中提取公司-行业-人物关系图
  - 添加定时更新：定期抓取新研报并增量摄入
  - 添加 Web UI：用 Streamlit 构建简单的问答界面
```

```python
"""
02-research-rag 项目骨架：研报元数据管理。
"""

from dataclasses import dataclass
from datetime import datetime
from typing import Optional


@dataclass
class ResearchReport:
    """研报元数据。"""
    filename: str
    title: str
    institution: str        # 发布机构（如"中信证券"）
    author: str             # 作者
    industry: str           # 行业（如"新能源"）
    publish_date: str       # 发布日期
    report_type: str        # 类型（"深度报告" / "点评" / "策略"）
    page_count: int = 0


class MetadataFilter:
    """元数据过滤器。"""

    @staticmethod
    def build_filter(
        institution: Optional[str] = None,
        industry: Optional[str] = None,
        report_type: Optional[str] = None,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
    ) -> dict:
        """构建 ChromaDB 元数据过滤条件。"""
        conditions = []

        if institution:
            conditions.append({"institution": institution})
        if industry:
            conditions.append({"industry": industry})
        if report_type:
            conditions.append({"report_type": report_type})

        if len(conditions) == 0:
            return {}
        elif len(conditions) == 1:
            return conditions[0]
        else:
            return {"$and": conditions}


# 使用示例
"""
# 摄入研报
report = ResearchReport(
    filename="2024_new_energy_report.pdf",
    title="新能源行业 2024 年展望",
    institution="中信证券",
    author="张三",
    industry="新能源",
    publish_date="2024-01-15",
    report_type="深度报告",
    page_count=45,
)

# 过滤检索
filter = MetadataFilter.build_filter(
    institution="中信证券",
    industry="新能源",
)
# results = collection.query(query_texts=["光伏产业趋势"], where=filter, n_results=5)
"""
```

---

## 阶段总结 Checklist

完成本阶段后，用以下清单检验自己的掌握程度：

### 知识理解

- [ ] 能解释 RAG 的三步骤流程（检索-增强-生成）
- [ ] 能说明 RAG 与微调、长上下文各自的适用场景
- [ ] 能解释 Embedding 的原理和余弦相似度的计算
- [ ] 能说出至少 3 种主流 Embedding 模型的特点
- [ ] 能解释向量数据库与传统数据库的区别
- [ ] 能说出 4 种分块策略的优缺点

### 工程实践

- [ ] 能用 ChromaDB 完成文档的增删改查
- [ ] 能实现完整的 RAG Pipeline（加载-分块-嵌入-存储-检索-生成）
- [ ] 能实现至少 2 种检索策略
- [ ] 能实现重排序功能
- [ ] 能用 RAGAS 或自定义方法评估 RAG 系统
- [ ] 能处理 PDF、TXT、Markdown 三种格式的文档

### 进阶能力

- [ ] 能解释 Agentic RAG 的工作原理
- [ ] 能解释 Corrective RAG 如何提高回答质量
- [ ] 能实现 Multi-Query RAG
- [ ] 能设计三层记忆系统（短期/工作/长期）
- [ ] 能实现上下文压缩（Compaction）
- [ ] 能用 JSONL 格式持久化对话会话

### 项目完成

- [ ] 完成 01-basic-rag 项目
- [ ] 完成 02-research-rag 项目
- [ ] 两个项目的评估指标达标

---

## 附录

### A. 常见问题

**Q1: Chunk size 设多大合适？**
A: 从 500 字符开始，根据实际效果调整。太小丢失上下文，太大检索不精确。

**Q2: ChromaDB 和 Qdrant 选哪个？**
A: 原型/小项目用 ChromaDB（零配置），生产环境考虑 Qdrant（性能更好）。

**Q3: Embedding 模型需要和 LLM 用同一家的吗？**
A: 不需要。Embedding 模型和 LLM 是独立的，可以自由组合。

**Q4: RAG 的回答有幻觉怎么办？**
A: 降低 LLM 的 temperature，使用 Self-RAG 或 Corrective RAG，加强忠实度评估。

**Q5: 记忆系统会占用很多 Token 吗？**
A: 短期记忆通过滑动窗口控制，长期记忆通过摘要压缩，工作记忆按任务隔离。合理设计不会显著增加 Token 消耗。

### B. 推荐阅读

```
论文：
- Lewis et al., 2020: "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks"
- Gao et al., 2024: "Retrieval-Augmented Generation for Large Language Models: A Survey"
- Asai et al., 2023: "Self-RAG: Learning to Retrieve, Generate, and Critique"
- Yan et al., 2024: "Corrective Retrieval Augmented Generation"

教程：
- LangChain RAG 教程: https://python.langchain.com/docs/tutorials/rag/
- ChromaDB 官方文档: https://docs.trychroma.com/
- RAGAS 文档: https://docs.ragas.io/
```

### C. 下阶段预告

```
阶段 5：工具使用与 Function Calling
  - Function Calling 原理
  - Tool 定义与调用
  - MCP (Model Context Protocol)
  - Agent 的工具使用模式
  - 实战：构建一个能调用多种工具的 Agent
```

---

> **文档版本**: v1.0
> **最后更新**: 2026-08-09
> **总行数**: ~1800 行
> **代码示例**: 25+ 个可运行的 Python 文件/片段
