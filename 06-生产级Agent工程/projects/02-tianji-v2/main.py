"""
tianji-v2 — 天玑 v2 投研 Agent（毕业项目）

完整投研 Agent 系统骨架。
模块：Agent Loop + 投研工具 + RAG + 多 Agent + API + 监控

学习路径：
  阶段 1-4 完成后，逐模块实现
  阶段 6 最后 2 周集成全部
"""
import os
import json
import time
from datetime import datetime
from pathlib import Path
from dataclasses import dataclass, field

# ============================================================
# 模块 1: 配置
# ============================================================
@dataclass
class Config:
    """天玑 v2 配置"""
    # LLM
    default_model: str = "claude-sonnet-4-20250514"
    fast_model: str = "claude-haiku-4-5-20251001"
    max_iterations: int = 15

    # RAG
    chroma_path: str = "./data/chroma"
    embedding_model: str = "BAAI/bge-small-zh-v1.5"
    chunk_size: int = 500
    chunk_overlap: int = 50

    # Session
    session_dir: str = "./data/sessions"

    # API
    host: str = "0.0.0.0"
    port: int = 8000


config = Config()


# ============================================================
# 模块 2: 投研工具集（阶段 2 项目复用）
# ============================================================
STOCK_TOOLS = [
    {
        "name": "get_realtime_quote",
        "description": "获取股票实时行情",
        "input_schema": {
            "type": "object",
            "properties": {"symbol": {"type": "string", "description": "股票代码"}},
            "required": ["symbol"]
        }
    },
    {
        "name": "get_history_data",
        "description": "获取历史K线数据",
        "input_schema": {
            "type": "object",
            "properties": {
                "symbol": {"type": "string"},
                "days": {"type": "integer", "default": 30}
            },
            "required": ["symbol"]
        }
    },
    {
        "name": "get_financial_data",
        "description": "获取财务指标",
        "input_schema": {
            "type": "object",
            "properties": {"symbol": {"type": "string"}},
            "required": ["symbol"]
        }
    },
    {
        "name": "get_money_flow",
        "description": "获取资金流向",
        "input_schema": {
            "type": "object",
            "properties": {"symbol": {"type": "string"}},
            "required": ["symbol"]
        }
    },
    {
        "name": "get_sector_data",
        "description": "获取行业板块涨跌排名",
        "input_schema": {"type": "object", "properties": {}}
    },
    {
        "name": "search_news",
        "description": "搜索新闻和公告",
        "input_schema": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"]
        }
    },
]

def execute_stock_tool(name: str, args: dict) -> str:
    """执行投研工具"""
    try:
        import akshare as ak
        import pandas as pd

        if name == "get_realtime_quote":
            df = ak.stock_zh_a_spot_em()
            row = df[df["代码"] == args["symbol"]]
            if row.empty: return f"未找到 {args['symbol']}"
            r = row.iloc[0]
            return f"{r['名称']}: 价格{r['最新价']}, 涨跌{r['涨跌幅']}%"

        elif name == "get_history_data":
            start = (pd.Timestamp.now() - pd.Timedelta(days=args.get("days", 30))).strftime("%Y%m%d")
            df = ak.stock_zh_a_hist(symbol=args["symbol"], period="daily", start_date=start, adjust="qfq")
            if df.empty: return "无数据"
            return df.tail(5).to_string()

        elif name == "get_financial_data":
            df = ak.stock_financial_analysis_indicator(symbol=args["symbol"])
            if df.empty: return "无数据"
            return str(df.iloc[0].to_dict())

        elif name == "get_sector_data":
            df = ak.stock_board_industry_name_em()
            return "\n".join(f"{r['板块名称']}: {r.get('涨跌幅','N/A')}%" for _, r in df.head(10).iterrows())

        else:
            return f"工具 {name} 待实现"
    except Exception as e:
        return f"工具执行失败: {e}"


# ============================================================
# 模块 3: Agent Loop（阶段 3 项目复用）
# ============================================================
import anthropic
from concurrent.futures import ThreadPoolExecutor

client = anthropic.Anthropic()
executor = ThreadPoolExecutor(max_workers=5)


def agent_loop(
    user_message: str,
    tools: list = None,
    system_prompt: str = None,
    model: str = None,
    max_iterations: int = None,
) -> str:
    """天玑 Agent Loop"""
    tools = tools or STOCK_TOOLS
    model = model or config.default_model
    max_iterations = max_iterations or config.max_iterations
    system_prompt = system_prompt or "你是天玑投研助手，专业分析 A 股市场。使用工具获取数据，给出有依据的投资建议。"

    messages = [{"role": "user", "content": user_message}]

    for iteration in range(max_iterations):
        # 调用 LLM
        for attempt in range(3):
            try:
                response = client.messages.create(
                    model=model, max_tokens=4096,
                    system=system_prompt, tools=tools,
                    messages=messages,
                )
                break
            except anthropic.RateLimitError:
                time.sleep(2 ** attempt)
        else:
            return "LLM 调用失败"

        messages.append({"role": "assistant", "content": response.content})

        # 提取工具调用
        tool_calls = [b for b in response.content if b.type == "tool_use"]
        if not tool_calls:
            return "\n".join(b.text for b in response.content if b.type == "text")

        # 并行执行工具
        results = [None] * len(tool_calls)
        futures = {}
        for j, tc in enumerate(tool_calls):
            futures[executor.submit(execute_stock_tool, tc.name, tc.input)] = j

        for future, j in futures.items():
            try:
                results[j] = future.result(timeout=30)
            except Exception as e:
                results[j] = f"超时: {e}"

        tool_results = [
            {"type": "tool_result", "tool_use_id": tool_calls[j].id, "content": results[j]}
            for j in range(len(tool_calls))
        ]
        messages.append({"role": "user", "content": tool_results})

    return "达到最大迭代次数"


# ============================================================
# 模块 4: RAG 系统（阶段 4 项目复用）
# ============================================================
class ResearchRAG:
    """研报 RAG 系统"""

    def __init__(self):
        self.initialized = False

    def initialize(self):
        """初始化向量库"""
        try:
            import chromadb
            from sentence_transformers import SentenceTransformer
            self.chroma = chromadb.PersistentClient(path=config.chroma_path)
            self.collection = self.chroma.get_or_create_collection("research")
            self.embed_model = SentenceTransformer(config.embedding_model)
            self.initialized = True
            print("RAG 系统初始化完成")
        except ImportError:
            print("RAG 依赖未安装，跳过")

    def retrieve(self, query: str, top_k: int = 3) -> list[str]:
        if not self.initialized:
            return []
        q_emb = self.embed_model.encode([query]).tolist()
        results = self.collection.query(query_embeddings=q_emb, n_results=top_k)
        return results["documents"][0] if results["documents"] else []


rag = ResearchRAG()


# ============================================================
# 模块 5: 会话管理
# ============================================================
class SessionManager:
    """会话持久化"""

    def __init__(self, session_dir: str = None):
        self.dir = Path(session_dir or config.session_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.sessions = {}

    def create(self, session_id: str = None) -> str:
        sid = session_id or datetime.now().strftime("%Y%m%d_%H%M%S")
        self.sessions[sid] = {"id": sid, "messages": [], "created": datetime.now().isoformat()}
        return sid

    def add_message(self, sid: str, role: str, content: str):
        entry = {"role": role, "content": content, "time": datetime.now().isoformat()}
        self.sessions[sid]["messages"].append(entry)
        # 持久化
        with open(self.dir / f"{sid}.jsonl", "a") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")


sessions = SessionManager()


# ============================================================
# 模块 6: API 服务（阶段 6 项目复用）
# ============================================================
def create_app():
    """创建 FastAPI 应用"""
    from fastapi import FastAPI
    from fastapi.responses import StreamingResponse
    from pydantic import BaseModel

    app = FastAPI(title="天玑 v2 投研 Agent", version="2.0.0")

    class ChatRequest(BaseModel):
        message: str
        session_id: str = ""

    @app.post("/v1/chat")
    async def chat(req: ChatRequest):
        sid = req.session_id or sessions.create()
        sessions.add_message(sid, "user", req.message)
        result = agent_loop(req.message)
        sessions.add_message(sid, "assistant", result)
        return {"reply": result, "session_id": sid}

    @app.get("/health")
    async def health():
        return {"status": "healthy", "version": "2.0.0"}

    return app


# ============================================================
# 主程序
# ============================================================
if __name__ == "__main__":
    print("=" * 50)
    print("  天玑 v2 — 投研 Agent 系统")
    print("=" * 50)

    # 初始化 RAG
    rag.initialize()

    # 创建会话
    sid = sessions.create()
    print(f"会话 ID: {sid}")
    print("输入 'quit' 退出，'api' 启动 API 服务\n")

    while True:
        user = input("你: ")
        if user.lower() == "quit":
            break
        if user.lower() == "api":
            app = create_app()
            import uvicorn
            uvicorn.run(app, host=config.host, port=config.port)
            break

        result = agent_loop(user)
        sessions.add_message(sid, "user", user)
        sessions.add_message(sid, "assistant", result)
        print(f"\n天玑: {result}\n")
