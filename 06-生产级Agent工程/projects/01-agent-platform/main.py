"""
agent-platform — Agent API 服务

FastAPI + 链路追踪 + 成本监控 + 流式输出
"""
import time
import json
from datetime import datetime
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
import anthropic
from dotenv import load_dotenv

load_dotenv()
app = FastAPI(title="AI Agent Platform", version="1.0.0")
client = anthropic.Anthropic()

# ============================================================
# 数据模型
# ============================================================
class ChatRequest(BaseModel):
    message: str
    session_id: str = "default"
    model: str = "claude-sonnet-4-20250514"
    stream: bool = False

class ChatResponse(BaseModel):
    reply: str
    session_id: str
    tokens_used: int
    latency_ms: int

# ============================================================
# 追踪器
# ============================================================
class Tracer:
    def __init__(self):
        self.spans = []

    def start(self, name: str, attrs: dict = None):
        span = {"name": name, "start": time.time(), "attrs": attrs or {}}
        self.spans.append(span)
        return span

    def end(self, span: dict, status: str = "ok"):
        span["end"] = time.time()
        span["duration_ms"] = int((span["end"] - span["start"]) * 1000)
        span["status"] = status

    def summary(self):
        return [{"name": s["name"], "ms": s.get("duration_ms", 0), "status": s.get("status", "running")} for s in self.spans]

# ============================================================
# 会话管理
# ============================================================
sessions = {}

class Session:
    def __init__(self, sid: str):
        self.id = sid
        self.messages = []
        self.total_tokens = 0
        self.created = datetime.now().isoformat()

def get_session(sid: str) -> Session:
    if sid not in sessions:
        sessions[sid] = Session(sid)
    return sessions[sid]

# ============================================================
# Agent 核心
# ============================================================
TOOLS = [
    {
        "name": "get_time",
        "description": "获取当前时间",
        "input_schema": {"type": "object", "properties": {}}
    },
]

TOOL_REGISTRY = {
    "get_time": lambda: datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
}

def run_agent(session: Session, message: str, model: str) -> tuple[str, int]:
    tracer = Tracer()

    session.messages.append({"role": "user", "content": message})

    for iteration in range(5):
        span = tracer.start("llm.call", {"model": model, "iteration": iteration})

        response = client.messages.create(
            model=model, max_tokens=4096, tools=TOOLS, messages=session.messages,
        )
        session.total_tokens += response.usage.input_tokens + response.usage.output_tokens
        tracer.end(span)

        session.messages.append({"role": "assistant", "content": response.content})

        tool_calls = [b for b in response.content if b.type == "tool_use"]
        if not tool_calls:
            text = "\n".join(b.text for b in response.content if b.type == "text")
            total_ms = sum(s.get("duration_ms", 0) for s in tracer.spans)
            return text, total_ms

        results = []
        for tc in tool_calls:
            t_span = tracer.start(f"tool.{tc.name}")
            fn = TOOL_REGISTRY.get(tc.name)
            result = fn() if fn else f"未知工具: {tc.name}"
            tracer.end(t_span)
            results.append({"type": "tool_result", "tool_use_id": tc.id, "content": result})

        session.messages.append({"role": "user", "content": results})

    return "达到最大迭代次数", 0

# ============================================================
# API 端点
# ============================================================
@app.post("/v1/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    session = get_session(req.session_id)
    try:
        reply, latency = run_agent(session, req.message, req.model)
        return ChatResponse(reply=reply, session_id=session.id, tokens_used=session.total_tokens, latency_ms=latency)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/v1/sessions/{sid}")
async def get_session_info(sid: str):
    if sid not in sessions:
        raise HTTPException(404, "Session not found")
    s = sessions[sid]
    return {"id": s.id, "messages": len(s.messages), "tokens": s.total_tokens, "created": s.created}

@app.get("/health")
async def health():
    return {"status": "healthy", "timestamp": datetime.now().isoformat()}

# ============================================================
# 启动
# ============================================================
if __name__ == "__main__":
    import uvicorn
    print("🚀 Agent Platform API")
    print("  POST /v1/chat     — 聊天")
    print("  GET  /v1/sessions — 会话信息")
    print("  GET  /health      — 健康检查")
    uvicorn.run(app, host="0.0.0.0", port=8000)
