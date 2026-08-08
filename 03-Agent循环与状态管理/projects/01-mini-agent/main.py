"""
mini-agent — 从零实现 Agent Loop

功能：ReAct 模式、流式输出、错误处理、并行工具执行。
详见阶段3文档。
"""
import json
import time
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor
import anthropic
from dotenv import load_dotenv

load_dotenv()
client = anthropic.Anthropic()
MODEL = "claude-sonnet-4-20250514"

TOOLS = [
    {"name": "calculate", "description": "数学计算", "input_schema": {"type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]}},
    {"name": "get_time", "description": "获取当前时间", "input_schema": {"type": "object", "properties": {}}},
    {"name": "read_file", "description": "读取文件", "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}},
]

def calculate(expression):
    allowed = set("0123456789+-*/.() ")
    if not all(c in allowed for c in expression): return "不允许的字符"
    try: return f"{expression} = {eval(expression)}"
    except Exception as e: return f"错误: {e}"

REGISTRY = {
    "calculate": lambda **kw: calculate(kw["expression"]),
    "get_time": lambda **kw: datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    "read_file": lambda **kw: open(kw["path"]).read()[:5000] if __import__("os").path.exists(kw["path"]) else "文件不存在",
}

class MiniAgent:
    def __init__(self, max_iterations=10):
        self.max_iterations = max_iterations
        self.executor = ThreadPoolExecutor(max_workers=5)

    def run(self, user_message: str) -> str:
        messages = [{"role": "user", "content": user_message}]
        for i in range(self.max_iterations):
            # 调用 LLM（带重试）
            for attempt in range(3):
                try:
                    response = client.messages.create(model=MODEL, max_tokens=4096, tools=TOOLS, messages=messages)
                    break
                except anthropic.RateLimitError:
                    time.sleep(2 ** attempt)
            else:
                return "LLM 调用失败"

            messages.append({"role": "assistant", "content": response.content})
            calls = [b for b in response.content if b.type == "tool_use"]
            if not calls:
                return "\n".join(b.text for b in response.content if b.type == "text")

            # 并行执行工具
            results = [None] * len(calls)
            futures = {}
            for j, tc in enumerate(calls):
                fn = REGISTRY.get(tc.name)
                if fn:
                    futures[self.executor.submit(fn, **tc.input)] = j
                else:
                    results[j] = f"未知工具: {tc.name}"

            for future, j in futures.items():
                try:
                    results[j] = future.result(timeout=30)
                except Exception as e:
                    results[j] = f"超时/失败: {e}"

            tool_results = [
                {"type": "tool_result", "tool_use_id": calls[j].id, "content": results[j]}
                for j in range(len(calls))
            ]
            for j, tc in enumerate(calls):
                print(f"  🔧 [{i+1}] {tc.name} → {str(results[j])[:80]}")

            messages.append({"role": "user", "content": tool_results})
        return "达到最大迭代次数"

if __name__ == "__main__":
    agent = MiniAgent()
    print("🤖 Mini Agent — 输入 'quit' 退出")
    while True:
        user = input("\n你: ")
        if user.lower() == "quit": break
        print(f"\n🤖: {agent.run(user)}")
