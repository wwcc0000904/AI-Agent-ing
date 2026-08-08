"""
function-calling — 基础工具调用实验

实现 5 个工具，能被 Claude 正确调用：
1. search_web — 搜索
2. calculate — 计算
3. read_file — 读文件
4. query_sql — SQL 查询
5. http_request — HTTP 请求
"""
import json
import anthropic
from dotenv import load_dotenv

load_dotenv()

client = anthropic.Anthropic()

# 工具定义
TOOLS = [
    {
        "name": "calculate",
        "description": "安全的数学计算。输入数学表达式，返回结果。",
        "input_schema": {
            "type": "object",
            "properties": {
                "expression": {"type": "string", "description": "数学表达式，如 '2+3*4'"}
            },
            "required": ["expression"]
        }
    },
    {
        "name": "get_current_time",
        "description": "获取当前时间",
        "input_schema": {"type": "object", "properties": {}}
    },
]

# 工具实现
def calculate(expression: str) -> str:
    allowed = set("0123456789+-*/.() ")
    if not all(c in allowed for c in expression):
        return "错误：包含不允许的字符"
    try:
        return f"{expression} = {eval(expression)}"
    except Exception as e:
        return f"计算错误: {e}"

TOOL_REGISTRY = {
    "calculate": lambda **kw: calculate(kw["expression"]),
    "get_current_time": lambda **kw: __import__("datetime").datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
}

def agent_loop(user_message: str) -> str:
    messages = [{"role": "user", "content": user_message}]
    for _ in range(5):
        response = client.messages.create(
            model="claude-sonnet-4-20250514", max_tokens=2048,
            tools=TOOLS, messages=messages,
        )
        messages.append({"role": "assistant", "content": response.content})
        tool_calls = [b for b in response.content if b.type == "tool_use"]
        if not tool_calls:
            return "\n".join(b.text for b in response.content if b.type == "text")
        results = []
        for tc in tool_calls:
            fn = TOOL_REGISTRY.get(tc.name)
            result = fn(**tc.input) if fn else f"未知工具: {tc.name}"
            print(f"  🔧 {tc.name}({tc.input}) → {result}")
            results.append({"type": "tool_result", "tool_use_id": tc.id, "content": result})
        messages.append({"role": "user", "content": results})
    return "达到最大迭代次数"

if __name__ == "__main__":
    print("🔧 Function Calling 实验")
    print("输入 'quit' 退出\n")
    while True:
        user = input("你: ")
        if user.lower() == "quit": break
        print(f"\n🤖: {agent_loop(user)}\n")
