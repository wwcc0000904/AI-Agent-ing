"""
function-calling — 5 个基础工具的 Function Calling 完整实验

工具：
1. calculate — 安全数学计算
2. get_current_time — 获取当前时间
3. read_file — 读取文件内容
4. query_sql — SQLite 查询
5. http_request — HTTP 请求

支持 Claude 和 OpenAI 两种格式。
"""
import json
import os
import sqlite3
import ast
import operator
from datetime import datetime
from pathlib import Path
import anthropic
from dotenv import load_dotenv

load_dotenv()
client = anthropic.Anthropic()


# ============================================================
# 工具定义（Claude 格式）
# ============================================================
TOOLS = [
    {
        "name": "calculate",
        "description": "安全的数学计算。输入数学表达式，返回计算结果。支持 +, -, *, /, **, % 运算。",
        "input_schema": {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "数学表达式，如 '2 + 3 * 4' 或 '100 * 1.05 ** 10'"
                }
            },
            "required": ["expression"]
        }
    },
    {
        "name": "get_current_time",
        "description": "获取当前日期和时间。不需要任何参数。",
        "input_schema": {
            "type": "object",
            "properties": {},
            "required": []
        }
    },
    {
        "name": "read_file",
        "description": "读取本地文件的内容。返回文件的文本内容（最多 5000 字符）。",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "文件路径，如 '/tmp/data.txt' 或 './README.md'"
                }
            },
            "required": ["path"]
        }
    },
    {
        "name": "query_sql",
        "description": "查询 SQLite 数据库。只允许 SELECT 查询。返回查询结果表格。",
        "input_schema": {
            "type": "object",
            "properties": {
                "database": {
                    "type": "string",
                    "description": "数据库文件路径，如 './data.db'"
                },
                "sql": {
                    "type": "string",
                    "description": "SQL 查询语句，如 'SELECT * FROM stocks LIMIT 10'"
                }
            },
            "required": ["database", "sql"]
        }
    },
    {
        "name": "http_request",
        "description": "发送 HTTP GET 请求到指定 URL，返回响应内容。",
        "input_schema": {
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "description": "要请求的 URL，如 'https://httpbin.org/get'"
                }
            },
            "required": ["url"]
        }
    },
]


# ============================================================
# 工具实现
# ============================================================

# 安全运算符映射（不使用 eval）
SAFE_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.USub: operator.neg,
}

def _eval_ast_node(node):
    """安全地计算 AST 节点"""
    if isinstance(node, ast.Constant):  # 数字
        return node.value
    elif isinstance(node, ast.UnaryOp):  # 负数
        return SAFE_OPERATORS[type(node.op)](_eval_ast_node(node.operand))
    elif isinstance(node, ast.BinOp):  # 二元运算
        left = _eval_ast_node(node.left)
        right = _eval_ast_node(node.right)
        return SAFE_OPERATORS[type(node.op)](left, right)
    else:
        raise ValueError(f"不支持的表达式元素: {type(node)}")

def calculate(expression: str) -> str:
    """安全的数学计算"""
    try:
        tree = ast.parse(expression, mode='eval')
        result = _eval_ast_node(tree.body)
        return f"{expression} = {result}"
    except ZeroDivisionError:
        return "错误：除以零"
    except Exception as e:
        return f"计算错误: {e}"

def get_current_time() -> str:
    """获取当前时间"""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S (%A)")

def read_file(path: str) -> str:
    """读取文件"""
    p = Path(path).resolve()
    if not p.exists():
        return f"错误：文件不存在 - {path}"
    if not p.is_file():
        return f"错误：不是文件 - {path}"
    if p.stat().st_size > 1_000_000:
        return "错误：文件过大（>1MB）"
    try:
        content = p.read_text(encoding="utf-8")
        if len(content) > 5000:
            return content[:5000] + f"\n\n... [截断，共 {len(content)} 字符]"
        return content
    except Exception as e:
        return f"读取失败: {e}"

def query_sql(database: str, sql: str) -> str:
    """安全的 SQL 查询"""
    # 安全检查：只允许 SELECT
    stripped = sql.strip().upper()
    if not stripped.startswith("SELECT"):
        return "安全限制：只允许 SELECT 查询"
    if any(keyword in stripped for keyword in ["DROP", "DELETE", "UPDATE", "INSERT", "ALTER"]):
        return "安全限制：不允许修改操作"
    try:
        conn = sqlite3.connect(database)
        conn.row_factory = sqlite3.Row
        cursor = conn.execute(sql)
        columns = [desc[0] for desc in cursor.description]
        rows = cursor.fetchmany(20)  # 最多 20 行
        conn.close()
        # 格式化为表格
        header = " | ".join(columns)
        separator = "-" * len(header)
        lines = [header, separator]
        for row in rows:
            lines.append(" | ".join(str(row[col]) for col in columns))
        if len(rows) == 20:
            lines.append("... (结果已截断，最多显示 20 行)")
        return "\n".join(lines)
    except Exception as e:
        return f"SQL 查询失败: {e}"

def http_request(url: str) -> str:
    """发送 HTTP 请求"""
    import requests
    try:
        resp = requests.get(url, timeout=10, headers={"User-Agent": "Agent-Bot/1.0"})
        content = resp.text[:3000]
        return f"Status: {resp.status_code}\nContent-Type: {resp.headers.get('content-type', 'unknown')}\n\n{content}"
    except requests.Timeout:
        return "请求超时（10秒）"
    except requests.ConnectionError:
        return f"连接失败: {url}"
    except Exception as e:
        return f"请求失败: {e}"


# ============================================================
# 工具注册表
# ============================================================
TOOL_REGISTRY = {
    "calculate": lambda **kw: calculate(kw["expression"]),
    "get_current_time": lambda **kw: get_current_time(),
    "read_file": lambda **kw: read_file(kw["path"]),
    "query_sql": lambda **kw: query_sql(kw["database"], kw["sql"]),
    "http_request": lambda **kw: http_request(kw["url"]),
}


# ============================================================
# Agent Loop
# ============================================================
def agent_loop(user_message: str, max_iterations: int = 5) -> str:
    """带工具调用的 Agent Loop"""
    messages = [{"role": "user", "content": user_message}]

    for iteration in range(max_iterations):
        # 调用 LLM
        response = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=4096,
            tools=TOOLS,
            messages=messages,
        )

        # 将响应加入历史
        messages.append({"role": "assistant", "content": response.content})

        # 提取工具调用
        tool_calls = [b for b in response.content if b.type == "tool_use"]

        if not tool_calls:
            # 没有工具调用，返回文本回答
            text_blocks = [b for b in response.content if b.type == "text"]
            return "\n".join(b.text for b in text_blocks)

        # 执行所有工具调用
        tool_results = []
        for tc in tool_calls:
            fn = TOOL_REGISTRY.get(tc.name)
            if fn:
                try:
                    result = fn(**tc.input)
                except Exception as e:
                    result = f"工具执行异常: {e}"
            else:
                result = f"未知工具: {tc.name}"

            print(f"  🔧 [{iteration+1}] {tc.name}({json.dumps(tc.input, ensure_ascii=False)})")
            print(f"     → {result[:100]}{'...' if len(result) > 100 else ''}")

            tool_results.append({
                "type": "tool_result",
                "tool_use_id": tc.id,
                "content": result,
            })

        # 将工具结果加入历史
        messages.append({"role": "user", "content": tool_results})

    return "达到最大迭代次数，任务可能未完成。"


# ============================================================
# OpenAI 格式对比（展示格式差异）
# ============================================================
OPENAI_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "安全的数学计算",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "数学表达式"}
                },
                "required": ["expression"]
            }
        }
    },
]


# ============================================================
# 测试
# ============================================================
def test_tools():
    """测试所有工具"""
    print("=== 工具测试 ===\n")

    # 测试 calculate
    assert "14" in calculate("2 + 3 * 4")
    assert "错误" in calculate("1 / 0")
    print("✅ calculate: 通过")

    # 测试 get_current_time
    t = get_current_time()
    assert len(t) > 10
    print(f"✅ get_current_time: {t}")

    # 测试 read_file（读自己）
    result = read_file(__file__)
    assert "function-calling" in result
    print("✅ read_file: 通过")

    # 测试 query_sql（创建临时数据库）
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        db_path = f.name
    conn = sqlite3.connect(db_path)
    conn.execute("CREATE TABLE test (id INT, name TEXT)")
    conn.execute("INSERT INTO test VALUES (1, 'Alice'), (2, 'Bob')")
    conn.commit()
    conn.close()
    result = query_sql(db_path, "SELECT * FROM test")
    assert "Alice" in result
    assert "Bob" in result
    print("✅ query_sql: 通过")
    os.unlink(db_path)

    # 测试 http_request
    result = http_request("https://httpbin.org/get")
    assert "200" in result or "请求失败" in result
    print(f"✅ http_request: {'通过' if '200' in result else '跳过(网络)'}")

    print("\n=== 全部测试完成 ===")


# ============================================================
# 主程序
# ============================================================
if __name__ == "__main__":
    import sys

    if "--test" in sys.argv:
        test_tools()
        sys.exit(0)

    print("=" * 50)
    print("  Function Calling 实验 — 5 个基础工具")
    print("=" * 50)
    print("\n可用工具: calculate, get_time, read_file, query_sql, http_request")
    print("示例: '计算 100*1.05 的 10 次方'")
    print("示例: '现在几点了？'")
    print("示例: '读取当前目录的 README.md'")
    print("输入 'quit' 退出\n")

    while True:
        user_input = input("你: ").strip()
        if not user_input:
            continue
        if user_input.lower() == "quit":
            break

        response = agent_loop(user_input)
        print(f"\n🤖: {response}\n")
