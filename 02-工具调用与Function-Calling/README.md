# 阶段 2：工具调用与 Function Calling

> 让 LLM 能"用手"——调用外部工具获取数据和执行操作。
> 预计时长：3 周 | 每天 3-4 小时

---

## 本阶段概览

### 学习目标
1. 理解 Function Calling 的完整流程
2. 掌握 Claude 和 OpenAI 的工具调用 API
3. 学会设计高质量的工具（命名、描述、参数）
4. 实现 5 个基础工具 + 6 个投研工具

---

## 第 1 章：Function Calling 原理

### 1.1 什么是 Function Calling

Function Calling 让 LLM 能"请求"执行外部函数。LLM 本身不执行函数，它只是输出"我想调用某个函数"的结构化请求，由你的代码执行后把结果返回给 LLM。

```
完整流程：

用户："茅台现在多少钱？"
  ↓
LLM 分析：用户需要实时股价，我需要调用工具
  ↓
LLM 输出：{
    "tool": "get_stock_price",
    "arguments": {"symbol": "600519"}
}
  ↓
你的代码执行：调用 akshare 获取股价 → 返回 "1850.00 元"
  ↓
LLM 收到结果，生成回答："茅台（600519）当前价格为 1850.00 元。"
```

### 1.2 JSON Schema 在工具定义中的角色

工具定义告诉 LLM 有哪些工具可用、每个工具接受什么参数：

```json
{
    "name": "get_stock_price",
    "description": "获取股票的实时价格。输入股票代码，返回当前价格。",
    "input_schema": {
        "type": "object",
        "properties": {
            "symbol": {
                "type": "string",
                "description": "股票代码，如 '600519'（茅台）、'000001'（平安银行）"
            }
        },
        "required": ["symbol"]
    }
}
```

LLM 根据这个 schema 知道：工具叫什么、做什么、需要什么参数、参数是什么类型。

---

## 第 2 章：Claude 工具调用详解

```python
"""
Claude Function Calling 完整示例
"""
import anthropic
import json

client = anthropic.Anthropic()

# 1. 定义工具
tools = [
    {
        "name": "get_weather",
        "description": "获取指定城市的当前天气",
        "input_schema": {
            "type": "object",
            "properties": {
                "city": {
                    "type": "string",
                    "description": "城市名称，如 '北京'、'上海'"
                }
            },
            "required": ["city"]
        }
    }
]

# 2. 定义工具实现
def get_weather(city: str) -> str:
    # 实际项目中调用天气 API
    weather_data = {"北京": "晴 25°C", "上海": "多云 28°C"}
    return weather_data.get(city, f"{city}：暂无数据")

# 3. 第一轮：发送请求
response = client.messages.create(
    model="claude-sonnet-4-20250514",
    max_tokens=1024,
    tools=tools,
    messages=[
        {"role": "user", "content": "北京今天天气怎么样？"}
    ],
)

# 4. 检查是否有工具调用
print(f"Stop reason: {response.stop_reason}")  # "tool_use"

for block in response.content:
    if block.type == "tool_use":
        print(f"工具调用: {block.name}({block.input})")
        # → 工具调用: get_weather({"city": "北京"})

# 5. 执行工具并返回结果
tool_result = get_weather(**response.content[0].input)

# 6. 第二轮：发送工具结果
response2 = client.messages.create(
    model="claude-sonnet-4-20250514",
    max_tokens=1024,
    tools=tools,
    messages=[
        {"role": "user", "content": "北京今天天气怎么样？"},
        {"role": "assistant", "content": response.content},
        {"role": "user", "content": [
            {
                "type": "tool_result",
                "tool_use_id": response.content[0].id,
                "content": tool_result,
            }
        ]},
    ],
)

print(response2.content[0].text)
# → "北京今天天气晴朗，气温 25°C。"
```

### 多工具并行调用

```python
# Claude 可以在一次响应中请求多个工具调用
tools = [
    {"name": "get_weather", "description": "获取天气", "input_schema": {...}},
    {"name": "get_time", "description": "获取时间", "input_schema": {...}},
]

response = client.messages.create(
    model="claude-sonnet-4-20250514",
    max_tokens=1024,
    tools=tools,
    messages=[{"role": "user", "content": "北京天气和现在几点了？"}],
)

# response.content 可能包含多个 tool_use 块
for block in response.content:
    if block.type == "tool_use":
        print(f"并行调用: {block.name}({block.input})")
```

---

## 第 3 章：OpenAI 工具调用详解

```python
"""
OpenAI Function Calling 完整示例
"""
from openai import OpenAI

client = OpenAI()

# 1. 定义工具（注意格式差异）
tools = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "获取指定城市的当前天气",
            "parameters": {  # OpenAI 用 "parameters" 而非 "input_schema"
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "城市名称"
                    }
                },
                "required": ["city"]
            }
        }
    }
]

# 2. 调用
response = client.chat.completions.create(
    model="gpt-4o",
    messages=[{"role": "user", "content": "北京天气怎么样？"}],
    tools=tools,
    tool_choice="auto",  # auto / none / required
)

# 3. 检查工具调用
message = response.choices[0].message
if message.tool_calls:
    for tc in message.tool_calls:
        print(f"工具: {tc.function.name}")
        print(f"参数: {tc.function.arguments}")  # JSON 字符串

# 4. 执行并返回
import json
args = json.loads(message.tool_calls[0].function.arguments)
result = get_weather(**args)

# 5. 继续对话
response2 = client.chat.completions.create(
    model="gpt-4o",
    messages=[
        {"role": "user", "content": "北京天气怎么样？"},
        message,  # assistant 消息（含 tool_calls）
        {
            "role": "tool",
            "tool_call_id": message.tool_calls[0].id,
            "content": result,
        },
    ],
    tools=tools,
)
print(response2.choices[0].message.content)
```

### Claude vs OpenAI 格式对比

| 方面 | Claude | OpenAI |
|------|--------|--------|
| 工具定义 | `input_schema` | `parameters`（在 `function` 下） |
| 工具调用 | `content` 中的 `tool_use` 块 | `tool_calls` 数组 |
| 参数格式 | 直接是 dict | JSON 字符串（需 parse） |
| 结果返回 | `tool_result` 消息 | `role: "tool"` 消息 |
| 并行调用 | 天然支持（多个 `tool_use` 块） | 支持（`parallel_function_calling`） |

---

## 第 4 章：工具设计最佳实践

### 4.1 命名原则

```
✅ 好的命名：
  get_stock_price     — 动词+名词，一看就知道做什么
  search_news         — 清晰无歧义
  calculate_rsi       — 具体明确

❌ 差的命名：
  data                — 太模糊
  do_something        — 无意义
  processFinancialDataWithRetry  — 太长
```

### 4.2 描述写作指南

```
好的描述包含：
1. 做什么（功能）
2. 何时用（场景）
3. 返回什么（输出）

✅ 好的描述：
"获取股票的实时价格。当用户询问某只股票当前价格时使用。
 输入股票代码（如 600519），返回当前价格和涨跌幅。"

❌ 差的描述：
"获取股票数据" — 太简短，LLM 不知道何时用
"这是一个非常强大的工具，可以获取各种股票数据..." — 太长太啰嗦
```

### 4.3 参数设计原则

```python
# ✅ 好的参数设计
{
    "type": "object",
    "properties": {
        "symbol": {
            "type": "string",
            "description": "股票代码，如 '600519'（茅台）、'000001'（平安银行）"
        },
        "days": {
            "type": "integer",
            "description": "查询最近 N 天的数据",
            "default": 30,
            "minimum": 1,
            "maximum": 365
        },
        "period": {
            "type": "string",
            "description": "K线周期",
            "enum": ["daily", "weekly", "monthly"]  # 限制取值范围
        }
    },
    "required": ["symbol"]  # 明确必填
}
```

### 4.4 工具设计 Do's and Don'ts

```
Do:
1. 每个工具做一件事（单一职责）
2. 提供使用示例在描述中
3. 用 enum 约束参数取值范围
4. 设置合理的默认值
5. 处理错误并返回有意义的错误信息

Don't:
1. 一个工具做太多事（"获取所有数据"）
2. 参数名不直观（"q", "d", "t"）
3. 缺少参数描述
4. 不处理异常（让工具崩溃）
5. 返回过大的结果（耗尽 context）
```

---

## 第 5 章：并行 vs 串行工具调用

### 5.1 何时并行、何时串行

```
并行（同时执行）：
  查茅台价格 + 查五粮液价格 + 查泸州老窖价格
  → 三个独立查询，互不依赖

串行（依次执行）：
  1. 搜索"茅台最新公告" → 得到公告链接
  2. 读取公告内容 → 需要上一步的链接
  3. 分析公告影响 → 需要上一步的内容
```

### 5.2 并行执行器实现

```python
from concurrent.futures import ThreadPoolExecutor, as_completed
import time

def execute_tools_parallel(tool_calls: list, tool_registry: dict) -> list:
    """并行执行多个工具调用"""
    results = [None] * len(tool_calls)  # 保持原始顺序

    with ThreadPoolExecutor(max_workers=5) as executor:
        # 提交所有任务
        future_to_index = {}
        for i, tc in enumerate(tool_calls):
            func = tool_registry.get(tc["name"])
            if func:
                future = executor.submit(func, **tc["input"])
                future_to_index[future] = i
            else:
                results[i] = f"未知工具: {tc['name']}"

        # 收集结果（按完成顺序）
        for future in as_completed(future_to_index):
            index = future_to_index[future]
            try:
                results[index] = future.result(timeout=30)
            except Exception as e:
                results[index] = f"工具执行失败: {e}"

    return results
```

---

## 第 6 章：MCP 协议简介

### 6.1 什么是 MCP

MCP（Model Context Protocol）是 Anthropic 推出的开放协议，标准化 LLM 与工具的交互。

```
传统方式：
  每个 LLM Provider 有自己的工具格式 → 碎片化

MCP 方式：
  MCP Server（提供工具）← 统一协议 → MCP Client（LLM 应用）
```

### 6.2 最小 MCP Server 示例

```python
"""
最小 MCP Server 示例
pip install mcp
"""
from mcp.server import Server
from mcp.types import Tool, TextContent

server = Server("stock-tools")

@server.list_tools()
async def list_tools():
    return [
        Tool(
            name="get_stock_price",
            description="获取股票价格",
            inputSchema={
                "type": "object",
                "properties": {
                    "symbol": {"type": "string", "description": "股票代码"}
                },
                "required": ["symbol"]
            }
        )
    ]

@server.call_tool()
async def call_tool(name: str, arguments: dict):
    if name == "get_stock_price":
        price = fetch_price(arguments["symbol"])  # 你的实现
        return [TextContent(type="text", text=f"价格: {price}")]
```

---

## 第 7 章：实战 — 5 个基础工具

### 工具 1：搜索工具

```python
import requests

def search_web(query: str, num_results: int = 5) -> str:
    """搜索网页，返回摘要结果"""
    # 使用免费搜索 API（示例用 DuckDuckGo）
    url = "https://api.duckduckgo.com/"
    params = {"q": query, "format": "json", "no_html": 1}
    try:
        response = requests.get(url, params=params, timeout=10)
        data = response.json()
        results = []
        if data.get("Abstract"):
            results.append(f"摘要: {data['Abstract']}")
        for item in data.get("RelatedTopics", [])[:num_results]:
            if "Text" in item:
                results.append(f"- {item['Text']}")
        return "\n".join(results) if results else "未找到相关结果"
    except Exception as e:
        return f"搜索失败: {e}"

SEARCH_TOOL = {
    "name": "search_web",
    "description": "搜索互联网获取信息。当需要查找最新信息、定义、事实时使用。",
    "input_schema": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "搜索关键词"},
            "num_results": {"type": "integer", "description": "返回结果数", "default": 5}
        },
        "required": ["query"]
    }
}
```

### 工具 2：安全计算工具

```python
import ast
import operator

# 安全的运算符映射
SAFE_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
}

def safe_calculate(expression: str) -> str:
    """安全的数学计算（不使用 eval）"""
    try:
        tree = ast.parse(expression, mode='eval')
        result = _eval_node(tree.body)
        return f"{expression} = {result}"
    except Exception as e:
        return f"计算错误: {e}"

def _eval_node(node):
    if isinstance(node, ast.Constant):
        return node.value
    elif isinstance(node, ast.BinOp):
        left = _eval_node(node.left)
        right = _evalnode(node.right)
        op_func = SAFE_OPERATORS.get(type(node.op))
        if op_func:
            return op_func(left, right)
    raise ValueError("不支持的表达式")
```

### 工具 3：文件读写工具

```python
from pathlib import Path

def read_file(path: str) -> str:
    """读取文件内容"""
    try:
        p = Path(path).resolve()
        if not p.exists():
            return f"文件不存在: {path}"
        if p.stat().st_size > 1_000_000:  # 1MB 限制
            return "文件过大（>1MB），请指定具体范围"
        return p.read_text(encoding="utf-8")[:10000]  # 最多返回 10K 字符
    except Exception as e:
        return f"读取失败: {e}"

def write_file(path: str, content: str) -> str:
    """写入文件（需人工确认）"""
    try:
        Path(path).write_text(content, encoding="utf-8")
        return f"已写入 {path}（{len(content)} 字符）"
    except Exception as e:
        return f"写入失败: {e}"
```

### 工具 4：SQL 查询工具

```python
import sqlite3

def query_sql(database: str, sql: str) -> str:
    """查询 SQLite 数据库"""
    # 安全检查：只允许 SELECT
    if not sql.strip().upper().startswith("SELECT"):
        return "错误：只允许 SELECT 查询"
    try:
        conn = sqlite3.connect(database)
        cursor = conn.execute(sql)
        columns = [desc[0] for desc in cursor.description]
        rows = cursor.fetchall()[:100]  # 最多 100 行
        conn.close()
        # 格式化为表格
        result = " | ".join(columns) + "\n"
        result += "-" * 40 + "\n"
        for row in rows:
            result += " | ".join(str(v) for v in row) + "\n"
        return result
    except Exception as e:
        return f"查询失败: {e}"
```

### 工具 5：HTTP 请求工具

```python
import requests

def http_request(url: str, method: str = "GET", data: str = None) -> str:
    """发送 HTTP 请求"""
    # 安全检查
    allowed_domains = ["api.example.com", "httpbin.org"]  # 白名单
    from urllib.parse import urlparse
    domain = urlparse(url).netloc
    if domain not in allowed_domains:
        return f"安全限制：{domain} 不在白名单中"

    try:
        if method == "GET":
            resp = requests.get(url, timeout=10)
        elif method == "POST":
            resp = requests.post(url, json=data, timeout=10)
        else:
            return f"不支持的方法: {method}"
        return f"Status: {resp.status_code}\n{resp.text[:2000]}"
    except Exception as e:
        return f"请求失败: {e}"
```

---

## 第 8 章：实战 — 投研工具集（akshare 封装）

```python
"""
投研工具集 — 基于 akshare
pip install akshare
"""
import akshare as ak
import pandas as pd

def get_realtime_quote(symbol: str) -> str:
    """获取股票实时行情"""
    try:
        df = ak.stock_zh_a_spot_em()
        row = df[df["代码"] == symbol]
        if row.empty:
            return f"未找到股票 {symbol}"
        r = row.iloc[0]
        return (
            f"股票: {r['名称']}({symbol})\n"
            f"当前价: {r['最新价']}\n"
            f"涨跌幅: {r['涨跌幅']}%\n"
            f"成交量: {r['成交量']}\n"
            f"成交额: {r['成交额']}"
        )
    except Exception as e:
        return f"获取行情失败: {e}"

def get_history_data(symbol: str, days: int = 30) -> str:
    """获取历史 K 线数据"""
    try:
        df = ak.stock_zh_a_hist(
            symbol=symbol, period="daily",
            start_date=(pd.Timestamp.now() - pd.Timedelta(days=days)).strftime("%Y%m%d"),
            end_date=pd.Timestamp.now().strftime("%Y%m%d"),
            adjust="qfq"
        )
        if df.empty:
            return f"未找到 {symbol} 的历史数据"
        recent = df.tail(5)
        result = f"最近 5 个交易日 ({symbol}):\n"
        for _, row in recent.iterrows():
            result += (
                f"  {row['日期']}: 开{row['开盘']} "
                f"高{row['最高']} 低{row['最低']} "
                f"收{row['收盘']} 量{row['成交量']}\n"
            )
        return result
    except Exception as e:
        return f"获取历史数据失败: {e}"

def get_financial_data(symbol: str) -> str:
    """获取财务数据"""
    try:
        df = ak.stock_financial_analysis_indicator(symbol=symbol)
        if df.empty:
            return f"未找到 {symbol} 的财务数据"
        latest = df.iloc[0]
        return (
            f"财务指标 ({symbol}):\n"
            f"  每股收益: {latest.get('摊薄每股收益(元)', 'N/A')}\n"
            f"  净资产收益率: {latest.get('净资产收益率(%)', 'N/A')}%\n"
            f"  资产负债率: {latest.get('资产负债率(%)', 'N/A')}%\n"
        )
    except Exception as e:
        return f"获取财务数据失败: {e}"

def get_money_flow(symbol: str) -> str:
    """获取资金流向"""
    try:
        df = ak.stock_individual_fund_flow(stock=symbol, market="sh")
        if df.empty:
            return f"未找到 {symbol} 的资金流向"
        latest = df.iloc[-1]
        return (
            f"资金流向 ({symbol}):\n"
            f"  日期: {latest.get('日期', 'N/A')}\n"
            f"  主力净流入: {latest.get('主力净流入-净额', 'N/A')}\n"
            f"  超大单净流入: {latest.get('超大单净流入-净额', 'N/A')}\n"
        )
    except Exception as e:
        return f"获取资金流向失败: {e}"

def get_sector_data() -> str:
    """获取行业板块涨跌"""
    try:
        df = ak.stock_board_industry_name_em()
        if df.empty:
            return "未获取到板块数据"
        top = df.head(10)
        result = "今日涨幅前 10 板块:\n"
        for _, row in top.iterrows():
            result += f"  {row['板块名称']}: {row.get('涨跌幅', 'N/A')}%\n"
        return result
    except Exception as e:
        return f"获取板块数据失败: {e}"

def get_stock_announcement(symbol: str) -> str:
    """获取上市公司公告"""
    try:
        df = ak.stock_notice_report(symbol=symbol)
        if df.empty:
            return f"未找到 {symbol} 的公告"
        recent = df.head(5)
        result = f"最新公告 ({symbol}):\n"
        for _, row in recent.iterrows():
            result += f"  - {row.get('标题', 'N/A')} ({row.get('日期', 'N/A')})\n"
        return result
    except Exception as e:
        return f"获取公告失败: {e}"
```

---

## 阶段项目指引

### 项目 1：01-function-calling

**目标**：实现 5 个基础工具，能被 LLM 正确调用。

**功能要求**：
- [ ] 搜索、计算、文件、SQL、HTTP 5 个工具
- [ ] JSON Schema 定义
- [ ] Claude 和 OpenAI 两种格式
- [ ] 并行执行
- [ ] 错误处理
- [ ] 交互式 CLI

### 项目 2：02-stock-toolkit

**目标**：投研工具集，6 个 akshare 工具。

**功能要求**：
- [ ] 实时行情、历史数据、财务、资金流向、公告、板块
- [ ] 数据清洗和格式化
- [ ] JSON Schema 定义
- [ ] LLM 调用示例
- [ ] 错误处理

---

## 阶段总结 Checklist

- [ ] 理解 Function Calling 完整流程
- [ ] 掌握 Claude 工具调用 API
- [ ] 掌握 OpenAI 工具调用 API
- [ ] 掌握工具设计最佳实践（命名/描述/参数）
- [ ] 实现并行工具执行
- [ ] 了解 MCP 协议基本概念
- [ ] 完成 5 个基础工具
- [ ] 完成 6 个投研工具

---

## 阶段练习题（10 题 + 参考答案）

### 练习 1：最简 Function Calling
**题目**：实现一个只有一个工具（查天气）的 Function Calling demo，用 Claude API。要求能处理"北京天气怎么样？"这类问题。

**参考答案**：见 `projects/01-function-calling/main.py` 中的 `calculate` 工具实现，替换为天气查询即可。

### 练习 2：工具描述 A/B 测试
**题目**：同一个工具（查股价），写两个不同质量的描述。一个模糊（"获取数据"），一个精确（"获取A股实时行情..."）。测试 LLM 选对工具的准确率。

### 练习 3：并行工具调用
**题目**：给 LLM 提供 3 个工具（查茅台、查五粮液、查泸州老窖价格），问"白酒三巨头现在价格分别是多少？"，验证 LLM 是否并行调用 3 个工具。

### 练习 4：工具错误处理
**题目**：故意让一个工具返回错误（如查询不存在的股票代码），观察 LLM 如何处理。然后改进错误信息，让 LLM 能更好地恢复。

### 练习 5：安全计算工具
**题目**：实现一个不使用 `eval` 的安全数学计算工具（用 AST 解析），测试它能正确计算 `2+3*4` 和拒绝 `__import__('os').system('rm -rf /')`。

### 练习 6：SQL 工具安全
**题目**：实现一个 SQL 查询工具，要求：（1）只允许 SELECT；（2）阻止 DROP/DELETE/UPDATE；（3）限制返回行数。写测试用例验证安全性。

### 练习 7：工具结果格式化
**题目**：同一个工具返回原始数据（JSON），设计两种格式化方案：（1）面向 LLM 的简洁文本；（2）面向用户的表格。对比 LLM 理解效果。

### 练习 8：akshare 投研工具
**题目**：用 akshare 实现一个"获取股票基本面评分"工具，综合 PE、ROE、资产负债率等指标给出 0-100 分。

### 练习 9：Claude vs OpenAI 格式对比
**题目**：同一个工具调用任务，分别用 Claude API 和 OpenAI API 实现，对比代码差异和响应格式差异。

### 练习 10：MCP Server
**题目**：用 `mcp` Python 包实现一个最小的 MCP Server，提供 2 个工具（计算和获取时间）。

---

## 常见困惑 FAQ

**Q: Function Calling 和 JSON mode 有什么区别？**
A: JSON mode 只是强制输出 JSON 格式，但不涉及工具执行。Function Calling 是完整的工具调用协议：LLM 输出工具名+参数 → 你执行 → 结果返回给 LLM。Function Calling 的输出天然就是 JSON。

**Q: 工具描述写多少字合适？**
A: 50-200 字。太短 LLM 不知道何时用，太长浪费 token。关键信息：做什么 + 何时用 + 返回什么。参数描述 20-50 字/个。

**Q: LLM 总是选错工具怎么办？**
A: （1）检查工具描述是否有歧义；（2）减少工具数量（5 个以内最佳）；（3）在 system prompt 中明确"何时用哪个工具"的指引；（4）用 Few-shot 示例演示正确的工具选择。

**Q: 工具执行超时怎么处理？**
A: （1）设置合理的超时时间（HTTP 10s、数据库 5s）；（2）超时后返回有意义的错误信息给 LLM；（3）LLM 可能会尝试替代方案或告知用户。

**Q: 工具返回值太大怎么办？**
A: （1）限制返回行数（SQL 的 LIMIT、列表的 Top N）；（2）只返回关键字段；（3）压缩格式（去掉空格和换行）；（4）如果必须返回大量数据，分页或用摘要。

**Q: 如何让 LLM 正确传中文参数？**
A: 在参数描述中给出中文示例，如 `"description": "城市名称，如 '北京'、'上海'"`。Few-shot 示例也很有效。

**Q: 多个工具功能重叠怎么办？**
A: 合并为一个工具（用参数区分），或者在描述中明确区分："当用户问价格时用 get_price，问历史时用 get_history"。

---

## 外部资源推荐

### 必读
- [Anthropic Tool Use 官方文档](https://docs.anthropic.com/en/docs/build-with-claude/tool-use) — Claude 工具调用完整指南
- [OpenAI Function Calling 官方文档](https://platform.openai.com/docs/guides/function-calling) — OpenAI 工具调用指南
- [MCP 协议规范](https://modelcontextprotocol.io/) — MCP 官方文档

### 进阶
- [OpenAI Function Calling Best Practices](https://platform.openai.com/docs/guides/function-caling#best-practices-for-defining-functions) — 工具设计最佳实践
- [Anthropic Tool Use Guide](https://docs.anthropic.com/en/docs/build-with-claude/tool-use#best-practices-for-tool-definitions) — 工具定义最佳实践

### 工具
- [akshare 官方文档](https://akshare.akfamily.xyz/) — A 股数据接口大全
- [JSON Schema Validator](https://www.jsonschemavalidator.net/) — 在线验证 JSON Schema
