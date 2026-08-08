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
好的命名：
  get_stock_price     — 动词+名词，一看就知道做什么
  search_news         — 清晰无歧义
  calculate_rsi       — 具体明确

差的命名：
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

好的描述：
"获取股票的实时价格。当用户询问某只股票当前价格时使用。
 输入股票代码（如 600519），返回当前价格和涨跌幅。"

差的描述：
"获取股票数据" — 太简短，LLM 不知道何时用
"这是一个非常强大的工具，可以获取各种股票数据..." — 太长太啰嗦
```

### 4.3 参数设计原则

```python
# 好的参数设计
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

### 4.5 工具设计 Checklist

在设计每个工具之前，对照以下清单逐项检查：

```
命名检查
  - [ ] 是否是"动词_名词"格式？（如 get_price、search_news）
  - [ ] 名字长度是否在 10-30 个字符之间？
  - [ ] 是否能让人一眼看出功能？（不要 get_data、do_thing）
  - [ ] 命名是否与已有工具不冲突？

描述检查
  - [ ] 第一句话是否说清"做什么"？
  - [ ] 第二句话是否说清"何时调用"？（触发场景）
  - [ ] 是否提及"返回什么"？（输出格式简述）
  - [ ] 总长度是否在 50-200 个字符？
  - [ ] 是否包含 1-2 个典型输入输出示例？

参数检查
  - [ ] 每个参数是否都有 description？
  - [ ] description 中是否包含取值示例？（如"如 '600519'"）
  - [ ] 是否用 enum 约束了有限取值集合？
  - [ ] 是否设置了合理的 default 值？
  - [ ] required 字段是否只包含真正必需的参数？
  - [ ] 参数数量是否控制在 5 个以内？

返回值检查
  - [ ] 返回值是否是纯文本或简洁 JSON？
  - [ ] 返回值长度是否控制在 2000 字符以内？
  - [ ] 错误时是否返回有意义的错误信息（而非崩溃）？
  - [ ] 是否在返回值中包含关键字段名？（LLM 需要上下文）

安全检查
  - [ ] 是否有输入验证（类型检查、范围限制）？
  - [ ] 是否有超时控制？
  - [ ] 是否有权限限制（如只读 vs 读写）？
  - [ ] 是否白名单了可访问的资源（域名、文件路径）？

测试检查
  - [ ] 最小输入能否正常工作？
  - [ ] 非法输入是否返回友好错误？
  - [ ] 超时场景是否优雅降级？
  - [ ] 与 LLM 集成测试：LLM 是否能正确选择并调用此工具？
```

### 4.6 常见工具设计错误（10 个反面教材 + 修正）

**错误 1：万能工具 -- 一个工具干所有事**

```python
# 错误
{
    "name": "get_data",
    "description": "获取各种数据，包括股票、天气、新闻等",
    "parameters": {
        "type": "object",
        "properties": {
            "data_type": {"type": "string"},  # "stock" / "weather" / "news" ...
            "query": {"type": "string"},
            "extra": {"type": "object"}  # 万能逃生口
        }
    }
}
# 问题：LLM 不知道 data_type 该填什么，extra 里放什么
```

```python
# 修正：拆分为独立工具
get_stock_price(symbol: str) -> str       # 获取股价
get_weather(city: str) -> str              # 获取天气
search_news(keyword: str) -> list[str]    # 搜索新闻
```

**错误 2：描述太短 -- LLM 不知道何时调用**

```python
# 错误
{"name": "calculate", "description": "计算"}
# 问题：计算什么？加减乘除？财务指标？为什么不用这个而用另一个工具？

# 修正
{"name": "calculate_rsi", "description": "计算股票的 RSI（相对强弱指标）。"
    "当用户问'这只股票超买还是超卖'、'RSI 多少'时使用。"
    "输入股票代码和天数，返回 RSI 值和买卖建议。"}
```

**错误 3：参数缺少示例 -- LLM 格式猜不对**

```python
# 错误
{"symbol": {"type": "string", "description": "股票代码"}}
# 问题：代码格式是什么？"600519"？"sh600519"？"600519.SH"？

# 修正
{"symbol": {"type": "string", "description": "股票代码，纯6位数字，"
    "如 '600519'（茅台）、'000001'（平安银行）、'300750'（宁德时代）"}}
```

**错误 4：没有错误处理 -- 工具崩溃导致对话中断**

```python
# 错误
def get_price(symbol):
    df = ak.stock_zh_a_spot_em()
    return df[df["代码"] == symbol].iloc[0]["最新价"]
# 问题：symbol 不存在会 IndexError，API 超时会直接抛异常

# 修正
def get_price(symbol):
    try:
        df = ak.stock_zh_a_spot_em()
        row = df[df["代码"] == symbol]
        if row.empty:
            return f"未找到股票 {symbol}，请检查代码是否正确"
        return str(row.iloc[0]["最新价"])
    except Exception as e:
        return f"获取失败: {e}。可能是网络问题，请稍后重试。"
```

**错误 5：返回值过大 -- 吃掉整个 context window**

```python
# 错误
def get_history(symbol):
    df = ak.stock_zh_a_hist(symbol=symbol, period="daily")
    return df.to_string()  # 可能返回 10 万字符

# 修正
def get_history(symbol, days=30):
    df = ak.stock_zh_a_hist(symbol=symbol, period="daily")
    recent = df.tail(days)  # 只返回最近 N 天
    # 进一步精简：只保留关键列
    return recent[["日期", "收盘", "涨跌幅"]].to_string(index=False)
```

**错误 6：用 eval() 做计算 -- 安全隐患**

```python
# 错误
def calculate(expression: str) -> str:
    return str(eval(expression))
# 问题：LLM 可能传入 "__import__('os').system('rm -rf /')"

# 修正：使用 AST 解析，只允许安全的数学运算（见第 7 章）
```

**错误 7：参数类型模糊 -- 该用 enum 却用 string**

```python
# 错误
{"period": {"type": "string", "description": "周期"}}
# 问题：填 "daily"？"1d"？"日线"？"D"？

# 修正
{"period": {"type": "string", "description": "K线周期",
    "enum": ["daily", "weekly", "monthly"]}}
```

**错误 8：工具之间有隐含依赖 -- LLM 不知道调用顺序**

```python
# 错误：两个工具
search_stock(keyword) -> stock_code    # 第一步
get_price(stock_code) -> price         # 第二步需要上一步结果

# 问题：描述中没说明关系，LLM 可能直接调 get_price("茅台") 失败

# 修正：在描述中说明
{"name": "get_price",
 "description": "获取股票价格。需要先用 search_stock 获取股票代码，"
    "再将代码传入本工具。如先搜索'茅台'得到 '600519'，再查询。"}
```

**错误 9：缺少限流控制 -- 被 API 封禁**

```python
# 错误
def search(query):
    return requests.get(f"https://api.search.com?q={query}").text
# 问题：LLM 可能在一次对话中连续调用 20 次

# 修正：添加速率限制
import time
_last_call = {}

def search(query):
    now = time.time()
    if now - _last_call.get("search", 0) < 1:
        time.sleep(1)
    _last_call["search"] = time.time()
    return requests.get(f"https://api.search.com?q={query}", timeout=10).text
```

**错误 10：工具定义与实现不一致**

```python
# 错误：定义说返回 JSON，实现返回纯文本
tool_def = {"description": "...返回 JSON 格式的股票信息..."}
def get_stock(symbol):
    return f"股票{symbol}价格100元"  # 纯文本

# 修正：保持一致
def get_stock(symbol):
    return json.dumps({"symbol": symbol, "price": 100})
```

### 4.7 投研场景工具设计案例分析

**案例 1：财务分析工具设计**

```
场景：用户问"茅台的盈利能力怎么样？"

设计思路：
  LLM 需要 -> 每股收益、净资产收益率、毛利率、净利率
  工具应返回 -> 这些关键指标 + 行业对比 + 趋势

错误做法：
  一个 get_financial_data 返回 100 个财务指标 -> LLM 眼花缭乱

正确做法：
  1. get_profitability(symbol) -> 只返回盈利能力相关指标（5-8 个）
  2. get_valuation(symbol)     -> 只返回估值指标（PE/PB/PS）
  3. get_growth(symbol)        -> 只返回成长指标（营收增速/利润增速）

  LLM 根据问题选择合适的工具，而不是面对一个巨型数据表。
```

```python
def get_profitability(symbol: str) -> str:
    """分析公司盈利能力。当用户问"赚钱能力"、"利润率"、"ROE"时使用。
    返回毛利率、净利率、ROE、每股收益等核心盈利指标。"""
    try:
        df = ak.stock_financial_analysis_indicator(symbol=symbol)
        if df.empty:
            return f"未找到 {symbol} 的财务数据"
        latest = df.iloc[0]
        return (
            f"盈利能力分析 ({symbol}):\n"
            f"  毛利率: {latest.get('销售毛利率(%)', 'N/A')}%\n"
            f"  净利率: {latest.get('销售净利率(%)', 'N/A')}%\n"
            f"  ROE: {latest.get('净资产收益率(%)', 'N/A')}%\n"
            f"  每股收益: {latest.get('摊薄每股收益(元)', 'N/A')} 元"
        )
    except Exception as e:
        return f"获取盈利数据失败: {e}"
```

**案例 2：新闻搜索工具设计**

```
场景：用户问"茅台最近有什么新闻？"

设计难点：
  - 新闻太长 -> 返回值过大
  - 新闻太多 -> 需要筛选
  - 新闻有时效性 -> 需要时间过滤

设计策略：
  - 返回摘要而非全文（每条新闻 100 字以内）
  - 限制返回条数（默认 5 条）
  - 支持时间范围参数
```

```python
def search_stock_news(symbol: str, days: int = 7, limit: int = 5) -> str:
    """搜索股票相关新闻。当用户问"最近有什么消息"、"利好还是利空"时使用。
    返回新闻标题、日期和摘要，按时间倒序排列。"""
    try:
        # 实际实现中调用新闻 API
        news_items = fetch_news(symbol, days=days)[:limit]
        result = f"最近 {days} 天的新闻 ({symbol}):\n"
        for i, news in enumerate(news_items, 1):
            summary = news["summary"][:100] + "..." if len(news["summary"]) > 100 else news["summary"]
            result += f"{i}. [{news['date']}] {news['title']}\n   {summary}\n"
        return result
    except Exception as e:
        return f"搜索新闻失败: {e}"
```

**案例 3：投资组合分析工具**

```
场景：用户问"帮我分析一下我的持仓"

设计难点：
  - 需要同时处理多只股票
  - 需要计算组合层面的指标（集中度、行业分布）
  - 返回结果需要结构化

设计策略：
  - 接收股票列表参数（而非单只股票）
  - 返回组合层面的汇总信息
  - 关键指标 + 风险提示
```

```python
def analyze_portfolio(holdings: list) -> str:
    """分析投资组合。当用户提供持仓列表或问"我的组合怎么样"时使用。
    输入格式: [{"symbol": "600519", "shares": 100, "cost": 1800}, ...]
    返回持仓集中度、行业分布、盈亏汇总。"""
    try:
        total_value = 0
        total_cost = 0
        sectors = {}
        details = []

        for h in holdings:
            price = get_current_price(h["symbol"])
            value = price * h["shares"]
            cost = h["cost"] * h["shares"]
            total_value += value
            total_cost += cost
            sector = get_sector(h["symbol"])
            sectors[sector] = sectors.get(sector, 0) + value
            pnl_pct = (price - h["cost"]) / h["cost"] * 100
            details.append(f"  {h['symbol']}: 现价{price} 成本{h['cost']} 盈亏{pnl_pct:+.1f}%")

        result = f"投资组合分析:\n"
        result += f"  总市值: {total_value:,.0f}\n"
        result += f"  总盈亏: {total_value - total_cost:+,.0f} ({(total_value/total_cost - 1)*100:+.1f}%)\n\n"
        result += "持仓明细:\n" + "\n".join(details) + "\n\n"
        result += "行业分布:\n"
        for sector, val in sorted(sectors.items(), key=lambda x: -x[1]):
            result += f"  {sector}: {val/total_value*100:.1f}%\n"

        # 风险提示
        max_sector_pct = max(sectors.values()) / total_value * 100
        if max_sector_pct > 50:
            result += f"\n[!] 行业集中度过高 ({max_sector_pct:.0f}%)，建议分散配置"

        return result
    except Exception as e:
        return f"组合分析失败: {e}"
```

---

## 第 5 章：并行 vs 串行工具调用

### 5.1 何时并行、何时串行

```
并行（同时执行）：
  查茅台价格 + 查五粮液价格 + 查泸州老窖价格
  -> 三个独立查询，互不依赖

串行（依次执行）：
  1. 搜索"茅台最新公告" -> 得到公告链接
  2. 读取公告内容 -> 需要上一步的链接
  3. 分析公告影响 -> 需要上一步的内容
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
  每个 LLM Provider 有自己的工具格式 -> 碎片化

MCP 方式：
  MCP Server（提供工具）<- 统一协议 -> MCP Client（LLM 应用）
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

## 第 7 章：实战 -- 5 个基础工具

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
        right = _eval_node(node.right)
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

## 第 8 章：实战 -- 投研工具集（akshare 封装）

```python
"""
投研工具集 -- 基于 akshare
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

## 第 9 章：工具调用调试指南

### 9.1 工具选错怎么办

当 LLM 选错了工具（比如问股价，却调用了搜索工具），排查思路：

```
排查步骤：
1. 检查工具描述是否有歧义
   -> "获取数据"太模糊，可能是描述冲突导致 LLM 选错

2. 检查工具描述是否有重叠
   -> 如果 search_news 和 search_stock 的描述都提到"搜索"，
     LLM 可能不知道该用哪个

3. 检查触发词是否被其他工具"抢走"
   -> 用户说"查一下茅台"，search_web 和 get_stock_price 都能匹配
     解决：在 get_stock_price 描述中强调"当用户提到股票名称或代码时"

4. 用 tool_choice 强制指定（OpenAI）
   -> tool_choice={"type": "function", "function": {"name": "get_stock_price"}}

5. 减少工具数量
   -> 工具越多，LLM 选错的概率越大。超过 15 个工具考虑分组。
```

**实战案例：投研 Agent 工具冲突**

```python
# 问题：以下两个工具太像，LLM 经常选错
tool_A = {"name": "search_news", "description": "搜索新闻"}
tool_B = {"name": "get_announcement", "description": "获取公告"}

# 用户问"茅台有什么新消息" -> LLM 有时选 A，有时选 B

# 修正：明确区分使用场景
tool_A = {
    "name": "search_news",
    "description": "搜索股票相关新闻报道。当用户问'有什么消息'、'新闻'、"
        "'媒体报道'时使用。不包括公司官方公告。"
}
tool_B = {
    "name": "get_announcement",
    "description": "获取上市公司官方公告。当用户问'公告'、'公告披露'、"
        "'定期报告'、'业绩预告'时使用。数据来自交易所官方。"
}
```

### 9.2 参数格式错误怎么排查

当 LLM 传入的参数格式不对时：

```
常见错误及修复：

1. 类型错误 -- 该传 int 传了 str
   症状：工具收到 "30" 而非 30
   修复：在工具实现中做类型转换
   def get_history(symbol: str, days: int = 30):
       days = int(days)  # 防御性转换

2. 缺少必填参数
   症状：LLM 只传了部分参数
   修复：在 required 中明确列出必填项
   "required": ["symbol", "start_date"]

3. 枚举值不对
   症状：LLM 传了 "day" 而非 "daily"
   修复：在 description 中给出完整枚举值
   "description": "K线周期: daily(日线), weekly(周线), monthly(月线)"

4. 参数嵌套格式错误
   症状：需要 list of dict，LLM 传了 dict
   修复：在 description 中给出完整示例
   "description": "持仓列表，格式: [{\"symbol\": \"600519\", \"shares\": 100}]"

5. 中文 vs 英文混淆
   症状：LLM 传了 "茅台" 而非 "600519"
   修复：在 description 中强调格式
   "description": "股票代码（6位数字，非中文名称），如 '600519'"
```

**参数校验框架**

```python
def validate_and_fix_args(tool_name: str, args: dict, schema: dict) -> dict:
    """校验并自动修复 LLM 传入的参数"""
    fixed = {}

    for prop_name, prop_schema in schema.get("properties", {}).items():
        value = args.get(prop_name)

        if value is None:
            if prop_name in schema.get("required", []):
                raise ValueError(f"缺少必填参数: {prop_name}")
            continue

        expected_type = prop_schema.get("type")

        # 自动类型转换
        if expected_type == "integer" and isinstance(value, str):
            value = int(value)
        elif expected_type == "number" and isinstance(value, str):
            value = float(value)
        elif expected_type == "string" and not isinstance(value, str):
            value = str(value)

        # 枚举校验
        if "enum" in prop_schema and value not in prop_schema["enum"]:
            closest = min(prop_schema["enum"],
                         key=lambda e: _edit_distance(str(e), str(value)))
            print(f"[自动修正] {prop_name}: '{value}' -> '{closest}'")
            value = closest

        # 范围校验
        if "minimum" in prop_schema:
            value = max(value, prop_schema["minimum"])
        if "maximum" in prop_schema:
            value = min(value, prop_schema["maximum"])

        fixed[prop_name] = value

    return fixed
```

### 9.3 工具返回值过大怎么处理

```
问题：LLM 的 context window 有限，工具返回 5 万字符直接打满。

三层防御策略：

第一层：源头截断（工具内部）
  - 限制返回行数/条数
  - 截断过长字段
  - 只返回关键字段

第二层：格式压缩（工具出口）
  - 去掉无用的格式字符
  - 数值精度控制（保留 2 位小数）
  - 用缩写替代完整文本

第三层：外部摘要（调用后处理）
  - 如果仍超过阈值，对结果做摘要
  - 用一个"摘要工具"包装原始工具
```

```python
# 第一层：源头截断
def get_history(symbol: str, limit: int = 20) -> str:
    df = ak.stock_zh_a_hist(symbol=symbol)
    # 只返回最近 N 条，只保留关键列
    recent = df.tail(limit)[["日期", "收盘", "涨跌幅"]]
    return recent.to_string(index=False)

# 第三层：外部摘要
MAX_RESULT_CHARS = 3000

def call_tool_with_limit(tool_func, **kwargs):
    result = tool_func(**kwargs)
    if len(result) > MAX_RESULT_CHARS:
        # 超过限制时，截断并添加提示
        result = result[:MAX_RESULT_CHARS] + f"\n\n... [结果过长已截断，原始长度 {len(result)} 字符]"
    return result
```

### 9.4 调用链断裂怎么恢复

```
调用链断裂的常见原因：
  1. 中间步骤的工具返回错误
  2. 工具超时无响应
  3. LLM 在多步调用中"忘记"了上下文
  4. 工具返回的结果 LLM 无法理解

恢复策略：
  1. 重试机制（指数退避）
  2. 降级方案（备用工具）
  3. 上下文保持（多轮调用中不丢失信息）
```

**策略 1：重试机制（指数退避）**

```python
import time

def execute_with_retry(tool_func, args, max_retries=3):
    """带重试的工具执行"""
    for attempt in range(max_retries):
        try:
            result = tool_func(**args)
            # 检查结果是否是错误信息
            if isinstance(result, str) and result.startswith(("错误", "失败", "Error")):
                if attempt < max_retries - 1:
                    wait = 2 ** attempt  # 1s, 2s, 4s
                    time.sleep(wait)
                    continue
            return result
        except TimeoutError:
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
                continue
            return "工具超时，请稍后重试"
        except Exception as e:
            return f"工具执行异常: {e}"
    return "重试次数已用完"
```

**策略 2：降级方案（备用工具）**

```python
TOOL_FALLBACK = {
    "get_realtime_quote": ["get_history_data"],  # 实时行情失败，降级用历史数据
    "search_news": ["search_web"],               # 新闻搜索失败，降级用通用搜索
}

def execute_with_fallback(tool_name: str, args: dict, registry: dict):
    """主工具失败时，尝试降级工具"""
    result = registry[tool_name](**args)
    if not result.startswith(("错误", "失败")):
        return result

    # 尝试降级工具
    for fallback_name in TOOL_FALLBACK.get(tool_name, []):
        fallback_func = registry.get(fallback_name)
        if fallback_func:
            result = fallback_func(**args)
            if not result.startswith(("错误", "失败")):
                return f"[降级到 {fallback_name}] {result}"

    return f"所有工具均失败: {result}"
```

**策略 3：上下文保持（多轮调用中不丢失信息）**

```python
class ToolCallContext:
    """维护多步工具调用的上下文"""

    def __init__(self):
        self.steps = []  # 记录每一步的输入输出

    def record(self, step_name: str, tool_name: str, args: dict, result: str):
        self.steps.append({
            "step": step_name,
            "tool": tool_name,
            "args": args,
            "result": result[:500],  # 截断保存
        })

    def get_summary(self) -> str:
        """生成上下文摘要，供 LLM 在后续调用中参考"""
        summary = "已完成的步骤:\n"
        for i, s in enumerate(self.steps, 1):
            summary += f"{i}. [{s['step']}] 调用 {s['tool']} -> {s['result'][:100]}...\n"
        return summary
```

---

## 第 10 章：常见困惑 FAQ

### Q1: Function Calling 和 JSON mode 有什么区别？

```
Function Calling：
  - LLM 不只输出 JSON，而是输出"我要调用某个工具"的请求
  - 你有工具定义（schema），LLM 按照 schema 填参数
  - 你的代码执行工具，把结果返回给 LLM
  - 适用于：需要外部数据或执行操作的场景

JSON mode：
  - LLM 直接输出 JSON 格式的文本
  - 没有工具执行流程，只是输出格式变了
  - 适用于：需要结构化输出但不需要外部调用的场景

什么时候用哪个？
  - "帮我查茅台股价" -> Function Calling（需要调 API）
  - "把这段话翻译成 JSON 格式" -> JSON mode（纯格式转换）
  - "帮我分析这只股票" -> Function Calling（需要查数据）
```

### Q2: 工具描述写多少字合适？

```
经验法则：
  - 最少 30 字：说明做什么
  - 建议 80-150 字：说明做什么 + 何时用 + 返回什么
  - 最多 300 字：超过就太啰嗦了，LLM 反而会被干扰

投研场景建议：
  - 简单工具（如 get_price）：50-80 字
  - 复杂工具（如 analyze_portfolio）：100-200 字
  - 每增加一个特殊使用条件，加 20-30 字

质量比字数重要：
  500 字的废话描述（差）
  100 字精准描述 + 1 个示例（好）
```

### Q3: LLM 总是选错工具怎么办？

```
排查清单：
1. 工具描述是否有歧义？-> 重写描述，消除重叠
2. 工具是否太多？-> 超过 15 个考虑分组
3. 工具描述语言是否与用户语言一致？-> 中文工具用中文描述
4. 是否有"万能工具"抢了专用工具的活？-> 收窄万能工具的描述

最后手段：
  - Claude：在 system prompt 中指导工具选择策略
  - OpenAI：使用 tool_choice="required" 强制调用，或指定具体工具
```

### Q4: 工具执行超时怎么处理？

```python
# 1. 设置合理超时时间
import requests
response = requests.get(url, timeout=10)  # 10 秒超时

# 2. 超时后返回有意义的信息
def get_price(symbol):
    try:
        response = requests.get(f"https://api.example.com/{symbol}", timeout=10)
        return response.text
    except requests.Timeout:
        return f"获取 {symbol} 价格超时，可能是网络波动，请稍后重试"
    except requests.ConnectionError:
        return f"无法连接到数据源，请检查网络"

# 3. 给 LLM 重试提示
# 在返回值中建议 LLM 是否需要重试
return f"数据获取超时（等待 10 秒）。可以尝试重新查询，或使用历史数据替代。"
```

### Q5: 工具返回值太大怎么办？

```
（1）限制返回行数（SQL 的 LIMIT、列表的 Top N）；
（2）只返回关键字段；
（3）压缩格式（去掉空格和换行）；
（4）如果必须返回大量数据，分页或用摘要。
```

### Q6: 如何让 LLM 正确传中文参数？

```
在参数描述中给出中文示例，如 "description": "城市名称，如 '北京'、'上海'"。
Few-shot 示例也很有效。
```

### Q7: 多个工具功能重叠怎么办？

```
合并为一个工具（用参数区分），或者在描述中明确区分：
"当用户问价格时用 get_price，问历史时用 get_history"。
```

### Q8: 工具需要认证/密钥怎么办？

```
原则：密钥绝不传给 LLM，只在你的代码中使用。

架构：
  用户 -> LLM -> 工具调用请求（不含密钥）
                     |
              你的代码（注入密钥）-> 外部 API
                     |
              返回结果 -> LLM

实现方式：
  1. 环境变量：os.environ.get("API_KEY")
  2. 配置文件：读取 config.yaml 中的密钥
  3. 密钥管理服务：AWS Secrets Manager、Vault 等

工具定义中不需要提及密钥，LLM 不需要知道。
```

### Q9: 如何限制工具的调用频率？

```python
import time
from functools import wraps

def rate_limit(calls_per_second: float = 1.0):
    """工具限流装饰器"""
    min_interval = 1.0 / calls_per_second
    last_called = {}

    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            now = time.time()
            elapsed = now - last_called.get(func.__name__, 0)
            if elapsed < min_interval:
                time.sleep(min_interval - elapsed)
            last_called[func.__name__] = time.time()
            return func(*args, **kwargs)
        return wrapper
    return decorator

@rate_limit(calls_per_second=0.5)  # 每 2 秒最多 1 次
def get_stock_price(symbol: str) -> str:
    ...
```

### Q10: 一个对话中最多能定义多少个工具？

```
理论限制：
  - Claude：官方未明确限制，实践中 50+ 个工具可用，但有 context 占用
  - OpenAI：128 个工具（硬限制）

实际建议：
  - 10 个以内：最佳，LLM 选择准确率最高
  - 10-20 个：可以接受，需要好的描述
  - 20-50 个：需要分组策略
  - 50+ 个：必须做工具路由/分组

分组策略：
  1. 按场景分组：投研工具组、文件工具组、通信工具组
  2. 动态加载：根据用户问题，只注入相关工具
  3. 二级路由：先用"分类工具"判断场景，再注入具体工具
```

### Q11: Function Calling 的成本怎么算？

```
工具定义占用 tokens：
  每个工具定义大约消耗 200-500 tokens
  20 个工具 = 4000-10000 tokens 额外消耗

工具返回值占用 tokens：
  每次工具调用的返回值会进入 context
  5 次调用 x 2000 字 = 约 5000-8000 tokens

优化方法：
  1. 精简工具描述（但不能太简略）
  2. 控制工具返回值大小
  3. 动态注入工具（只注入需要的）
  4. 定期清理 context（移除过早的工具结果）

成本公式：
  工具相关 tokens = 工具定义 + 工具返回值 + 工具调用请求
  = (工具数 x 300) + (调用次数 x 1500) + (调用次数 x 200)
```

### Q12: 如何测试工具是否设计得好？

```
自测方法：

1. 零样本测试
   给 LLM 一个用户问题（不给任何提示），看它是否能：
   - 选对工具
   - 填对参数
   - 处理返回结果

2. 边界测试
   测试极端输入：
   - 空字符串：LLM 会不会传空？
   - 不存在的代码：LLM 会不会传 "XXXXXX"？
   - 超大数值：LLM 会不会传 days=99999？

3. 多步测试
   测试需要多工具协作的场景：
   "比较茅台和五粮液的股价" -> 需要调用两次 get_price

4. 描述消歧测试
   给一个模糊的问题，看 LLM 是否选对工具：
   "茅台的消息" -> 该用 search_news 还是 get_announcement？

5. 回归测试
   修改描述后，重新跑之前的测试，确保没有引入新问题
```

### Q13: 工具调用和 RAG 什么关系？

```
两者解决不同问题，经常配合使用：

Function Calling（工具调用）：
  - 实时获取数据（股价、天气、最新新闻）
  - 执行操作（发送邮件、写数据库）
  - 数据来源：外部 API、数据库、文件系统

RAG（检索增强生成）：
  - 从知识库中检索相关信息
  - 基于检索结果回答问题
  - 数据来源：向量数据库、文档库

配合使用：
  用户："茅台的商业模式是什么？和五粮液有什么区别？"

  步骤 1（RAG）：从研报库中检索茅台和五粮液的商业模式分析
  步骤 2（工具调用）：调用 get_price 获取两者实时股价对比
  步骤 3（LLM 综合）：结合 RAG 检索结果和实时股价，生成分析报告

简单说：RAG 提供背景知识，工具调用提供实时数据。
```

### Q14: 如何处理工具调用的安全风险？

```
核心原则：永远不要完全信任 LLM 的工具调用。

风险清单：
1. 注入攻击 -- LLM 被诱导调用危险工具
   防御：白名单可调用的工具，敏感操作需人工确认

2. SQL 注入 -- LLM 生成恶意 SQL
   防御：只允许 SELECT，使用参数化查询

3. 路径穿越 -- LLM 读写不该访问的文件
   防御：限制可访问的目录范围

4. API 滥用 -- LLM 高频调用外部 API
   防御：限流 + 配额

5. 数据泄露 -- 工具返回了敏感信息
   防御：工具内部做数据脱敏

分级策略：
  低风险（只读查询）：自动执行，无需确认
  中风险（写操作）：记录日志，可选确认
  高风险（删除/发送）：必须人工确认
```

---

## 第 11 章：外部资源推荐

### 第 1 章资源：Function Calling 原理

1. **Anthropic 官方文档 -- Tool Use**
   https://docs.anthropic.com/en/docs/build-with-claude/tool-use
   Claude 工具调用的权威指南，包含所有参数说明和最佳实践。

2. **OpenAI 官方文档 -- Function Calling**
   https://platform.openai.com/docs/guides/function-calling
   OpenAI 的函数调用完整文档，与 Claude 对比学习效果最佳。

3. **OpenAI Cookbook -- How to call functions with chat models**
   https://cookbook.openai.com/examples/how_to_call_functions_with_chat_models
   实战示例丰富，从简单到复杂的函数调用案例。

### 第 2 章资源：Claude 工具调用详解

1. **Anthropic -- Tool Use Examples**
   https://github.com/anthropics/anthropic-cookbook/tree/main/tool_use
   官方 Cookbook，包含多个实战工具调用示例。

2. **Anthropic -- Extended Thinking with Tool Use**
   https://docs.anthropic.com/en/docs/build-with-claude/extended-thinking
   如何在扩展思考模式下使用工具调用，高级用法。

### 第 3 章资源：OpenAI 工具调用详解

1. **OpenAI -- Structured Outputs**
   https://platform.openai.com/docs/guides/structured-outputs
   理解 JSON mode 和 Function Calling 的关系与区别。

2. **OpenAI -- Parallel Function Calling**
   https://platform.openai.com/docs/guides/function-calling#parallel-function-calling
   并行函数调用的详细说明。

### 第 4 章资源：工具设计最佳实践

1. **Anthropic -- Tool Use Best Practices**
   https://docs.anthropic.com/en/docs/build-with-claude/tool-use#best-practices-for-tool-design
   官方给出的工具设计最佳实践清单。

2. **LangChain -- Tools Documentation**
   https://python.langchain.com/docs/concepts/tools/
   LangChain 的工具设计理念和模式，可借鉴其设计思路。

3. **OpenAI -- Function Calling Best Practices**
   https://platform.openai.com/docs/guides/function-calling#best-practices
   OpenAI 视角的函数调用最佳实践。

### 第 5 章资源：并行 vs 串行工具调用

1. **Anthropic -- Agentic Tool Use Patterns**
   https://docs.anthropic.com/en/docs/build-with-claude/agentic-tool-use-patterns
   Claude 的 Agent 模式工具调用，包含并行和串行模式。

2. **OpenAI -- Agents SDK**
   https://github.com/openai/openai-agents-python
   OpenAI 的 Agent SDK，内置了工具编排和并行执行能力。

### 第 6 章资源：MCP 协议

1. **MCP 官方规范**
   https://modelcontextprotocol.io/
   MCP 协议的完整规范和文档。

2. **MCP GitHub 仓库**
   https://github.com/modelcontextprotocol
   官方实现和多个语言的 SDK。

3. **Anthropic -- MCP Introduction**
   https://www.anthropic.com/news/model-context-protocol
   MCP 发布时的官方介绍，帮助理解设计初衷。

### 第 7-8 章资源：实战工具

1. **akshare 官方文档**
   https://akshare.akfamily.xyz/
   投研数据获取的完整 API 参考。

2. **Python AST 文档**
   https://docs.python.org/3/library/ast.html
   安全计算工具用到的 AST 解析器文档。

3. **OWASP -- LLM Security**
   https://owasp.org/www-project-top-10-for-large-language-model-applications/
   LLM 应用安全 Top 10，工具调用安全的权威参考。

### 第 9 章资源：调试指南

1. **LangSmith**
   https://docs.smith.langchain.com/
   LLM 应用调试平台，可以追踪工具调用链路。

2. **Anthropic -- Claude Code Debugging**
   https://docs.anthropic.com/en/docs/claude-code
   Claude Code 中的调试技巧，适用于工具调用调试。

### 第 10 章资源：FAQ 进阶

1. **Simon Willison -- Tips on using LLMs**
   https://simonwillison.net/series/using-llms/
   Simon Willison 的系列文章，包含大量 Function Calling 实战经验。

2. **Chip Huyen -- AI Engineering**
   https://huyenchip.com/ai-engineering/
   AI 工程化实践，包含工具调用和 Agent 的生产级建议。

### 综合工具

- [JSON Schema Validator](https://www.jsonschemavalidator.net/) -- 在线验证 JSON Schema

---

## 第 12 章：阶段练习题（10 题 + 参考答案）

### 练习 1：设计天气工具的 JSON Schema

**题目**：设计一个天气查询工具的 JSON Schema，需要支持：
- 查询指定城市天气
- 可选指定日期（默认今天）
- 返回温度、湿度、天气状况

**参考答案**：

```json
{
    "name": "get_weather",
    "description": "获取指定城市的天气信息。当用户询问天气、温度、是否下雨时使用。返回温度、湿度和天气状况。",
    "input_schema": {
        "type": "object",
        "properties": {
            "city": {
                "type": "string",
                "description": "城市名称，如 '北京'、'上海'、'深圳'"
            },
            "date": {
                "type": "string",
                "description": "查询日期，格式 'YYYY-MM-DD'，默认今天",
                "default": "today"
            }
        },
        "required": ["city"]
    }
}
```

**考察要点**：命名规范、描述质量、默认值设置、required 设计。

---

### 练习 2：修复错误的工具设计

**题目**：以下工具设计有哪些问题？请修正。

```json
{
    "name": "data",
    "description": "获取数据",
    "parameters": {
        "type": "object",
        "properties": {
            "type": {"type": "string"},
            "q": {"type": "string"},
            "n": {"type": "integer"}
        }
    }
}
```

**参考答案**：

```json
{
    "name": "search_stock_news",
    "description": "搜索股票相关新闻。当用户问'有什么新闻'、'最新消息'时使用。输入股票代码，返回最近的新闻标题和摘要。",
    "input_schema": {
        "type": "object",
        "properties": {
            "symbol": {
                "type": "string",
                "description": "股票代码，如 '600519'（茅台）"
            },
            "limit": {
                "type": "integer",
                "description": "返回新闻条数，默认 5，最大 20",
                "default": 5,
                "minimum": 1,
                "maximum": 20
            }
        },
        "required": ["symbol"]
    }
}
```

**修正的问题**：
1. 命名太模糊 -> 改为语义明确的名字
2. 描述太短 -> 说明功能和触发场景
3. 参数名不直观 -> q->symbol, n->limit
4. 缺少参数描述 -> 每个参数加上 description
5. 没有 required -> 明确必填参数
6. 缺少约束 -> 添加 default、minimum、maximum

---

### 练习 3：判断并行 vs 串行

**题目**：以下 3 个场景，判断应该并行还是串行执行，说明理由。

1. "比较茅台和五粮液的股价"
2. "找到茅台最近的公告，然后分析公告内容"
3. "查一下所有白酒股的涨跌幅"

**参考答案**：

1. **并行** -- 两次 get_price 调用互相独立，没有依赖关系。
2. **串行** -- 第二步分析需要第一步的公告链接/内容，有数据依赖。
3. **并行** -- 查询多只股票的涨跌幅互相独立。但需要先确定白酒股列表（可能需要一个 get_sector_stocks 工具），然后并行查询各只股票。

---

### 练习 4：处理工具返回值过大

**题目**：以下函数返回的数据太大（可能超过 10 万字符），请修改使其返回值控制在 2000 字符以内。

```python
def get_stock_history(symbol: str) -> str:
    df = ak.stock_zh_a_hist(symbol=symbol, period="daily", adjust="qfq")
    return df.to_string()
```

**参考答案**：

```python
def get_stock_history(symbol: str, days: int = 30) -> str:
    """获取股票历史 K 线数据，返回最近 N 天的关键数据。"""
    try:
        df = ak.stock_zh_a_hist(
            symbol=symbol, period="daily",
            start_date=(pd.Timestamp.now() - pd.Timedelta(days=days)).strftime("%Y%m%d"),
            end_date=pd.Timestamp.now().strftime("%Y%m%d"),
            adjust="qfq"
        )
        if df.empty:
            return f"未找到 {symbol} 的历史数据"

        # 只保留关键列
        key_columns = ["日期", "开盘", "最高", "最低", "收盘", "涨跌幅", "成交量"]
        df = df[key_columns]

        # 只返回最近 10 个交易日
        recent = df.tail(10)

        # 格式化为人类可读文本
        result = f"{symbol} 最近 10 个交易日 K 线:\n"
        for _, row in recent.iterrows():
            result += (
                f"  {row['日期']}: "
                f"开{row['开盘']:.2f} 高{row['最高']:.2f} "
                f"低{row['最低']:.2f} 收{row['收盘']:.2f} "
                f"涨跌{row['涨跌幅']:+.2f}%\n"
            )

        # 添加统计摘要
        result += f"\n{days} 日统计: "
        result += f"最高 {df['最高'].max():.2f}, "
        result += f"最低 {df['最低'].min():.2f}, "
        result += f"平均成交量 {df['成交量'].mean():.0f}"

        return result
    except Exception as e:
        return f"获取 {symbol} 历史数据失败: {e}"
```

**优化要点**：限制列数、限制行数、数值格式化、添加摘要统计。

---

### 练习 5：实现安全的 SQL 工具

**题目**：设计一个 SQL 查询工具，需要防止：
1. 非 SELECT 查询（禁止 DELETE、UPDATE、DROP）
2. SQL 注入
3. 返回结果过大

**参考答案**：

```python
import sqlite3
import re

def safe_query_sql(database: str, sql: str) -> str:
    """安全的 SQL 查询工具。只允许 SELECT，防止注入，限制返回行数。"""
    # 1. 白名单检查：只允许 SELECT
    sql_stripped = sql.strip().upper()
    if not sql_stripped.startswith("SELECT"):
        return "安全限制：只允许 SELECT 查询语句"

    # 2. 禁止危险关键词
    dangerous_keywords = ["DROP", "DELETE", "UPDATE", "INSERT", "ALTER",
                          "CREATE", "TRUNCATE", "EXEC", "EXECUTE"]
    for kw in dangerous_keywords:
        if re.search(rf'\b{kw}\b', sql_stripped):
            return f"安全限制：禁止使用 {kw} 语句"

    # 3. 禁止注释符（防注入）
    if "--" in sql or "/*" in sql or ";" in sql.rstrip(";"):
        return "安全限制：SQL 中不允许包含注释或多语句"

    # 4. 执行查询（限制行数）
    try:
        conn = sqlite3.connect(database)
        conn.execute("PRAGMA max_page_count = 1000")  # 限制数据库大小

        # 自动添加 LIMIT
        if "LIMIT" not in sql_stripped:
            sql = sql.rstrip(";") + " LIMIT 100"

        cursor = conn.execute(sql)
        columns = [desc[0] for desc in cursor.description]
        rows = cursor.fetchall()
        conn.close()

        # 5. 格式化结果（控制大小）
        result = f"查询结果 ({len(rows)} 行):\n"
        result += " | ".join(columns) + "\n"
        result += "-" * 40 + "\n"
        for row in rows[:50]:  # 最多显示 50 行
            result += " | ".join(str(v)[:50] for v in row) + "\n"
        if len(rows) > 50:
            result += f"... 还有 {len(rows) - 50} 行未显示"

        return result
    except Exception as e:
        return f"查询执行失败: {e}"
```

---

### 练习 6：工具描述消歧

**题目**：以下 3 个工具描述有重叠，请重写使 LLM 能准确区分。

```python
tool_A = {"name": "search", "description": "搜索信息"}
tool_B = {"name": "get_news", "description": "获取新闻"}
tool_C = {"name": "get_data", "description": "获取数据"}
```

**参考答案**：

```python
tool_A = {
    "name": "search_web",
    "description": "在互联网上搜索通用信息。当问题不涉及股票或新闻时使用，"
        "如搜索概念定义、百科知识、技术问题等。不用于查询股票数据或新闻。"
}

tool_B = {
    "name": "get_stock_news",
    "description": "获取股票相关新闻报道。当用户问某只股票的'新闻'、'消息'、"
        "'媒体报道'、'利好利空'时使用。只用于股票相关话题。"
}

tool_C = {
    "name": "get_stock_price",
    "description": "获取股票的实时价格和涨跌数据。当用户问'股价'、'多少钱'、"
        "'涨了还是跌了'时使用。只用于查询具体股票的价格数据。"
}
```

**消歧策略**：明确边界（"不用于"）、明确触发词（"当用户问"）、明确适用范围（"只用于"）。

---

### 练习 7：实现工具超时和重试

**题目**：实现一个通用的工具执行包装器，支持：
- 超时控制（默认 10 秒）
- 失败重试（默认 3 次，指数退避）
- 降级方案

**参考答案**：

```python
import time
import signal
from functools import wraps

class ToolTimeoutError(Exception):
    pass

def timeout_handler(signum, frame):
    raise ToolTimeoutError("工具执行超时")

def robust_tool_call(timeout: int = 10, max_retries: int = 3, fallback=None):
    """通用工具执行包装器"""
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            last_error = None

            for attempt in range(max_retries):
                try:
                    # 设置超时（Unix only）
                    signal.signal(signal.SIGALRM, timeout_handler)
                    signal.alarm(timeout)
                    result = func(*args, **kwargs)
                    signal.alarm(0)  # 取消超时

                    # 检查是否返回了错误信息
                    if not _is_error_result(result):
                        return result

                    last_error = result
                    if attempt < max_retries - 1:
                        wait_time = 2 ** attempt
                        time.sleep(wait_time)

                except ToolTimeoutError:
                    signal.alarm(0)
                    last_error = f"超时（{timeout}秒）"
                    if attempt < max_retries - 1:
                        time.sleep(2 ** attempt)

                except Exception as e:
                    signal.alarm(0)
                    last_error = str(e)
                    if attempt < max_retries - 1:
                        time.sleep(2 ** attempt)

            # 所有重试失败，尝试降级
            if fallback:
                try:
                    return fallback(*args, **kwargs)
                except Exception as e:
                    return f"降级方案也失败: {e}"

            return f"工具执行失败（重试 {max_retries} 次）: {last_error}"
        return wrapper
    return decorator

def _is_error_result(result) -> bool:
    if not isinstance(result, str):
        return False
    error_prefixes = ("错误", "失败", "Error", "Failed", "超时")
    return any(result.startswith(p) for p in error_prefixes)

# 使用示例
def fallback_price(symbol):
    return f"[降级] 无法获取 {symbol} 实时价格，请稍后重试"

@robust_tool_call(timeout=10, max_retries=3, fallback=fallback_price)
def get_price(symbol: str) -> str:
    import requests
    resp = requests.get(f"https://api.example.com/price/{symbol}", timeout=10)
    return f"{symbol}: {resp.json()['price']} 元"
```

---

### 练习 8：设计投研 Agent 的工具集

**题目**：为一个"A 股投研 Agent"设计工具集。需求：
- 用户可以问股票行情、财务数据、新闻
- 可以做简单的技术分析
- 工具数量控制在 10 个以内

**参考答案**：

```python
TOOL_SET = [
    # === 数据查询类（5 个）===
    {
        "name": "get_stock_quote",
        "description": "获取股票实时行情（价格、涨跌幅、成交量）。"
            "当用户问'股价'、'多少钱'、'涨跌'时使用。"
            "输入股票代码（如 '600519'），返回当前价格、涨跌幅、成交量。",
        "input_schema": {
            "type": "object",
            "properties": {
                "symbol": {"type": "string", "description": "6位股票代码，如 '600519'"}
            },
            "required": ["symbol"]
        }
    },
    {
        "name": "get_kline_data",
        "description": "获取股票历史 K 线数据。当用户问'走势'、'K线'、'历史价格'时使用。"
            "返回指定天数的开高低收数据。",
        "input_schema": {
            "type": "object",
            "properties": {
                "symbol": {"type": "string", "description": "股票代码"},
                "days": {"type": "integer", "description": "天数，默认30", "default": 30}
            },
            "required": ["symbol"]
        }
    },
    {
        "name": "get_financial_report",
        "description": "获取公司财务指标。当用户问'盈利能力'、'财务状况'、'ROE'、'PE'时使用。"
            "返回关键财务指标：净利润、营收、ROE、PE、PB。",
        "input_schema": {
            "type": "object",
            "properties": {
                "symbol": {"type": "string", "description": "股票代码"},
                "report_type": {"type": "string", "description": "报告类型",
                    "enum": ["profitability", "valuation", "growth", "all"],
                    "default": "all"}
            },
            "required": ["symbol"]
        }
    },
    {
        "name": "get_fund_flow",
        "description": "获取资金流向数据。当用户问'主力资金'、'北向资金'、'资金流入流出'时使用。"
            "返回主力、超大单、大单的净流入金额。",
        "input_schema": {
            "type": "object",
            "properties": {
                "symbol": {"type": "string", "description": "股票代码"},
                "days": {"type": "integer", "description": "天数，默认5", "default": 5}
            },
            "required": ["symbol"]
        }
    },
    {
        "name": "search_stock_news",
        "description": "搜索股票相关新闻。当用户问'新闻'、'消息'、'公告'时使用。"
            "返回新闻标题、日期和摘要。",
        "input_schema": {
            "type": "object",
            "properties": {
                "symbol": {"type": "string", "description": "股票代码"},
                "keyword": {"type": "string", "description": "可选的关键词过滤"},
                "limit": {"type": "integer", "description": "条数，默认5", "default": 5}
            },
            "required": ["symbol"]
        }
    },

    # === 分析计算类（3 个）===
    {
        "name": "calculate_technical_indicator",
        "description": "计算技术指标。当用户问'MACD'、'RSI'、'KDJ'、'均线'时使用。"
            "输入股票代码和指标类型，返回计算结果和信号。",
        "input_schema": {
            "type": "object",
            "properties": {
                "symbol": {"type": "string", "description": "股票代码"},
                "indicator": {"type": "string", "description": "指标类型",
                    "enum": ["MA", "MACD", "RSI", "KDJ", "BOLL"]},
                "period": {"type": "integer", "description": "计算周期，默认20", "default": 20}
            },
            "required": ["symbol", "indicator"]
        }
    },
    {
        "name": "compare_stocks",
        "description": "比较多只股票的关键指标。当用户问'对比'、'比较'、'哪个好'时使用。"
            "输入多个股票代码，返回对比表格。",
        "input_schema": {
            "type": "object",
            "properties": {
                "symbols": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "股票代码列表，如 ['600519', '000858']",
                    "minItems": 2,
                    "maxItems": 10
                }
            },
            "required": ["symbols"]
        }
    },
    {
        "name": "get_sector_analysis",
        "description": "获取行业板块分析。当用户问'板块'、'行业'、'哪个板块涨得好'时使用。"
            "返回板块涨跌排名和领涨股。",
        "input_schema": {
            "type": "object",
            "properties": {
                "top_n": {"type": "integer", "description": "显示前 N 个板块", "default": 10}
            }
        }
    },

    # === 辅助类（2 个）===
    {
        "name": "search_stock_code",
        "description": "根据公司名称或简称查找股票代码。当用户说公司名而非代码时使用，"
            "如输入'茅台'返回'600519'。是其他工具的前置步骤。",
        "input_schema": {
            "type": "object",
            "properties": {
                "keyword": {"type": "string", "description": "公司名称或简称，如'茅台'、'宁德时代'"}
            },
            "required": ["keyword"]
        }
    },
    {
        "name": "safe_calculate",
        "description": "安全的数学计算器。当需要计算收益率、估值等数值时使用。"
            "支持加减乘除和幂运算。如 '1800*100-1750*100'。",
        "input_schema": {
            "type": "object",
            "properties": {
                "expression": {"type": "string", "description": "数学表达式，如 '1800*100*(1+0.05)'"}
            },
            "required": ["expression"]
        }
    }
]
```

**设计思路**：数据查询 5 个 + 分析计算 3 个 + 辅助 2 个 = 10 个，覆盖完整投研流程。

---

### 练习 9：实现工具调用的错误恢复

**题目**：以下代码在工具调用失败时会直接报错。请添加错误恢复机制。

```python
def run_agent(user_message, tools, tool_registry):
    response = call_llm(user_message, tools)
    for tool_call in response.tool_calls:
        result = tool_registry[tool_call.name](**tool_call.args)
        # 如果这里失败了怎么办？
    return call_llm_with_results(response, results)
```

**参考答案**：

```python
def run_agent(user_message, tools, tool_registry, max_retries=2):
    """带错误恢复的 Agent 主循环"""
    messages = [{"role": "user", "content": user_message}]

    for turn in range(5):  # 最多 5 轮工具调用
        response = call_llm(messages, tools)

        # 没有工具调用，返回最终回答
        if not response.tool_calls:
            return response.content

        results = []
        for tool_call in response.tool_calls:
            result = _execute_with_recovery(
                tool_call, tool_registry, max_retries
            )
            results.append(result)

        # 把工具结果加入消息历史
        messages.append({"role": "assistant", "content": response.content})
        for tc, result in zip(response.tool_calls, results):
            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": result,
            })

    return "对话轮数已达上限，请尝试简化问题。"

def _execute_with_recovery(tool_call, registry, max_retries):
    """单个工具的执行与恢复"""
    tool_name = tool_call.name
    tool_args = tool_call.args

    # 检查工具是否存在
    tool_func = registry.get(tool_name)
    if not tool_func:
        return f"未知工具 '{tool_name}'。可用工具: {', '.join(registry.keys())}"

    # 带重试的执行
    last_error = None
    for attempt in range(max_retries + 1):
        try:
            result = tool_func(**tool_args)

            # 检查结果是否是工具自己返回的错误
            if _is_error_result(result):
                last_error = result
                if attempt < max_retries:
                    time.sleep(1)
                    continue
            return result

        except TimeoutError:
            last_error = f"工具 {tool_name} 超时"
            if attempt < max_retries:
                time.sleep(2 ** attempt)

        except TypeError as e:
            # 参数类型错误，不重试
            return f"工具 {tool_name} 参数错误: {e}。请检查参数格式。"

        except Exception as e:
            last_error = f"工具 {tool_name} 异常: {e}"
            if attempt < max_retries:
                time.sleep(1)

    # 所有重试失败，返回错误信息让 LLM 处理
    return (
        f"工具 {tool_name} 执行失败（已重试 {max_retries} 次）: {last_error}\n"
        f"建议：尝试使用其他工具获取类似信息，或告知用户暂时无法获取该数据。"
    )
```

---

### 练习 10：综合实战 -- 设计一个完整的工具调用系统

**题目**：设计一个"智能投研助手"的工具调用系统，要求：
1. 包含至少 5 个工具
2. 有工具选择的 system prompt
3. 有完整的错误处理
4. 支持并行调用
5. 有对话历史管理

**参考答案**：

```python
"""
智能投研助手 -- 工具调用系统完整实现
"""
import anthropic
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

client = anthropic.Anthropic()

# ========== 1. 工具定义 ==========
TOOLS = [
    {
        "name": "get_stock_quote",
        "description": "获取股票实时行情（价格、涨跌幅、成交量）。"
            "当用户问某只股票'多少钱'、'涨了还是跌了'时使用。",
        "input_schema": {
            "type": "object",
            "properties": {
                "symbol": {"type": "string", "description": "6位股票代码，如 '600519'"}
            },
            "required": ["symbol"]
        }
    },
    {
        "name": "get_financial_data",
        "description": "获取公司财务指标（PE、ROE、净利润增速等）。"
            "当用户问'估值'、'盈利能力'、'财务状况'时使用。",
        "input_schema": {
            "type": "object",
            "properties": {
                "symbol": {"type": "string", "description": "6位股票代码"},
                "metrics": {
                    "type": "string",
                    "description": "指标类型",
                    "enum": ["valuation", "profitability", "growth", "all"]
                }
            },
            "required": ["symbol"]
        }
    },
    {
        "name": "search_news",
        "description": "搜索股票相关新闻。当用户问'新闻'、'消息'、'公告'时使用。",
        "input_schema": {
            "type": "object",
            "properties": {
                "symbol": {"type": "string", "description": "6位股票代码"},
                "days": {"type": "integer", "description": "搜索最近N天", "default": 7}
            },
            "required": ["symbol"]
        }
    },
    {
        "name": "compare_stocks",
        "description": "比较多只股票的关键指标。当用户问'哪个好'、'对比'时使用。",
        "input_schema": {
            "type": "object",
            "properties": {
                "symbols": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "股票代码列表，如 ['600519', '000858']"
                }
            },
            "required": ["symbols"]
        }
    },
    {
        "name": "safe_calculate",
        "description": "安全的数学计算器。计算收益率、估值等数值时使用。",
        "input_schema": {
            "type": "object",
            "properties": {
                "expression": {"type": "string", "description": "数学表达式"}
            },
            "required": ["expression"]
        }
    },
]

# ========== 2. 工具实现（带错误处理）==========
TOOL_REGISTRY = {}

def register_tool(name):
    def decorator(func):
        TOOL_REGISTRY[name] = func
        return func
    return decorator

@register_tool("get_stock_quote")
def _get_quote(symbol: str) -> str:
    try:
        import akshare as ak
        df = ak.stock_zh_a_spot_em()
        row = df[df["代码"] == symbol]
        if row.empty:
            return f"未找到股票 {symbol}，请检查代码"
        r = row.iloc[0]
        return f"{r['名称']}({symbol}): 现价{r['最新价']}元, 涨跌{r['涨跌幅']}%, 量{r['成交量']}"
    except Exception as e:
        return f"获取行情失败: {e}"

@register_tool("get_financial_data")
def _get_financial(symbol: str, metrics: str = "all") -> str:
    try:
        import akshare as ak
        df = ak.stock_financial_analysis_indicator(symbol=symbol)
        if df.empty:
            return f"未找到 {symbol} 的财务数据"
        latest = df.iloc[0]
        return (
            f"财务指标 ({symbol}):\n"
            f"  每股收益: {latest.get('摊薄每股收益(元)', 'N/A')}\n"
            f"  ROE: {latest.get('净资产收益率(%)', 'N/A')}%\n"
            f"  资产负债率: {latest.get('资产负债率(%)', 'N/A')}%"
        )
    except Exception as e:
        return f"获取财务数据失败: {e}"

@register_tool("search_news")
def _search_news(symbol: str, days: int = 7) -> str:
    try:
        import akshare as ak
        df = ak.stock_notice_report(symbol=symbol)
        if df.empty:
            return f"未找到 {symbol} 的新闻"
        recent = df.head(5)
        result = f"最新新闻 ({symbol}):\n"
        for _, row in recent.iterrows():
            result += f"  - {row.get('标题', 'N/A')} ({row.get('日期', 'N/A')})\n"
        return result
    except Exception as e:
        return f"搜索新闻失败: {e}"

@register_tool("compare_stocks")
def _compare(symbols: list) -> str:
    try:
        import akshare as ak
        df = ak.stock_zh_a_spot_em()
        result = "股票对比:\n"
        result += f"{'代码':<8} {'名称':<8} {'现价':>8} {'涨跌幅':>8}\n"
        result += "-" * 40 + "\n"
        for symbol in symbols:
            row = df[df["代码"] == symbol]
            if not row.empty:
                r = row.iloc[0]
                result += f"{symbol:<8} {r['名称']:<8} {r['最新价']:>8} {r['涨跌幅']:>7}%\n"
            else:
                result += f"{symbol:<8} 未找到\n"
        return result
    except Exception as e:
        return f"对比失败: {e}"

@register_tool("safe_calculate")
def _calculate(expression: str) -> str:
    import ast, operator
    SAFE_OPS = {ast.Add: operator.add, ast.Sub: operator.sub,
                ast.Mult: operator.mul, ast.Div: operator.truediv}
    try:
        def eval_node(node):
            if isinstance(node, ast.Constant): return node.value
            if isinstance(node, ast.BinOp):
                return SAFE_OPS[type(node.op)](eval_node(node.left), eval_node(node.right))
            raise ValueError("不支持的表达式")
        tree = ast.parse(expression, mode='eval')
        return f"{expression} = {eval_node(tree.body)}"
    except Exception as e:
        return f"计算错误: {e}"

# ========== 3. 并行执行器 ==========
def execute_tools_parallel(tool_calls: list) -> list:
    """并行执行多个工具调用"""
    results = [None] * len(tool_calls)

    with ThreadPoolExecutor(max_workers=5) as executor:
        future_map = {}
        for i, tc in enumerate(tool_calls):
            func = TOOL_REGISTRY.get(tc.name)
            if func:
                future_map[executor.submit(func, **tc.input)] = i
            else:
                results[i] = f"未知工具: {tc.name}"

        for future in as_completed(future_map):
            idx = future_map[future]
            try:
                results[idx] = future.result(timeout=30)
            except Exception as e:
                results[idx] = f"执行失败: {e}"

    return results

# ========== 4. System Prompt ==========
SYSTEM_PROMPT = """你是一个专业的 A 股投资研究助手。

工具使用规则：
1. 当用户问股价/行情 -> 用 get_stock_quote
2. 当用户问财务/估值 -> 用 get_financial_data
3. 当用户问新闻/消息 -> 用 search_news
4. 当用户要比较/对比 -> 用 compare_stocks
5. 当需要数值计算 -> 用 safe_calculate

注意事项：
- 股票代码必须是 6 位纯数字（如 600519）
- 如果用户说的是公司名，先告诉用户代码再查询
- 多只股票的行情查询可以并行调用
- 如果工具返回错误，尝试换一种方式获取信息
- 所有分析建议仅供参考，不构成投资建议
"""

# ========== 5. 主循环 ==========
def run_investment_agent(user_message: str, history: list = None):
    """投研助手主循环"""
    messages = history or []
    messages.append({"role": "user", "content": user_message})

    for turn in range(10):  # 最多 10 轮
        response = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=4096,
            system=SYSTEM_PROMPT,
            tools=TOOLS,
            messages=messages,
        )

        # 没有工具调用，返回最终回答
        if response.stop_reason == "end_turn":
            return response.content[0].text, messages

        # 有工具调用：并行执行
        tool_blocks = [b for b in response.content if b.type == "tool_use"]
        results = execute_tools_parallel(tool_blocks)

        # 更新消息历史
        messages.append({"role": "assistant", "content": response.content})
        tool_results = []
        for block, result in zip(tool_blocks, results):
            tool_results.append({
                "type": "tool_result",
                "tool_use_id": block.id,
                "content": str(result),
            })
        messages.append({"role": "user", "content": tool_results})

    return "对话轮数已达上限", messages

# ========== 6. 使用示例 ==========
if __name__ == "__main__":
    # 单次查询
    answer, _ = run_investment_agent("茅台现在多少钱？")
    print(answer)

    # 多轮对话
    history = []
    answer, history = run_investment_agent("茅台的财务状况怎么样？", history)
    print(answer)
    answer, history = run_investment_agent("和五粮液比呢？", history)
    print(answer)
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
- [ ] 掌握工具设计 Checklist（每项都能自检）
- [ ] 认识 10 个常见工具设计错误并能避免
- [ ] 实现并行工具执行
- [ ] 了解 MCP 协议基本概念
- [ ] 完成 5 个基础工具
- [ ] 完成 6 个投研工具
- [ ] 掌握工具调用调试技巧（选错/参数错误/返回值过大/调用链断裂）
- [ ] 熟悉 FAQ 中的常见困惑和解决方案
- [ ] 完成 10 道练习题并理解参考答案
