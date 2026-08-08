# 阶段 3：Agent 循环与状态管理

> **本阶段是整个课程的核心。** 理解了 Agent Loop，你就理解了 AI Agent 工程的本质。
> 预计时长：4 周 | 每天 3-4 小时

---

## 本阶段概览

### 学习目标
完成本阶段后，你将能够：
1. 从零实现一个完整的 Agent Loop（支持工具调用、流式输出、错误重试）
2. 理解 ReAct、Plan-Execute、Reflexion 三种 Agent 设计模式
3. 设计和实现 Agent 状态管理系统
4. 实现上下文压缩和 Token 预算控制
5. 阅读和理解 pi-agent 的源码实现

### 知识地图

```
Agent 循环与状态管理
├── Agent Loop 设计模式
│   ├── ReAct（推理-行动-观察）
│   ├── Plan-Execute（规划-执行）
│   └── Reflexion（自我纠错）
├── 核心循环实现
│   ├── 消息流转
│   ├── 工具调用编排
│   ├── 流式输出
│   └── 终止条件
├── 状态管理
│   ├── 消息历史
│   ├── 上下文压缩
│   ├── Token 预算
│   └── Human-in-the-Loop
├── 错误处理
│   ├── 重试策略
│   ├── 降级方案
│   └── 超时控制
└── 会话管理
    ├── 持久化
    ├── 分支/fork
    └── 恢复
```

### 每周安排

| 周 | 主题 | 产出 |
|---|------|------|
| 第 7 周 | Agent Loop 设计模式 | 理解 3 种模式，画出流程图 |
| 第 8 周 | 从零实现 Agent Loop | mini-agent 基础版可运行 |
| 第 9 周 | 状态管理与上下文 | mini-agent 完整版（含压缩、Token 控制） |
| 第 10 周 | pi-agent 源码精读 | 源码解读文档 + 架构图 |

---

## 第 1 章：什么是 Agent

### 1.1 从聊天机器人到 Agent

在阶段 1-2，你学到的是：
- 阶段 1：给 LLM 一个 prompt，它返回一个回答（**单轮**）
- 阶段 2：让 LLM 能调用工具（**有手有脚**）

但这些都是**被动的** —— 你问一句，它答一句。

**Agent 的本质是：让 LLM 自主决策、自主行动、自主循环，直到完成目标。**

```
聊天机器人：  用户 → LLM → 回答
工具调用：    用户 → LLM → 工具 → LLM → 回答
Agent：      用户 → [LLM → 工具 → 观察 → LLM → 工具 → 观察 → ...] → 最终回答
                   ↑___________________________________________________|
                              这个循环就是 Agent Loop
```

### 1.2 Agent 的核心要素

一个真正的 Agent 需要 4 个要素：

| 要素 | 说明 | 类比 |
|------|------|------|
| **大脑** | LLM（做决策、推理） | 人的大脑 |
| **工具** | 外部能力（搜索、计算、文件操作） | 人的手和工具 |
| **记忆** | 上下文、历史、长期记忆 | 人的记忆 |
| **循环** | 自主行动直到完成目标 | 人的执行力 |

缺少任何一个，都不是真正的 Agent：
- 没有工具 → 只能聊天
- 没有循环 → 只能回答一次
- 没有记忆 → 每次都从头开始
- 没有 LLM → 只是脚本

### 1.3 Agent Loop 的基本形式

最简单的 Agent Loop 伪代码：

```python
def agent_loop(user_message, tools, model):
    """最简单的 Agent Loop"""
    messages = [{"role": "user", "content": user_message}]

    while True:
        # 1. 让 LLM 思考和决策
        response = call_llm(messages, tools, model)
        messages.append(response)

        # 2. 检查是否需要调用工具
        if not has_tool_calls(response):
            break  # LLM 认为任务完成，退出循环

        # 3. 执行所有工具调用
        for tool_call in get_tool_calls(response):
            result = execute_tool(tool_call)
            messages.append(tool_result_message(tool_call, result))

    # 4. 返回最终回答
    return get_text_content(response)
```

看起来很简单？但魔鬼在细节里。接下来我们会逐步完善这个循环。

---

## 第 2 章：Agent Loop 设计模式

### 2.1 ReAct 模式（推理-行动-观察）

**ReAct**（Reasoning + Acting）是最经典的 Agent 设计模式。

#### 核心思想

每一步都遵循：**思考 → 行动 → 观察**

```
用户：分析一下茅台最近的走势

Agent 第 1 轮：
  思考：用户想分析茅台走势，我需要先获取最近的股价数据
  行动：调用 get_stock_data("600519", days=30)
  观察：获取到了 30 天的 K 线数据...

Agent 第 2 轮：
  思考：有了数据，我需要计算技术指标来分析趋势
  行动：调用 calculate_indicators(data, ["MA", "MACD", "RSI"])
  观察：MA5=1850, MA20=1820, MACD金叉, RSI=55...

Agent 第 3 轮：
  思考：技术指标显示偏多，我再看看资金流向
  行动：call get_money_flow("600519")
  观察：主力净流入 2.3 亿...

Agent 第 4 轮：
  思考：综合以上信息，我可以给出分析结论了
  行动：无（不再需要工具）
  回答：茅台近期走势分析...
```

#### 代码实现

```python
def react_agent(user_message, tools, model):
    """ReAct 模式的 Agent"""
    system_prompt = """你是一个专业的投资分析助手。

你可以使用以下工具来获取数据和分析：
{tool_descriptions}

请按照以下格式工作：
1. 思考（Thought）：分析当前情况，决定下一步
2. 行动（Action）：调用一个工具
3. 观察（Observation）：查看工具返回的结果
4. 重复上述步骤直到获得足够信息
5. 最终回答用户的问题

重要：每次只调用一个工具，观察结果后再决定下一步。"""

    messages = [
        {"role": "system", "content": system_prompt.format(
            tool_descriptions=format_tools(tools)
        )},
        {"role": "user", "content": user_message}
    ]

    while True:
        response = call_llm(messages, tools, model)
        messages.append(response)

        if not has_tool_calls(response):
            break

        # ReAct 模式：每次只执行一个工具
        tool_call = get_tool_calls(response)[0]
        result = execute_tool(tool_call)
        messages.append(tool_result_message(tool_call, result))

    return get_text_content(response)
```

#### ReAct 的优点和缺点

| 优点 | 缺点 |
|------|------|
| 每步都有明确的推理过程 | 可能循环过多（token 浪费） |
| 容易调试（能看到每步思考） | 串行执行，效率低 |
| 适合探索性任务 | 不适合简单任务（杀鸡用牛刀） |

---

### 2.2 Plan-Execute 模式（规划-执行）

#### 核心思想

先制定计划，再逐步执行。分为 Planner 和 Executor 两个角色。

```
用户：帮我写一份茅台的投资研报

Planner：
  计划：
  1. 获取茅台基本面数据（财务报表、估值指标）
  2. 获取技术面数据（K线、技术指标）
  3. 获取资金面数据（主力资金、北向资金）
  4. 获取行业对比数据（与五粮液、泸州老窖对比）
  5. 获取最新新闻和公告
  6. 综合分析，生成研报

Executor：
  执行步骤 1 → 获取数据 → 更新上下文
  执行步骤 2 → 获取数据 → 更新上下文
  ...
  执行步骤 6 → 生成研报
```

#### 代码实现

```python
def plan_execute_agent(user_message, tools, model):
    """Plan-Execute 模式的 Agent"""

    # 第一步：制定计划
    planning_prompt = f"""你是一个任务规划专家。用户的需求是：

{user_message}

请将这个任务分解为具体的执行步骤。每个步骤应该是：
1. 可以通过一次工具调用完成的
2. 有明确的输入和输出
3. 按依赖关系排序

输出格式：
步骤1: [具体描述] → 需要调用的工具
步骤2: [具体描述] → 需要调用的工具
..."""

    plan = call_llm_simple([
        {"role": "user", "content": planning_prompt}
    ], model)

    # 第二步：逐步执行
    results = []
    for step in parse_plan(plan):
        step_prompt = f"""请执行以下步骤：
{step}

之前的执行结果：
{format_results(results)}

可用工具：{format_tools(tools)}"""

        response = call_llm([
            {"role": "user", "content": step_prompt}
        ], tools, model)

        if has_tool_calls(response):
            tool_call = get_tool_calls(response)[0]
            result = execute_tool(tool_call)
            results.append({"step": step, "result": result})

    # 第三步：汇总生成最终回答
    summary_prompt = f"""基于以下执行结果，回答用户的问题：

用户问题：{user_message}

执行结果：
{format_results(results)}"""

    return call_llm_simple([
        {"role": "user", "content": summary_prompt}
    ], model)
```

#### Plan-Execute vs ReAct

| 维度 | ReAct | Plan-Execute |
|------|-------|-------------|
| 思考方式 | 边想边做 | 先想后做 |
| 适合场景 | 探索性、不确定性高的任务 | 目标明确、步骤清晰的任务 |
| 灵活性 | 高（随时调整方向） | 中（计划可能需要修正） |
| 效率 | 低（串行） | 高（可并行执行独立步骤） |
| 复杂度 | 低 | 高（需要 Planner + Executor） |

---

### 2.3 Reflexion 模式（自我纠错）

#### 核心思想

Agent 执行后自我评估，如果发现问题就反思并重试。

```
用户：计算 2024 年 A 股涨幅前 10 的板块

第 1 次尝试：
  行动：获取所有板块数据，按涨跌幅排序
  结果：返回了 10 个板块
  自我评估：数据看起来正确，但只用了年初和年末的价格，没有考虑分红
  反思：应该使用复权价格来计算真实涨幅

第 2 次尝试：
  行动：使用复权价格重新计算
  结果：返回了 10 个板块（排名有变化）
  自我评估：结果更准确了
  输出最终答案
```

#### 代码实现

```python
def reflexion_agent(user_message, tools, model, max_retries=3):
    """Reflexion 模式的 Agent"""

    reflection_history = []

    for attempt in range(max_retries):
        # 执行任务
        if reflection_history:
            prompt = f"""用户问题：{user_message}

之前的尝试和反思：
{format_reflections(reflection_history)}

请基于反思改进你的方法，重新执行任务。"""
        else:
            prompt = user_message

        result = react_agent(prompt, tools, model)

        # 自我评估
        evaluation = call_llm_simple([{
            "role": "user",
            "content": f"""请评估以下回答的质量：

用户问题：{user_message}
回答：{result}

评估标准：
1. 数据是否准确？
2. 分析是否全面？
3. 结论是否合理？
4. 有什么可以改进的？

如果回答质量足够好，回答 "PASS"。
如果需要改进，回答 "FAIL: [具体改进建议]"。"""
        }], model)

        if "PASS" in evaluation:
            return result

        # 记录反思
        reflection_history.append({
            "attempt": attempt + 1,
            "result": result,
            "feedback": evaluation
        })

    # 达到最大重试次数，返回最后一次结果
    return result
```

---

### 2.4 三种模式对比

| 维度 | ReAct | Plan-Execute | Reflexion |
|------|-------|-------------|-----------|
| 核心思想 | 边想边做 | 先想后做 | 做完反思 |
| 复杂度 | 低 | 中 | 高 |
| Token 消耗 | 中 | 低→高 | 高（多次重试） |
| 适合场景 | 通用 | 结构化任务 | 需要高准确度的任务 |
| 实现难度 | ★★☆ | ★★★ | ★★★ |
| 生产常用 | ✅ 最常用 | ✅ 常用 | ⚠️ 特定场景 |

**实际生产中，ReAct 是最常用的模式**，因为它简单、可靠、易于调试。Plan-Execute 和 Reflexion 通常作为 ReAct 的补充。

---

## 第 3 章：从零实现 Agent Loop

> 本章是动手环节。我们将从最简单的版本开始，逐步添加功能，最终实现一个完整的 Agent。

### 3.1 最小可用 Agent（50 行）

```python
"""
mini_agent v0.1 — 最简单的 Agent Loop
功能：LLM + 工具调用，循环直到完成
"""
import json
import anthropic

# ============================================================
# 配置
# ============================================================
client = anthropic.Anthropic()  # 从环境变量读取 API Key
MODEL = "claude-sonnet-4-20250514"

# ============================================================
# 工具定义
# ============================================================
TOOLS = [
    {
        "name": "calculate",
        "description": "执行数学计算。输入一个数学表达式，返回计算结果。",
        "input_schema": {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "数学表达式，如 '2 + 3 * 4'"
                }
            },
            "required": ["expression"]
        }
    },
    {
        "name": "get_current_time",
        "description": "获取当前时间",
        "input_schema": {
            "type": "object",
            "properties": {},
            "required": []
        }
    }
]

# ============================================================
# 工具实现
# ============================================================
def execute_tool(name: str, input_data: dict) -> str:
    """执行工具调用，返回结果字符串"""
    if name == "calculate":
        expression = input_data["expression"]
        try:
            # 安全的数学计算（只允许数字和运算符）
            allowed_chars = set("0123456789+-*/.() ")
            if not all(c in allowed_chars for c in expression):
                return "错误：表达式包含不允许的字符"
            result = eval(expression)  # 注意：生产环境要用安全的解析器
            return f"计算结果：{expression} = {result}"
        except Exception as e:
            return f"计算错误：{e}"

    elif name == "get_current_time":
        from datetime import datetime
        return f"当前时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"

    else:
        return f"未知工具：{name}"

# ============================================================
# Agent Loop
# ============================================================
def agent_loop(user_message: str) -> str:
    """最简单的 Agent Loop"""
    messages = [{"role": "user", "content": user_message}]

    while True:
        # 1. 调用 LLM
        response = client.messages.create(
            model=MODEL,
            max_tokens=4096,
            tools=TOOLS,
            messages=messages,
        )

        # 2. 将响应加入消息历史
        messages.append({"role": "assistant", "content": response.content})

        # 3. 检查是否有工具调用
        tool_calls = [block for block in response.content
                      if block.type == "tool_use"]

        if not tool_calls:
            # 没有工具调用，任务完成
            text_blocks = [block for block in response.content
                          if block.type == "text"]
            return "\n".join(block.text for block in text_blocks)

        # 4. 执行所有工具调用
        tool_results = []
        for tool_call in tool_calls:
            result = execute_tool(tool_call.name, tool_call.input)
            print(f"  🔧 {tool_call.name}({tool_call.input}) → {result}")
            tool_results.append({
                "type": "tool_result",
                "tool_use_id": tool_call.id,
                "content": result,
            })

        # 5. 将工具结果加入消息历史
        messages.append({"role": "user", "content": tool_results})

# ============================================================
# 运行
# ============================================================
if __name__ == "__main__":
    print("🤖 Mini Agent v0.1")
    print("输入 'quit' 退出\n")

    while True:
        user_input = input("你: ")
        if user_input.lower() == "quit":
            break
        response = agent_loop(user_input)
        print(f"\n🤖: {response}\n")
```

**运行这个代码，你就拥有了一个能自主调用工具的 Agent！**

试试这些输入：
- "计算 123 * 456 + 789"
- "现在几点了？"
- "计算一下 (100 * 1.05 的 10 次方) 再告诉我现在时间"

### 3.2 添加流式输出

```python
"""
mini_agent v0.2 — 添加流式输出
改进：LLM 响应实时显示，不再等待完整响应
"""
import json
import anthropic

client = anthropic.Anthropic()
MODEL = "claude-sonnet-4-20250514"

# ... 工具定义同 v0.1 ...

def agent_loop_streaming(user_message: str) -> str:
    """带流式输出的 Agent Loop"""
    messages = [{"role": "user", "content": user_message}]
    full_text = ""

    while True:
        # 流式调用
        current_tool_calls = []
        current_text = ""

        with client.messages.stream(
            model=MODEL,
            max_tokens=4096,
            tools=TOOLS,
            messages=messages,
        ) as stream:
            for event in stream:
                if event.type == "content_block_start":
                    if event.content_block.type == "text":
                        pass  # 文本块开始
                    elif event.content_block.type == "tool_use":
                        current_tool_calls.append({
                            "id": event.content_block.id,
                            "name": event.content_block.name,
                            "input_json": "",
                        })

                elif event.type == "content_block_delta":
                    if event.delta.type == "text_delta":
                        print(event.delta.text, end="", flush=True)
                        current_text += event.delta.text
                    elif event.delta.type == "input_json_delta":
                        current_tool_calls[-1]["input_json"] += event.delta.partial_json

                elif event.type == "content_block_stop":
                    pass

            # 获取完整响应
            response = stream.get_final_message()

        # 将响应加入历史
        messages.append({"role": "assistant", "content": response.content})

        # 检查工具调用
        tool_calls = [block for block in response.content
                      if block.type == "tool_use"]

        if not tool_calls:
            print()  # 换行
            return current_text

        # 执行工具
        print()  # 换行
        tool_results = []
        for tool_call in tool_calls:
            result = execute_tool(tool_call.name, tool_call.input)
            print(f"  🔧 {tool_call.name}({tool_call.input})")
            print(f"  📋 {result}")
            tool_results.append({
                "type": "tool_result",
                "tool_use_id": tool_call.id,
                "content": result,
            })

        messages.append({"role": "user", "content": tool_results})
```

### 3.3 添加系统提示

```python
"""
mini_agent v0.3 — 添加系统提示
改进：Agent 有明确的角色和行为规范
"""

def create_system_prompt(tools: list) -> str:
    """创建系统提示"""
    tool_descriptions = []
    for tool in tools:
        desc = f"- {tool['name']}: {tool['description']}"
        tool_descriptions.append(desc)

    return f"""你是一个智能助手，可以使用工具来帮助用户完成任务。

可用工具：
{chr(10).join(tool_descriptions)}

工作原则：
1. 先理解用户的需求
2. 如果需要外部数据或计算，使用工具
3. 工具调用失败时，尝试换个方法
4. 最终给出清晰、有条理的回答
5. 如果不确定，诚实告知用户"""

def agent_loop_v3(user_message: str, system_prompt: str = None) -> str:
    """v0.3: 带系统提示的 Agent Loop"""
    messages = []

    if system_prompt:
        # Claude 的系统提示通过 system 参数传入，不放在 messages 里
        pass

    messages.append({"role": "user", "content": user_message})

    while True:
        response = client.messages.create(
            model=MODEL,
            max_tokens=4096,
            system=system_prompt or create_system_prompt(TOOLS),
            tools=TOOLS,
            messages=messages,
        )

        messages.append({"role": "assistant", "content": response.content})

        tool_calls = [block for block in response.content
                      if block.type == "tool_use"]

        if not tool_calls:
            text_blocks = [block for block in response.content
                          if block.type == "text"]
            return "\n".join(block.text for block in text_blocks)

        tool_results = []
        for tc in tool_calls:
            result = execute_tool(tc.name, tc.input)
            print(f"  🔧 {tc.name} → {result[:100]}...")
            tool_results.append({
                "type": "tool_result",
                "tool_use_id": tc.id,
                "content": result,
            })

        messages.append({"role": "user", "content": tool_results})
```

### 3.4 添加错误处理和重试

```python
"""
mini_agent v0.4 — 添加错误处理
改进：工具执行失败不会崩溃，LLM 调用失败会重试
"""
import time

def execute_tool_safe(name: str, input_data: dict) -> str:
    """安全的工具执行，捕获所有异常"""
    try:
        return execute_tool(name, input_data)
    except Exception as e:
        return f"工具执行失败: {type(e).__name__}: {e}"

def call_llm_with_retry(messages, tools, system, model, max_retries=3):
    """带重试的 LLM 调用"""
    for attempt in range(max_retries):
        try:
            response = client.messages.create(
                model=model,
                max_tokens=4096,
                system=system,
                tools=tools,
                messages=messages,
            )

            # 检查是否被截断（stop_reason == "length"）
            if response.stop_reason == "length":
                print("  ⚠️ 响应被截断，尝试减少上下文...")
                # 可以在这里实现上下文压缩

            return response

        except anthropic.RateLimitError:
            wait_time = 2 ** attempt  # 指数退避：1s, 2s, 4s
            print(f"  ⏳ 速率限制，等待 {wait_time}s...")
            time.sleep(wait_time)

        except anthropic.APIError as e:
            if attempt < max_retries - 1:
                print(f"  ⚠️ API 错误: {e}，重试...")
                time.sleep(1)
            else:
                raise

    raise Exception("LLM 调用失败，已达最大重试次数")

def agent_loop_v4(user_message: str, system_prompt: str = None) -> str:
    """v0.4: 带错误处理和重试的 Agent Loop"""
    messages = [{"role": "user", "content": user_message}]
    system = system_prompt or create_system_prompt(TOOLS)
    max_iterations = 10  # 防止无限循环
    iteration = 0

    while iteration < max_iterations:
        iteration += 1

        try:
            response = call_llm_with_retry(messages, TOOLS, system, MODEL)
        except Exception as e:
            return f"抱歉，遇到了错误: {e}"

        messages.append({"role": "assistant", "content": response.content})

        tool_calls = [block for block in response.content
                      if block.type == "tool_use"]

        if not tool_calls:
            text_blocks = [block for block in response.content
                          if block.type == "text"]
            return "\n".join(block.text for block in text_blocks)

        # 执行工具（安全版本）
        tool_results = []
        for tc in tool_calls:
            result = execute_tool_safe(tc.name, tc.input)
            print(f"  🔧 [{iteration}] {tc.name} → {result[:100]}...")
            tool_results.append({
                "type": "tool_result",
                "tool_use_id": tc.id,
                "content": result,
            })

        messages.append({"role": "user", "content": tool_results})

    return "达到最大迭代次数，任务可能未完成。"
```

### 3.5 添加并行工具执行

```python
"""
mini_agent v0.5 — 并行工具执行
改进：多个独立的工具调用可以并行执行
"""
import asyncio
from concurrent.futures import ThreadPoolExecutor

# 创建线程池
executor = ThreadPoolExecutor(max_workers=5)

def execute_tools_parallel(tool_calls: list) -> list:
    """并行执行多个工具调用"""
    futures = []
    for tc in tool_calls:
        future = executor.submit(execute_tool_safe, tc.name, tc.input)
        futures.append((tc, future))

    # 按原始顺序收集结果（不是完成顺序）
    results = []
    for tc, future in futures:
        result = future.result(timeout=30)  # 30 秒超时
        results.append({
            "type": "tool_result",
            "tool_use_id": tc.id,
            "content": result,
        })

    return results

def agent_loop_v5(user_message: str, system_prompt: str = None) -> str:
    """v0.5: 支持并行工具执行"""
    messages = [{"role": "user", "content": user_message}]
    system = system_prompt or create_system_prompt(TOOLS)
    max_iterations = 10

    for iteration in range(max_iterations):
        response = call_llm_with_retry(messages, TOOLS, system, MODEL)
        messages.append({"role": "assistant", "content": response.content})

        tool_calls = [block for block in response.content
                      if block.type == "tool_use"]

        if not tool_calls:
            text_blocks = [block for block in response.content
                          if block.type == "text"]
            return "\n".join(block.text for block in text_blocks)

        # 并行执行所有工具
        print(f"  ⚡ 并行执行 {len(tool_calls)} 个工具...")
        tool_results = execute_tools_parallel(tool_calls)

        for tc, result_msg in zip(tool_calls, tool_results):
            print(f"  🔧 {tc.name} → {result_msg['content'][:100]}...")

        messages.append({"role": "user", "content": tool_results})

    return "达到最大迭代次数。"
```

---

## 第 4 章：状态管理

### 4.1 消息历史管理

随着对话变长，消息历史会越来越大，最终超过 Context Window。需要管理策略。

```python
class MessageHistory:
    """消息历史管理器"""

    def __init__(self, max_tokens: int = 100000):
        self.messages = []
        self.max_tokens = max_tokens

    def add(self, message: dict):
        """添加消息"""
        self.messages.append(message)

    def get_messages(self) -> list:
        """获取消息列表（可能经过压缩）"""
        total_tokens = self._estimate_tokens()

        if total_tokens <= self.max_tokens:
            return self.messages.copy()

        # 需要压缩：保留 system + 最近 N 条
        return self._compress()

    def _estimate_tokens(self) -> int:
        """粗略估算 token 数（中文约 1.5 字/token）"""
        total_chars = 0
        for msg in self.messages:
            if isinstance(msg.get("content"), str):
                total_chars += len(msg["content"])
            elif isinstance(msg.get("content"), list):
                for block in msg["content"]:
                    if isinstance(block, dict) and "text" in block:
                        total_chars += len(block["text"])
        return int(total_chars / 1.5)  # 粗略估算

    def _compress(self) -> list:
        """压缩消息历史"""
        # 策略：保留最近的消息，丢弃中间的
        # 更好的策略：用 LLM 摘要中间的消息
        recent_count = 10  # 保留最近 10 条
        if len(self.messages) <= recent_count:
            return self.messages.copy()

        # 保留最近的消息
        recent = self.messages[-recent_count:]

        # 创建摘要消息替代丢弃的消息
        summary = self._summarize_dropped(self.messages[:-recent_count])

        return [summary] + recent

    def _summarize_dropped(self, dropped_messages: list) -> dict:
        """用 LLM 摘要被丢弃的消息"""
        # 简化版本：直接用文字说明
        return {
            "role": "user",
            "content": f"[系统提示：以下是之前 {len(dropped_messages)} 条消息的摘要，"
                      f"用于节省上下文空间。关键信息已保留。]"
        }
```

### 4.2 上下文压缩

更智能的压缩方式是用 LLM 来生成摘要：

```python
def compress_with_llm(messages: list, model: str) -> dict:
    """用 LLM 压缩消息历史"""
    # 提取要压缩的消息文本
    texts = []
    for msg in messages:
        if isinstance(msg.get("content"), str):
            texts.append(f"[{msg['role']}]: {msg['content']}")
        elif isinstance(msg.get("content"), list):
            for block in msg["content"]:
                if isinstance(block, dict) and "text" in block:
                    texts.append(f"[{msg['role']}]: {block['text']}")

    content = "\n".join(texts)

    summary = client.messages.create(
        model=model,
        max_tokens=1000,
        messages=[{
            "role": "user",
            "content": f"""请将以下对话历史压缩为简洁的摘要，
保留所有关键信息（数据、结论、决策），去掉重复和冗余：

{content}

输出格式：
## 对话摘要
- [关键信息 1]
- [关键信息 2]
...

## 已获取的数据
- [数据项 1]
- [数据项 2]

## 待完成的任务
- [如果有未完成的任务]"""
        }]
    )

    return {
        "role": "user",
        "content": f"[对话历史摘要]\n{summary.content[0].text}"
    }
```

### 4.3 Token 预算控制

```python
class TokenBudget:
    """Token 预算管理器"""

    def __init__(self, total_budget: int = 200000):
        self.total_budget = total_budget
        self.used = 0

    def allocate(self, component: str, tokens: int) -> bool:
        """分配 token 预算，返回是否成功"""
        if self.used + tokens > self.total_budget:
            return False
        self.used += tokens
        return True

    def remaining(self) -> int:
        """剩余预算"""
        return self.total_budget - self.used

    def allocate_for_messages(self, messages: list) -> list:
        """根据预算裁剪消息"""
        budget = self.remaining()
        # 保留最新的消息，直到预算用完
        result = []
        for msg in reversed(messages):
            msg_tokens = estimate_tokens(msg)
            if budget - msg_tokens > 0:
                result.insert(0, msg)
                budget -= msg_tokens
            else:
                break
        return result
```

### 4.4 Human-in-the-Loop

在关键操作前等待用户确认：

```python
class HumanApproval:
    """Human-in-the-Loop 审批"""

    DANGEROUS_TOOLS = {"write_file", "execute_sql", "send_email", "delete_data"}

    @staticmethod
    def should_approve(tool_name: str, tool_input: dict) -> bool:
        """判断是否需要人工审批"""
        return tool_name in HumanApproval.DANGEROUS_TOOLS

    @staticmethod
    def request_approval(tool_name: str, tool_input: dict) -> bool:
        """请求人工审批"""
        print(f"\n⚠️  需要审批:")
        print(f"  工具: {tool_name}")
        print(f"  参数: {json.dumps(tool_input, ensure_ascii=False, indent=2)}")
        response = input("  允许执行？(y/n): ").strip().lower()
        return response == "y"
```

---

## 第 5 章：完整 Agent 实现

将所有功能组合起来，实现 mini_agent v1.0：

```python
"""
mini_agent v1.0 — 完整的 Agent 实现
功能：
- ReAct 模式的 Agent Loop
- 流式输出
- 并行工具执行
- 错误处理和重试
- 消息历史管理
- Token 预算控制
- Human-in-the-Loop
"""
import json
import time
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor
import anthropic


class MiniAgent:
    """完整的 Agent 实现"""

    def __init__(
        self,
        tools: list,
        system_prompt: str = None,
        model: str = "claude-sonnet-4-20250514",
        max_iterations: int = 15,
        max_tokens: int = 4096,
        token_budget: int = 200000,
        enable_human_approval: bool = False,
    ):
        self.client = anthropic.Anthropic()
        self.tools = tools
        self.system_prompt = system_prompt
        self.model = model
        self.max_iterations = max_iterations
        self.max_tokens = max_tokens
        self.token_budget = TokenBudget(token_budget)
        self.enable_human_approval = enable_human_approval
        self.executor = ThreadPoolExecutor(max_workers=5)

        # 工具注册表
        self.tool_registry = {}

    def register_tool(self, name: str, func):
        """注册工具实现"""
        self.tool_registry[name] = func

    def run(self, user_message: str, messages: list = None) -> str:
        """运行 Agent"""
        if messages is None:
            messages = []

        messages.append({"role": "user", "content": user_message})

        for iteration in range(self.max_iterations):
            # Token 预算检查
            if self.token_budget.remaining() < 1000:
                return "Token 预算不足，请开始新对话。"

            # 调用 LLM
            try:
                response = self._call_llm(messages)
            except Exception as e:
                return f"LLM 调用失败: {e}"

            messages.append({"role": "assistant", "content": response.content})

            # 提取工具调用
            tool_calls = [b for b in response.content if b.type == "tool_use"]

            if not tool_calls:
                # 任务完成
                text = "\n".join(b.text for b in response.content if b.type == "text")
                return text

            # 执行工具
            tool_results = self._execute_tools(tool_calls, iteration + 1)
            messages.append({"role": "user", "content": tool_results})

        return f"达到最大迭代次数 ({self.max_iterations})，任务可能未完成。"

    def _call_llm(self, messages: list):
        """调用 LLM（带重试）"""
        for attempt in range(3):
            try:
                return self.client.messages.create(
                    model=self.model,
                    max_tokens=self.max_tokens,
                    system=self.system_prompt,
                    tools=self.tools,
                    messages=self.token_budget.allocate_for_messages(messages),
                )
            except anthropic.RateLimitError:
                time.sleep(2 ** attempt)
            except anthropic.APIError as e:
                if attempt == 2:
                    raise
                time.sleep(1)

    def _execute_tools(self, tool_calls: list, iteration: int) -> list:
        """执行工具调用"""
        # 检查是否需要人工审批
        if self.enable_human_approval:
            for tc in tool_calls:
                if HumanApproval.should_approve(tc.name, tc.input):
                    if not HumanApproval.request_approval(tc.name, tc.input):
                        return [{
                            "type": "tool_result",
                            "tool_use_id": tc.id,
                            "content": "用户拒绝了此操作。",
                            "is_error": True,
                        } for tc in tool_calls]

        # 并行执行
        futures = []
        for tc in tool_calls:
            future = self.executor.submit(self._execute_single_tool, tc)
            futures.append((tc, future))

        results = []
        for tc, future in futures:
            try:
                result = future.result(timeout=30)
                print(f"  🔧 [{iteration}] {tc.name} → {result[:80]}...")
            except Exception as e:
                result = f"工具执行超时或失败: {e}"
                print(f"  ❌ [{iteration}] {tc.name} → {result}")

            results.append({
                "type": "tool_result",
                "tool_use_id": tc.id,
                "content": result,
            })

        return results

    def _execute_single_tool(self, tool_call) -> str:
        """执行单个工具"""
        name = tool_call.name
        if name not in self.tool_registry:
            return f"未知工具: {name}"
        try:
            return self.tool_registry[name](**tool_call.input)
        except Exception as e:
            return f"工具执行失败: {e}"


# ============================================================
# 使用示例
# ============================================================
if __name__ == "__main__":
    agent = MiniAgent(
        tools=TOOLS,
        system_prompt=create_system_prompt(TOOLS),
    )

    # 注册工具
    agent.register_tool("calculate", lambda expression: str(eval(expression)))
    agent.register_tool("get_current_time", lambda: datetime.now().isoformat())

    # 运行
    print("🤖 Mini Agent v1.0")
    print("输入 'quit' 退出\n")
    while True:
        user_input = input("你: ")
        if user_input.lower() == "quit":
            break
        result = agent.run(user_input)
        print(f"\n🤖: {result}\n")
```

---

## 第 6 章：pi-agent 源码精读

> 本章引导你阅读 pi-agent 的 Agent Loop 实现，理解生产级 Agent 是怎么写的。

### 6.1 阅读清单

按以下顺序阅读 pi-agent 源码：

```
1. packages/agent/src/types.ts          → 类型定义（先了解数据结构）
2. packages/agent/src/agent-loop.ts     → Agent Loop 核心（最重要）
3. packages/agent/src/agent.ts          → Agent 类（有状态封装）
4. packages/agent/src/harness/          → Harness 系统（会话感知）
5. packages/agent/src/harness/types.ts  → 抽象接口（FileSystem/Shell）
```

### 6.2 关键代码解读

#### agent-loop.ts 的双层循环

pi-agent 的 Agent Loop 是一个**双层循环**：

```
外层循环 (outer loop)
├── 处理 follow-up 消息队列
│
└── 内层循环 (inner loop)
    ├── 注入 steering 消息
    ├── streamAssistantResponse() → 调 LLM
    ├── 提取 toolCall
    ├── executeToolCalls() → 执行工具
    ├── 追加工具结果到 context
    ├── prepareNextTurn()
    ├── shouldStopAfterTurn() → 早停判断
    └── getSteeringMessages() → 中途注入
```

**为什么是双层？**
- 内层循环处理正常的工具调用链（一次对话内的多轮工具调用）
- 外层循环处理 follow-up 消息（对话结束后的新输入）

这和我们的 mini_agent 的单层循环有什么区别？
- 我们的：一个 while 循环搞定一切
- pi-agent：分离关注点，内层处理工具循环，外层处理消息队列

#### 工具执行三阶段

```typescript
// pi-agent 的工具执行分为三个阶段

// 阶段 1: 准备
prepareToolCall(tool, args, beforeToolCall hook)
  → 查找工具
  → 验证参数（TypeBox schema）
  → 调用 beforeToolCall 钩子（可以阻断执行）

// 阶段 2: 执行
executePreparedToolCall(tool, args, updateCallback)
  → 调用 tool.execute()
  → 通过 updateCallback 流式更新

// 阶段 3: 完成
finalizeExecutedToolCall(result, afterToolCall hook)
  → 调用 afterToolCall 钩子
  → 可以覆盖内容、标记错误、触发终止
```

**为什么分三阶段？**
- beforeToolCall 可以做权限检查、参数修正
- afterToolCall 可以做结果过滤、错误处理
- 每个阶段都可以被扩展系统拦截

#### AgentHarness 的 Session 管理

```typescript
// pi-agent 的 Session 是树结构
// 每次对话可以 fork 出分支

interface Session {
  header: SessionHeader        // 元数据
  entries: SessionEntry[]      // 消息历史（树节点）
}

type SessionEntry =
  | SessionMessageEntry        // 普通消息
  | CompactionEntry            // 压缩摘要
  | BranchSummaryEntry         // 分支摘要
  | CustomEntry                // 扩展自定义
  | ModelChangeEntry           // 模型切换记录
  | ThinkingLevelChangeEntry   // 思考级别变更
```

### 6.3 对比：mini_agent vs pi-agent

| 特性 | 我们的 mini_agent | pi-agent |
|------|-----------------|----------|
| 循环结构 | 单层 while | 双层（内+外） |
| 工具执行 | 直接调用 | 三阶段（prepare→execute→finalize） |
| 错误处理 | try/except | Result<T,E> 类型安全 |
| 流式输出 | 简单 stream | 事件驱动（AgentEvent） |
| 状态管理 | 简单 messages 列表 | MutableAgentState + 事件订阅 |
| 会话持久化 | 无 | JSONL 树结构 |
| 扩展系统 | 无 | 30+ 事件类型的扩展 API |

**关键启发：pi-agent 的每个设计决策都有明确的原因。** 阅读源码时，不要只看代码，要问"为什么这么设计"。

---

## 第 7 章：会话管理

### 7.1 会话持久化

```python
import json
from pathlib import Path
from datetime import datetime

class Session:
    """Agent 会话管理"""

    def __init__(self, session_dir: str = ".sessions"):
        self.session_dir = Path(session_dir)
        self.session_dir.mkdir(exist_ok=True)
        self.session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.session_file = self.session_dir / f"{self.session_id}.jsonl"
        self.entries = []

    def add_message(self, role: str, content):
        """添加消息到会话"""
        entry = {
            "type": "message",
            "role": role,
            "content": content,
            "timestamp": datetime.now().isoformat(),
        }
        self.entries.append(entry)
        self._persist(entry)

    def add_tool_call(self, name: str, input_data: dict, result: str):
        """记录工具调用"""
        entry = {
            "type": "tool_call",
            "name": name,
            "input": input_data,
            "result": result,
            "timestamp": datetime.now().isoformat(),
        }
        self.entries.append(entry)
        self._persist(entry)

    def add_compaction(self, summary: str):
        """记录压缩摘要"""
        entry = {
            "type": "compaction",
            "summary": summary,
            "timestamp": datetime.now().isoformat(),
        }
        self.entries.append(entry)
        self._persist(entry)

    def _persist(self, entry: dict):
        """持久化到 JSONL 文件"""
        with open(self.session_file, "a") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    @classmethod
    def load(cls, session_file: str) -> "Session":
        """从文件加载会话"""
        session = cls.__new__(cls)
        session.session_file = Path(session_file)
        session.entries = []
        with open(session_file) as f:
            for line in f:
                if line.strip():
                    session.entries.append(json.loads(line))
        return session

    def get_messages(self) -> list:
        """将会话条目转换为 LLM 消息格式"""
        messages = []
        for entry in self.entries:
            if entry["type"] == "message":
                messages.append({"role": entry["role"], "content": entry["content"]})
            elif entry["type"] == "compaction":
                messages.append({
                    "role": "user",
                    "content": f"[历史摘要]\n{entry['summary']}"
                })
        return messages
```

### 7.2 会话分支

```python
class BranchableSession(Session):
    """支持分支的会话"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.branches = {}

    def create_branch(self, branch_name: str) -> "BranchableSession":
        """从当前位置创建分支"""
        branch = BranchableSession.__new__(BranchableSession)
        branch.session_dir = self.session_dir
        branch.session_id = f"{self.session_id}_{branch_name}"
        branch.session_file = self.session_dir / f"{branch.session_id}.jsonl"
        branch.entries = self.entries.copy()  # 复制当前历史
        branch.branches = {}

        # 记录分支点
        branch_entry = {
            "type": "branch",
            "from": self.session_id,
            "branch_name": branch_name,
            "at_entry": len(self.entries),
            "timestamp": datetime.now().isoformat(),
        }
        branch._persist(branch_entry)

        self.branches[branch_name] = branch
        return branch

    def list_branches(self) -> list:
        """列出所有分支"""
        return list(self.branches.keys())
```

---

## 第 8 章：阶段项目指引

### 项目 1：mini-agent

**目标**：实现一个完整的 Agent，能自主完成多步任务。

**功能要求**：
- [ ] 基本 Agent Loop（prompt → LLM → tool → result → next turn）
- [ ] 至少 5 个工具（搜索、计算、文件、时间、天气）
- [ ] 流式输出
- [ ] 错误处理和重试
- [ ] 最大迭代次数限制
- [ ] 对话历史管理
- [ ] 交互式 CLI 界面

**扩展挑战**：
- [ ] 并行工具执行
- [ ] 上下文压缩
- [ ] 会话持久化（JSONL）
- [ ] Human-in-the-Loop（危险操作前确认）

### 项目 2：pi-agent 源码精读

**目标**：深入理解 pi-agent 的架构设计。

**产出**：
- [ ] 架构图（手画或 ASCII）
- [ ] Agent Loop 流程图（对照双层循环）
- [ ] 工具系统流程图（三阶段）
- [ ] 关键设计决策记录（至少 10 个"为什么"）
- [ ] 与 mini_agent 的对比文档

---

## 阶段总结

### 核心概念

| 概念 | 一句话解释 |
|------|-----------|
| Agent Loop | LLM 自主循环调用工具直到完成目标 |
| ReAct | 思考→行动→观察，每步推理 |
| Plan-Execute | 先规划再执行，适合结构化任务 |
| Reflexion | 执行后自我评估，失败则反思重试 |
| 上下文压缩 | 用摘要替代完整历史，节省 token |
| Token 预算 | 控制每次对话的 token 消耗 |
| Human-in-the-Loop | 关键操作前等人确认 |
| 会话持久化 | 保存对话历史，支持恢复 |
| 会话分支 | 从任意点分叉，探索不同路径 |

### Checklist

完成本阶段时，你应该能够：
- [ ] 从零写出一个 Agent Loop
- [ ] 解释 ReAct / Plan-Execute / Reflexion 的区别
- [ ] 实现工具的并行执行
- [ ] 实现消息历史管理和压缩
- [ ] 实现错误处理和重试
- [ ] 阅读 pi-agent 的 agent-loop.ts 并理解其设计
- [ ] 画出 pi-agent 的架构图

**准备好了？进入 [阶段 4：RAG 与记忆系统](../04-RAG与记忆系统/README.md)**
