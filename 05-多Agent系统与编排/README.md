# 阶段 5：多 Agent 系统与编排

> 一个 Agent 不够用？让多个 Agent 协作完成复杂任务。
> 预计时长：3 周 | 每天 3-4 小时

---

## 本阶段概览

### 学习目标
1. 理解 5 种多 Agent 架构模式
2. 从零实现多 Agent 框架
3. 掌握 LangGraph 核心概念和使用
4. 用 LangGraph 实现投研分析流水线
5. 了解 CrewAI / AutoGen 对比

---

## 第 1 章：为什么需要多 Agent

### 单 Agent 的局限

当任务变复杂时，单 Agent 会遇到问题：
- **System Prompt 膨胀**：角色太多，指令矛盾
- **工具过多**：10+ 工具时 LLM 容易选错
- **专业性不足**：一个 Agent 难以同时精通技术分析和情绪分析
- **效率低下**：串行执行独立子任务

### 多 Agent 的优势

```
分工：数据采集 Agent 专注获取数据
      分析 Agent 专注分析
      决策 Agent 专注综合判断

专业化：每个 Agent 有自己的 system prompt 和工具集

并行：3 个分析 Agent 可以同时工作

鲁棒性：一个 Agent 失败不影响其他
```

---

## 第 2 章：5 种架构模式

### 模式 1：顺序流水线（A → B → C）

```python
def sequential_pipeline(input_data):
    """顺序流水线：前一个的输出是后一个的输入"""
    result_a = agent_a(input_data)       # 数据采集
    result_b = agent_b(result_a)         # 数据分析
    result_c = agent_c(result_b)         # 生成报告
    return result_c

# 适用：有明确先后依赖的任务
# 示例：采集数据 → 分析 → 生成报告
```

### 模式 2：并行扇出（A + B + C → 汇总）

```python
import asyncio

async def parallel_pipeline(input_data):
    """并行扇出：同时执行，汇总结果"""
    results = await asyncio.gather(
        agent_a(input_data),   # 技术分析
        agent_b(input_data),   # 基本面分析
        agent_c(input_data),   # 情绪分析
    )
    summary = await agent_summary(results)  # 汇总
    return summary

# 适用：独立子任务可以并行
# 示例：3 个分析维度同时进行
```

### 模式 3：层级结构（Manager → Workers）

```python
def hierarchical_pipeline(task):
    """层级结构：Manager 分配任务给 Workers"""
    plan = manager_agent(task)  # 制定计划
    results = []
    for subtask in plan:
        worker = select_worker(subtask)  # 选择合适的 Worker
        result = worker(subtask)
        results.append(result)
    final = manager_agent(results)  # 汇总
    return final

# 适用：复杂任务需要动态分配
# 示例：项目经理分配任务给不同专家
```

### 模式 4：竞争模式（多选一）

```python
def competitive_pipeline(input_data):
    """竞争模式：多个 Agent 竞答，选最优"""
    candidates = await asyncio.gather(
        agent_a(input_data),  # 方案 A
        agent_b(input_data),  # 方案 B
        agent_c(input_data),  # 方案 C
    )
    best = judge_agent(candidates)  # 评判
    return best

# 适用：需要多角度思考的创意任务
# 示例：多个分析师给出不同观点，选最有说服力的
```

### 模式 5：对话模式（两个 Agent 协作）

```python
def dialogue_pipeline(topic, rounds=3):
    """对话模式：两个 Agent 讨论/辩论"""
    messages = [{"role": "topic", "content": topic}]
    for _ in range(rounds):
        response_a = agent_a(messages)  # Agent A 发言
        messages.append(response_a)
        response_b = agent_b(messages)  # Agent B 回应
        messages.append(response_b)
    conclusion = judge_agent(messages)  # 总结
    return conclusion

# 适用：需要深度讨论的任务
# 示例：看多分析师 vs 看空分析师辩论
```

---

## 第 3 章：从零实现多 Agent 框架

```python
"""
mini-multi-agent — 200 行的多 Agent 框架
"""
import json
from dataclasses import dataclass, field
from typing import Callable

@dataclass
class AgentConfig:
    """Agent 配置"""
    name: str
    system_prompt: str
    model: str = "claude-sonnet-4-20250514"
    tools: list = field(default_factory=list)
    max_turns: int = 5

@dataclass
class Message:
    """消息"""
    sender: str
    content: str
    metadata: dict = field(default_factory=dict)

class MessageBus:
    """消息总线"""

    def __init__(self):
        self.messages: list[Message] = []
        self.subscribers: dict[str, Callable] = {}

    def publish(self, message: Message):
        """发布消息"""
        self.messages.append(message)
        # 通知订阅者
        for name, handler in self.subscribers.items():
            if name != message.sender:
                handler(message)

    def subscribe(self, name: str, handler: Callable):
        """订阅消息"""
        self.subscribers[name] = handler

    def get_history(self, limit: int = 50) -> list[Message]:
        """获取消息历史"""
        return self.messages[-limit:]

class MultiAgent:
    """多 Agent 系统"""

    def __init__(self):
        self.agents: dict[str, AgentConfig] = {}
        self.bus = MessageBus()

    def register(self, config: AgentConfig):
        """注册 Agent"""
        self.agents[config.name] = config

    def run_sequential(self, task: str, agent_names: list[str]) -> str:
        """顺序执行"""
        result = task
        for name in agent_names:
            agent = self.agents[name]
            result = self._run_agent(agent, result)
            self.bus.publish(Message(name, result))
        return result

    def run_parallel(self, task: str, agent_names: list[str]) -> list[str]:
        """并行执行"""
        import asyncio
        agents = [self.agents[name] for name in agent_names]
        # 简化版：顺序执行（实际应用 asyncio.gather）
        results = []
        for agent in agents:
            result = self._run_agent(agent, task)
            results.append(result)
            self.bus.publish(Message(agent.name, result))
        return results

    def run_hierarchical(self, task: str, manager_name: str, worker_names: list[str]) -> str:
        """层级执行"""
        manager = self.agents[manager_name]
        # Manager 制定计划
        plan_prompt = f"任务：{task}\n请制定执行计划，分配给以下专家：{worker_names}"
        plan = self._run_agent(manager, plan_prompt)

        # Workers 执行
        results = []
        for worker_name in worker_names:
            worker = self.agents[worker_name]
            result = self._run_agent(worker, f"任务：{task}\n参考计划：{plan}")
            results.append(f"[{worker_name}] {result}")

        # Manager 汇总
        summary_prompt = f"任务：{task}\n各专家分析：\n" + "\n".join(results)
        return self._run_agent(manager, summary_prompt)

    def _run_agent(self, agent: AgentConfig, input_text: str) -> str:
        """运行单个 Agent"""
        # 这里调用 LLM（简化版，实际用阶段 3 的 Agent Loop）
        messages = [
            {"role": "system", "content": agent.system_prompt},
            {"role": "user", "content": input_text}
        ]
        response = call_llm(messages, agent.tools, agent.model)
        return response
```

### 使用示例

```python
# 投研分析系统
system = MultiAgent()

# 注册 Agent
system.register(AgentConfig(
    name="数据采集",
    system_prompt="你是数据采集专家。根据用户需求获取股票数据，包括行情、财务、资金流向。使用 akshare 工具。",
    tools=[...],
))

system.register(AgentConfig(
    name="技术分析",
    system_prompt="你是技术分析专家。基于 K 线数据，分析 MACD、KDJ、RSI 等指标，给出技术面判断。",
))

system.register(AgentConfig(
    name="基本面分析",
    system_prompt="你是基本面分析专家。基于财务数据，分析公司的盈利能力、成长性、估值水平。",
))

system.register(AgentConfig(
    name="综合决策",
    system_prompt="你是投资决策专家。综合技术分析和基本面分析，给出最终的投资建议和风险提示。",
))

# 运行
data = system.run_sequential("分析茅台（600519）的投资价值", ["数据采集"])
tech = system._run_agent(system.agents["技术分析"], data)
fund = system._run_agent(system.agents["基本面分析"], data)
final = system._run_agent(system.agents["综合决策"], f"技术面：{tech}\n基本面：{fund}")
```

---

## 第 4 章：LangGraph 核心教程

### 4.1 安装和核心概念

```bash
pip install langgraph langchain-anthropic
```

核心概念：
- **StateGraph**：定义图的状态和节点
- **Node**：执行操作的函数
- **Edge**：节点间的连接
- **State**：图的状态（通常是 TypedDict）
- **Checkpointer**：状态持久化

### 4.2 第一个 LangGraph 示例

```python
from typing import TypedDict, Annotated
from langgraph.graph import StateGraph, END
import operator

# 1. 定义状态
class State(TypedDict):
    messages: Annotated[list, operator.add]  # 消息列表（自动累加）
    current_step: str

# 2. 定义节点函数
def analyze(state: State) -> dict:
    """分析节点"""
    messages = state["messages"]
    # 调用 LLM 分析
    result = call_llm([{"role": "user", "content": messages[-1]}])
    return {
        "messages": [{"role": "assistant", "content": f"分析结果：{result}"}],
        "current_step": "analyze_done"
    }

def decide(state: State) -> dict:
    """决策节点"""
    return {
        "messages": [{"role": "assistant", "content": "根据分析，建议持有。"}],
        "current_step": "done"
    }

def should_continue(state: State) -> str:
    """条件路由"""
    if state["current_step"] == "done":
        return END
    return "analyze"

# 3. 构建图
graph = StateGraph(State)
graph.add_node("analyze", analyze)
graph.add_node("decide", decide)
graph.set_entry_point("analyze")
graph.add_edge("analyze", "decide")
graph.add_conditional_edges("decide", should_continue)

# 4. 编译并运行
app = graph.compile()
result = app.invoke({
    "messages": [{"role": "user", "content": "分析茅台"}],
    "current_step": "start"
})
```

### 4.3 条件路由（Conditional Edge）

```python
def router(state: State) -> str:
    """根据状态决定下一步"""
    last_message = state["messages"][-1]["content"]

    if "看多" in last_message:
        return "bullish_analysis"
    elif "看空" in last_message:
        return "bearish_analysis"
    else:
        return "neutral_analysis"

graph.add_conditional_edges("classifier", router)
```

### 4.4 人类介入（Human-in-the-Loop）

```python
# 在特定节点前暂停，等待人类确认
app = graph.compile(
    interrupt_before=["execute_trade"],  # 交易执行前暂停
)

# 运行到暂停点
result = app.invoke({"messages": [...]})

# 人类确认后继续
result = app.invoke(None, config={"configurable": {"thread_id": "1"}})
```

### 4.5 状态管理深入

```python
from typing import TypedDict, Annotated
from langgraph.graph import StateGraph, END
import operator

class ResearchState(TypedDict):
    # Annotated[list, operator.add] 表示：新值追加到列表（而非替换）
    messages: Annotated[list, operator.add]

    # 普通字段：新值替换旧值
    stock_symbol: str
    current_step: str

    # 可以用 reducer 自定义合并逻辑
    # 例如：只保留最新的 10 条消息
    # messages: Annotated[list, lambda old, new: (old + new)[-10:]]

# Reducer 的作用：
# 当多个节点同时更新同一个字段时，reducer 决定如何合并
# operator.add → 追加
# lambda a,b: b → 替换（默认行为）
# 自定义 → 任意逻辑
```

### 4.6 持久化和检查点

```python
from langgraph.checkpoint.sqlite import SqliteSaver

# 创建 SQLite 检查点
memory = SqliteSaver.from_conn_string(":memory:")
# 或持久化到文件
memory = SqliteSaver.from_conn_string("./checkpoints.db")

# 编译图时启用检查点
app = graph.compile(checkpointer=memory)

# 运行时指定 thread_id（会话标识）
config = {"configurable": {"thread_id": "user-123"}}
result = app.invoke({"stock_symbol": "600519"}, config=config)

# 之后可以恢复会话
# app.invoke(None, config=config) → 从上次中断处继续

# 查看历史状态
history = list(app.get_state_history(config))
for state in history:
    print(f"Step: {state.metadata.get('step')}, Values: {state.values.keys()}")
```

### 4.7 流式输出

```python
# stream_events 获取中间步骤的实时输出
async for event in app.astream_events(
    {"stock_symbol": "600519"},
    config=config,
    version="v2",
):
    kind = event["event"]
    if kind == "on_chain_start":
        print(f"▶ 开始: {event['name']}")
    elif kind == "on_chain_end":
        print(f"✅ 完成: {event['name']}")
    elif kind == "on_chat_model_stream":
        # LLM 流式输出
        content = event["data"]["chunk"].content
        if content:
            print(content, end="", flush=True)
```

### 4.8 子图（Subgraph）

```python
# 子图：将复杂的子流程封装为一个节点
analysis_subgraph = StateGraph(AnalysisState)
analysis_subgraph.add_node("technical", technical_analysis)
analysis_subgraph.add_node("fundamental", fundamental_analysis)
analysis_subgraph.add_node("merge", merge_analysis)
analysis_subgraph.set_entry_point("technical")
analysis_subgraph.add_edge("technical", "merge")
analysis_subgraph.add_edge("fundamental", "merge")
analysis_subgraph.add_edge("merge", END)
analysis_app = analysis_subgraph.compile()

# 在主图中作为节点使用
main_graph = StateGraph(MainState)
main_graph.add_node("collect_data", collect_data)
main_graph.add_node("analysis", analysis_app)  # 子图作为节点
main_graph.add_node("report", generate_report)
```

---

## 第 5 章：LangGraph 实战 — 投研分析流水线

```python
"""
投研分析流水线 — LangGraph 实现
"""
from typing import TypedDict, Annotated
from langgraph.graph import StateGraph, END
import operator

class ResearchState(TypedDict):
    stock_symbol: str
    market_data: str
    technical_analysis: str
    fundamental_analysis: str
    sentiment_analysis: str
    final_report: str
    messages: Annotated[list, operator.add]

# 节点函数
def collect_data(state: ResearchState) -> dict:
    """数据采集"""
    symbol = state["stock_symbol"]
    market = get_realtime_quote(symbol)
    history = get_history_data(symbol, days=30)
    return {"market_data": f"{market}\n{history}"}

def technical_analysis(state: ResearchState) -> dict:
    """技术分析"""
    prompt = f"基于以下数据进行技术分析：\n{state['market_data']}"
    result = call_llm([{"role": "user", "content": prompt}], model="claude-haiku-4-5-20251001")
    return {"technical_analysis": result}

def fundamental_analysis(state: ResearchState) -> dict:
    """基本面分析"""
    symbol = state["stock_symbol"]
    financial = get_financial_data(symbol)
    prompt = f"基于以下财务数据进行基本面分析：\n{financial}"
    result = call_llm([{"role": "user", "content": prompt}], model="claude-haiku-4-5-20251001")
    return {"fundamental_analysis": result}

def sentiment_analysis(state: ResearchState) -> dict:
    """情绪分析"""
    symbol = state["stock_symbol"]
    news = get_stock_announcement(symbol)
    prompt = f"分析以下公告的情绪倾向：\n{news}"
    result = call_llm([{"role": "user", "content": prompt}], model="claude-haiku-4-5-20251001")
    return {"sentiment_analysis": result}

def generate_report(state: ResearchState) -> dict:
    """生成报告"""
    prompt = f"""综合以下分析，生成投资研报：

技术面：{state['technical_analysis']}
基本面：{state['fundamental_analysis']}
情绪面：{state['sentiment_analysis']}

要求：
1. 明确的投资建议（买入/持有/卖出）
2. 关键风险提示
3. 目标价位（如适用）"""
    result = call_llm([{"role": "user", "content": prompt}])
    return {"final_report": result}

# 构建图
graph = StateGraph(ResearchState)

# 添加节点
graph.add_node("collect_data", collect_data)
graph.add_node("technical", technical_analysis)
graph.add_node("fundamental", fundamental_analysis)
graph.add_node("sentiment", sentiment_analysis)
graph.add_node("report", generate_report)

# 定义边
graph.set_entry_point("collect_data")
graph.add_edge("collect_data", "technical")
graph.add_edge("collect_data", "fundamental")
graph.add_edge("collect_data", "sentiment")
graph.add_edge("technical", "report")
graph.add_edge("fundamental", "report")
graph.add_edge("sentiment", "report")
graph.add_edge("report", END)

# 编译并运行
app = graph.compile()
result = app.invoke({"stock_symbol": "600519"})
print(result["final_report"])
```

---

## 第 6 章：CrewAI 简介

```python
"""
CrewAI — 声明式多 Agent 框架
pip install crewai crewai-tools
"""
from crewai import Agent, Task, Crew

# 定义 Agent
researcher = Agent(
    role="数据研究员",
    goal="获取和整理股票数据",
    backstory="你是一个经验丰富的金融数据分析师。",
    verbose=True,
)

analyst = Agent(
    role="投资分析师",
    goal="分析股票的投资价值",
    backstory="你是一个资深的投资分析师，擅长综合分析。",
    verbose=True,
)

# 定义任务
research_task = Task(
    description="获取茅台（600519）最近 30 天的行情数据和最新财务指标。",
    expected_output="整理好的行情数据和关键财务指标。",
    agent=researcher,
)

analysis_task = Task(
    description="基于研究结果，分析茅台的投资价值，给出明确建议。",
    expected_output="投资分析报告，包含买入/持有/卖出建议。",
    agent=analyst,
)

# 组建团队
crew = Crew(
    agents=[researcher, analyst],
    tasks=[research_task, analysis_task],
    verbose=True,
)

# 运行
result = crew.kickoff()
print(result)
```

---

## 第 7 章：pi-agent 对照

### Protocol 层设计

pi-agent 的通信协议：
```
长度前缀（4字节）+ CBOR 编码的消息体

Client → Server:
  ClientHello（握手）
  RequestEnvelope（命令：list/create/prompt/steer/abort）

Server → Client:
  ServerHello（握手响应）
  ResponseEnvelope（命令结果）
  EventEnvelope（实时事件：session_snapshot/session_progress）
```

### 对比我们的实现

| 方面 | 我们的框架 | pi-agent |
|------|-----------|----------|
| 通信 | 函数调用 | CBOR + 长度前缀帧 |
| 状态 | Python dict | Session Lease 机制 |
| 持久化 | 内存 | JSONL 文件 |
| 扩展 | 无 | 30+ 事件类型 |

---

## 阶段项目指引

### 项目 1：01-multi-agent

**目标**：实现 3 种多 Agent 模式。

- [ ] 顺序流水线（数据→分析→报告）
- [ ] 并行扇出（3 个分析同时进行）
- [ ] 层级结构（Manager→Workers）
- [ ] 消息总线
- [ ] 错误传播

### 项目 2：02-langgraph-crewai

**目标**：用 LangGraph 实现投研分析流水线。

- [ ] 4 个节点（数据采集/技术分析/基本面分析/综合报告）
- [ ] 条件路由（看多/看空/中性）
- [ ] 并行分析
- [ ] 可运行的完整代码

---

## 阶段总结 Checklist

- [ ] 理解 5 种多 Agent 架构模式
- [ ] 从零实现多 Agent 框架
- [ ] 掌握 LangGraph 核心概念
- [ ] 用 LangGraph 实现条件路由
- [ ] 了解 CrewAI 的使用
- [ ] 理解 Agent 间通信协议设计
- [ ] 完成 3 种协作模式项目
- [ ] 完成投研流水线项目

---

## 阶段练习题（8 题 + 参考答案）

### 练习 1：顺序流水线
**题目**：实现一个 3 步顺序流水线：数据采集 Agent → 分析 Agent → 报告 Agent。每个 Agent 用不同的 system prompt。

### 练习 2：并行扇出
**题目**：实现 3 个分析 Agent 并行执行（技术面、基本面、情绪面），然后汇总。用 `asyncio.gather` 或 `ThreadPoolExecutor`。

### 练习 3：层级结构
**题目**：实现 Manager Agent，它能根据任务内容自动选择合适的 Worker Agent。Manager 制定计划 → 分配任务 → 汇总结果。

### 练习 4：竞争模式
**题目**：让 3 个 Agent 分别给出投资建议（看多/看空/中性），然后用 Judge Agent 选出最有说服力的观点。

### 练习 5：LangGraph 条件路由
**题目**：用 LangGraph 实现一个分类器：根据用户问题的意图（查询/分析/建议），路由到不同的处理节点。

### 练习 6：LangGraph 检查点
**题目**：给 LangGraph 图添加 SQLite checkpointer，实现对话持久化。关闭程序后重新打开能继续之前的对话。

### 练习 7：Agent 通信协议
**题目**：设计一个简单的 JSON 消息格式，实现两个 Agent 之间的请求-响应通信。包含：消息 ID、发送者、接收者、内容、时间戳。

### 练习 8：多 Agent 成本优化
**题目**：实现一个系统，简单问题用 Haiku（便宜），复杂问题用 Sonnet（贵）。让 Manager Agent 判断问题复杂度并路由。

---

## 常见困惑 FAQ

**Q: LangGraph 和 LangChain 的关系？**
A: LangGraph 是 LangChain 团队做的，但它是一个独立包。LangChain 是通用的 LLM 应用框架，LangGraph 专注于**有状态的图工作流**。可以单独用 LangGraph，不需要 LangChain。

**Q: 多 Agent 的通信开销怎么控制？**
A: （1）减少 Agent 间传递的数据量（只传摘要不传全文）；（2）共享状态而非消息传递；（3）小问题不要拆分多 Agent；（4）用缓存避免重复调用。

**Q: 什么时候用 LangGraph vs CrewAI？**
A: LangGraph：需要精细控制流程、条件路由、持久化。CrewAI：快速原型、声明式定义角色。生产环境推荐 LangGraph，学习和原型用 CrewAI。

**Q: 多 Agent 系统调试困难怎么办？**
A: （1）给每个 Agent 加日志前缀（`[技术分析]`、`[基本面]`）；（2）记录每步的输入输出；（3）用 LangSmith/Langfuse 追踪；（4）先单独测试每个 Agent，再组合。

---

## 外部资源推荐

### 必读
- [LangGraph 官方文档](https://langchain-ai.github.io/langgraph/) — 官方教程和示例
- [LangGraph Academy](https://academy.langchain.com/courses/intro-to-langgraph) — 免费在线课程
- [CrewAI 官方文档](https://docs.crewai.com/) — CrewAI 使用指南

### 进阶
- [Multi-Agent Systems 论文综述](https://arxiv.org/abs/2402.01680) — 学术前沿
- [LangGraph vs CrewAI vs AutoGen 对比](https://www.pragmaticengineer.com/p/ai-agent-frameworks) — 框架选型参考
