# AI Agent 开发速查卡

> 一张卡搞定 Agent 开发所有核心概念。打印出来贴桌上。

---

## Agent = LLM + 工具 + 循环 + 记忆

```
用户输入
    ↓
┌─────────────────────────────────────┐
│           Agent Loop                │
│  ┌─────────┐    ┌─────────┐        │
│  │   LLM   │ ←→ │  工具集  │        │
│  │ (大脑)   │    │ (手和脚) │        │
│  └─────────┘    └─────────┘        │
│       ↕                             │
│  ┌─────────┐                        │
│  │  记忆    │                        │
│  │ (上下文) │                        │
│  └─────────┘                        │
└─────────────────────────────────────┘
    ↓
  最终回答
```

---

## LLM API 速查

### Claude（Anthropic）
```python
import anthropic
client = anthropic.Anthropic()
response = client.messages.create(
    model="claude-sonnet-4-20250514",
    max_tokens=4096,
    system="你是助手",
    messages=[{"role": "user", "content": "你好"}],
)
text = response.content[0].text
```

### OpenAI
```python
from openai import OpenAI
client = OpenAI()
response = client.chat.completions.create(
    model="gpt-4o",
    messages=[{"role": "user", "content": "你好"}],
)
text = response.choices[0].message.content
```

### DeepSeek（兼容 OpenAI）
```python
client = OpenAI(api_key="sk-xxx", base_url="https://api.deepseek.com/v1")
response = client.chat.completions.create(model="deepseek-chat", messages=[...])
```

---

## Function Calling 速查

### Claude 格式
```python
tools = [{
    "name": "get_price",
    "description": "获取股票价格",
    "input_schema": {                    # ← Claude 用 input_schema
        "type": "object",
        "properties": {"symbol": {"type": "string"}},
        "required": ["symbol"]
    }
}]
# 响应：block.type == "tool_use"
# 结果：{"type": "tool_result", "tool_use_id": block.id, "content": "..."}
```

### OpenAI 格式
```python
tools = [{"type": "function", "function": {
    "name": "get_price",
    "description": "获取股票价格",
    "parameters": {                      # ← OpenAI 用 parameters
        "type": "object",
        "properties": {"symbol": {"type": "string"}},
        "required": ["symbol"]
    }
}}]
# 响应：message.tool_calls[0].function.name
# 结果：{"role": "tool", "tool_call_id": tc.id, "content": "..."}
```

---

## Agent Loop 速查

```python
def agent_loop(user_message, tools, model):
    messages = [{"role": "user", "content": user_message}]

    for i in range(MAX_ITERATIONS):          # 防止无限循环
        response = call_llm(messages, tools)  # 调 LLM
        messages.append(response)

        tool_calls = extract_tools(response)
        if not tool_calls:
            return extract_text(response)     # 没有工具调用 → 完成

        for tc in tool_calls:                 # 执行工具
            result = execute_tool(tc)
            messages.append(tool_result(tc, result))

    return "达到最大迭代次数"
```

---

## 设计模式速查

### ReAct（最常用）
```
思考 → 行动 → 观察 → 思考 → 行动 → 观察 → ... → 回答
```

### Plan-Execute
```
规划 → 执行步骤1 → 执行步骤2 → ... → 汇总
```

### Reflexion
```
执行 → 评估 → 反思 → 重新执行 → 评估 → ... → 通过
```

---

## RAG 速查

```
文档 → 分块 → Embedding → 向量数据库
                              ↓
用户查询 → Embedding → 相似度搜索 → Top-K 文档
                                        ↓
                              文档 + 查询 → LLM → 回答
```

### 关键参数
```
分块大小：500-1000 token
重叠：10-20%
检索数量：3-5 个
Embedding 模型：BGE-M3（中文）/ text-embedding-3（英文）
```

---

## 多 Agent 速查

```
顺序：A → B → C（有依赖）
并行：A + B + C → 汇总（独立）
层级：Manager → Workers → Manager（动态分配）
```

### LangGraph 核心
```python
graph = StateGraph(State)
graph.add_node("name", func)       # 添加节点
graph.add_edge("a", "b")          # 添加边
graph.add_conditional_edges(...)   # 条件路由
app = graph.compile(checkpointer=memory)  # 编译+持久化
result = app.invoke(state)         # 运行
```

---

## 安全速查

```
输入：检测 Prompt 注入（关键词过滤 + 分类器）
工具：最小权限 + 参数验证 + 沙箱执行
输出：敏感信息过滤 + PII 脱敏
成本：Token 预算 + 速率限制 + 最大迭代数
```

---

## 评估指标速查

```
任务成功率    → 是否正确完成
工具准确率    → 是否选对工具、参数正确
幻觉率       → 编造信息的频率
延迟        → 端到端耗时
Token 消耗   → 成本控制
用户满意度   → 主观评价
```

---

## 模型选择速查

| 场景 | 推荐模型 | 原因 |
|------|---------|------|
| 复杂推理 | Claude Sonnet / GPT-4o | 能力强 |
| 简单分类/提取 | Claude Haiku / GPT-4o-mini | 便宜快 |
| 中文场景 | DeepSeek | 便宜+中文好 |
| 长文本 | Claude（200K） | Context 最大 |
| 代码生成 | Claude Sonnet | 代码能力强 |

---

## 成本速查

| 模型 | 输入 ($/1M) | 输出 ($/1M) |
|------|------------|------------|
| Claude Sonnet | $3 | $15 |
| Claude Haiku | $1 | $5 |
| GPT-4o | $2.5 | $10 |
| GPT-4o-mini | $0.15 | $0.6 |
| DeepSeek | $0.14 | $0.28 |

**省钱技巧**：小模型做初筛 → 大模型做精处理；Prompt Caching；压缩上下文

---

## 常用 pip 包

```bash
# LLM SDK
pip install anthropic openai litellm

# Agent 框架
pip install langgraph langchain-anthropic crewai

# RAG
pip install chromadb sentence-transformers pypdf

# 投研数据
pip install akshare

# API 服务
pip install fastapi uvicorn

# 监控
pip install langfuse

# 工具
pip install tiktoken python-dotenv rich
```

---

## 文件结构速查

```
Agent 项目/
├── main.py           # 入口
├── config.py         # 配置
├── .env              # API Key
├── requirements.txt  # 依赖
├── tools/            # 工具定义
│   ├── stock.py
│   └── search.py
├── prompts/          # Prompt 模板
│   └── system.txt
├── sessions/         # 会话存储
└── tests/            # 测试
```
