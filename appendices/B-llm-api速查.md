# LLM API 速查手册

> 面向 AI Agent 工程师的 LLM API 完整参考，覆盖 Claude、OpenAI、DeepSeek、LiteLLM 四大方案。
> 每个代码片段均可直接运行。

---

## 目录

1. [通用参数速查](#1-通用参数速查)
2. [Claude API (Anthropic SDK)](#2-claude-api-anthropic-sdk)
3. [OpenAI API](#3-openai-api)
4. [DeepSeek API](#4-deepseek-api)
5. [LiteLLM 统一接口](#5-litellm-统一接口)
6. [Token 计数](#6-token-计数)
7. [错误处理模式](#7-错误处理模式)
8. [模型 ID 参考表](#8-模型-id-参考表)
9. [定价对比表](#9-定价对比表)

---

## 1. 通用参数速查

几乎所有 LLM API 都共享以下参数:

| 参数 | 类型 | 说明 | 常用范围 |
|------|------|------|----------|
| `temperature` | float | 控制输出随机性 | 0.0-2.0，默认 1.0 |
| `top_p` | float | 核采样概率 | 0.0-1.0，默认 1.0 |
| `max_tokens` | int | 最大输出 token 数 | 因模型而异 |
| `stop` / `stop_sequences` | list[str] | 停止生成的字符串 | - |
| `stream` | bool | 是否流式返回 | true/false |
| `system` | str | 系统提示词 | - |
| `response_format` | dict | 输出格式约束 | `{"type": "json_object"}` |

**temperature 选择建议**:
- `0.0`: 确定性输出（代码生成、数据提取）
- `0.3-0.7`: 平衡（通用对话、Agent 推理）
- `0.8-1.0`: 更有创意（写作、头脑风暴）
- `>1.0`: 高随机性（实验性场景）

**注意**: `temperature` 和 `top_p` 通常不同时调整，建议只改一个。

---

## 2. Claude API (Anthropic SDK)

### 2.1 基本调用

```python
import anthropic

client = anthropic.Anthropic()  # 自动读取 ANTHROPIC_API_KEY 环境变量

message = client.messages.create(
    model="claude-sonnet-4-20250514",
    max_tokens=1024,
    messages=[
        {"role": "user", "content": "用一句话解释什么是 AI Agent。"}
    ],
)

print(message.content[0].text)
# 用量信息
print(f"输入 tokens: {message.usage.input_tokens}")
print(f"输出 tokens: {message.usage.output_tokens}")
```

### 2.2 系统提示词

```python
message = client.messages.create(
    model="claude-sonnet-4-20250514",
    max_tokens=1024,
    system="你是一个专业的 Python 代码审查员。请用中文回答。",
    messages=[
        {"role": "user", "content": "审查这段代码:\ndef add(a,b): return a+b"}
    ],
)

# 系统提示词也可以是结构化的 (包含缓存标记)
message = client.messages.create(
    model="claude-sonnet-4-20250514",
    max_tokens=1024,
    system=[
        {
            "type": "text",
            "text": "你是一个代码助手...(很长的系统提示词)...",
            "cache_control": {"type": "ephemeral"}  # 启用提示缓存
        }
    ],
    messages=[{"role": "user", "content": "Hello"}],
)
```

### 2.3 流式输出

```python
# 基本流式
with client.messages.stream(
    model="claude-sonnet-4-20250514",
    max_tokens=1024,
    messages=[{"role": "user", "content": "写一首关于代码的诗"}],
) as stream:
    for text in stream.text_stream:
        print(text, end="", flush=True)
print()  # 换行

# 获取完整消息
with client.messages.stream(
    model="claude-sonnet-4-20250514",
    max_tokens=1024,
    messages=[{"role": "user", "content": "Hello"}],
) as stream:
    final_message = stream.get_final_message()
    print(f"\nTotal tokens: {final_message.usage.output_tokens}")
```

### 2.4 Tool Use (工具调用)

```python
import anthropic

client = anthropic.Anthropic()

# 定义工具
tools = [
    {
        "name": "get_weather",
        "description": "获取指定城市的天气信息",
        "input_schema": {
            "type": "object",
            "properties": {
                "city": {
                    "type": "string",
                    "description": "城市名称，如 '北京'"
                },
                "unit": {
                    "type": "string",
                    "enum": ["celsius", "fahrenheit"],
                    "description": "温度单位"
                }
            },
            "required": ["city"]
        }
    }
]

# 第一步: 发送请求
response = client.messages.create(
    model="claude-sonnet-4-20250514",
    max_tokens=1024,
    tools=tools,
    messages=[{"role": "user", "content": "北京今天天气怎么样？"}],
)

# 检查是否需要调用工具
if response.stop_reason == "tool_use":
    # 提取工具调用
    tool_calls = [b for b in response.content if b.type == "tool_use"]

    for call in tool_calls:
        print(f"Tool: {call.name}")
        print(f"Input: {call.input}")
        # call.name -> "get_weather"
        # call.input -> {"city": "北京"}

    # 第二步: 执行工具并将结果返回
    messages = [
        {"role": "user", "content": "北京今天天气怎么样？"},
        {"role": "assistant", "content": response.content},
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": tool_calls[0].id,
                    "content": "北京今天晴，25°C，湿度 40%，适合出行。"
                }
            ]
        }
    ]

    final_response = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=1024,
        tools=tools,
        messages=messages,
    )
    print(final_response.content[0].text)
```

### 2.5 强制工具调用

```python
# 强制模型使用特定工具
response = client.messages.create(
    model="claude-sonnet-4-20250514",
    max_tokens=1024,
    tools=tools,
    tool_choice={"type": "any"},  # 强制调用某个工具
    messages=[{"role": "user", "content": "查询天气"}],
)

# 指定具体工具
response = client.messages.create(
    model="claude-sonnet-4-20250514",
    max_tokens=1024,
    tools=tools,
    tool_choice={"type": "tool", "name": "get_weather"},
    messages=[{"role": "user", "content": "查一下天气"}],
)
```

### 2.6 多模态 (图片)

```python
import base64
from pathlib import Path

# 方式一: Base64 编码
image_data = base64.standard_b64encode(Path("screenshot.png").read_bytes()).decode()

response = client.messages.create(
    model="claude-sonnet-4-20250514",
    max_tokens=1024,
    messages=[
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/png",
                        "data": image_data,
                    },
                },
                {
                    "type": "text",
                    "text": "描述这张截图的内容。"
                }
            ],
        }
    ],
)

# 方式二: URL
response = client.messages.create(
    model="claude-sonnet-4-20250514",
    max_tokens=1024,
    messages=[
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "source": {
                        "type": "url",
                        "url": "https://example.com/image.png",
                    },
                },
                {"type": "text", "text": "这张图是什么？"}
            ],
        }
    ],
)
```

### 2.7 异步调用

```python
import anthropic
import asyncio

async_client = anthropic.AsyncAnthropic()

async def main():
    # 异步基本调用
    message = await async_client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=1024,
        messages=[{"role": "user", "content": "Hello"}],
    )
    print(message.content[0].text)

    # 异步流式
    async with async_client.messages.stream(
        model="claude-sonnet-4-20250514",
        max_tokens=1024,
        messages=[{"role": "user", "content": "写一首诗"}],
    ) as stream:
        async for text in stream.text_stream:
            print(text, end="", flush=True)

    # 并发调用
    tasks = [
        async_client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=100,
            messages=[{"role": "user", "content": prompt}],
        )
        for prompt in ["Hello", "What's AI?", "Goodbye"]
    ]
    results = await asyncio.gather(*tasks)

asyncio.run(main())
```

### 2.8 PDF 处理

```python
# Claude 支持直接传入 PDF
import base64
pdf_data = base64.standard_b64encode(Path("report.pdf").read_bytes()).decode()

response = client.messages.create(
    model="claude-sonnet-4-20250514",
    max_tokens=4096,
    messages=[
        {
            "role": "user",
            "content": [
                {
                    "type": "document",
                    "source": {
                        "type": "base64",
                        "media_type": "application/pdf",
                        "data": pdf_data,
                    },
                },
                {"type": "text", "text": "总结这份报告的关键结论。"}
            ],
        }
    ],
)
```

---

## 3. OpenAI API

### 3.1 基本调用

```python
from openai import OpenAI

client = OpenAI()  # 自动读取 OPENAI_API_KEY

response = client.chat.completions.create(
    model="gpt-4o",
    messages=[
        {"role": "system", "content": "你是一个有帮助的助手。"},
        {"role": "user", "content": "用一句话解释什么是 AI Agent。"}
    ],
    temperature=0.7,
    max_tokens=500,
)

print(response.choices[0].message.content)
print(f"Tokens: {response.usage.prompt_tokens} / {response.usage.completion_tokens}")
```

### 3.2 流式输出

```python
stream = client.chat.completions.create(
    model="gpt-4o",
    messages=[{"role": "user", "content": "写一首关于代码的诗"}],
    stream=True,
)

for chunk in stream:
    if chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
print()
```

### 3.3 Function Calling / Tool Use

```python
tools = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "获取指定城市的天气信息",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "城市名称"},
                    "unit": {
                        "type": "string",
                        "enum": ["celsius", "fahrenheit"],
                    },
                },
                "required": ["city"],
            },
        }
    }
]

response = client.chat.completions.create(
    model="gpt-4o",
    messages=[{"role": "user", "content": "北京今天天气怎么样？"}],
    tools=tools,
    tool_choice="auto",  # "auto" | "none" | {"type": "function", "function": {"name": "xxx"}}
)

message = response.choices[0].message

if message.tool_calls:
    for call in message.tool_calls:
        print(f"Function: {call.function.name}")
        print(f"Arguments: {call.function.arguments}")  # JSON string
        import json
        args = json.loads(call.function.arguments)

    # 将结果返回给模型
    messages = [
        {"role": "user", "content": "北京今天天气怎么样？"},
        message,  # 包含 tool_calls 的 assistant 消息
        {
            "role": "tool",
            "tool_call_id": message.tool_calls[0].id,
            "content": "北京今天晴，25°C"
        },
    ]
    final = client.chat.completions.create(
        model="gpt-4o",
        messages=messages,
        tools=tools,
    )
    print(final.choices[0].message.content)
```

### 3.4 JSON 结构化输出

```python
from pydantic import BaseModel

class AgentPlan(BaseModel):
    thought: str
    steps: list[str]
    estimated_time: str

# 方式一: response_format (严格模式)
response = client.beta.chat.completions.parse(
    model="gpt-4o",
    messages=[
        {"role": "system", "content": "制定一个任务执行计划。"},
        {"role": "user", "content": "部署一个 Python Web 应用到 AWS"},
    ],
    response_format=AgentPlan,
)

plan = response.choices[0].message.parsed
print(plan.thought)
print(plan.steps)

# 方式二: JSON mode (宽松模式)
response = client.chat.completions.create(
    model="gpt-4o",
    messages=[
        {"role": "system", "content": "输出 JSON 格式的结果。"},
        {"role": "user", "content": "列出3种编程语言及其特点"},
    ],
    response_format={"type": "json_object"},
)
import json
data = json.loads(response.choices[0].message.content)
```

### 3.5 Embeddings

```python
response = client.embeddings.create(
    model="text-embedding-3-small",
    input="AI Agent 是一种能够自主完成任务的智能系统",
)

embedding = response.data[0].embedding
print(f"维度: {len(embedding)}")  # 1536
print(f"前5个值: {embedding[:5]}")

# 批量嵌入
texts = ["Hello", "World", "AI Agent"]
response = client.embeddings.create(
    model="text-embedding-3-small",
    input=texts,
)
embeddings = [item.embedding for item in response.data]
```

### 3.6 异步调用

```python
from openai import AsyncOpenAI

async_client = AsyncOpenAI()

async def main():
    response = await async_client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": "Hello"}],
    )
    print(response.choices[0].message.content)

    # 并发
    import asyncio
    tasks = [
        async_client.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "user", "content": p}],
        )
        for p in ["Hi", "What's AI?", "Bye"]
    ]
    results = await asyncio.gather(*tasks)

import asyncio
asyncio.run(main())
```

### 3.7 OpenAI 兼容 API

很多第三方服务提供 OpenAI 兼容的 API:

```python
# 自定义 base_url
client = OpenAI(
    base_url="https://api.deepseek.com/v1",
    api_key="your-deepseek-key",
)

# 或者通过环境变量
# export OPENAI_BASE_URL=https://api.deepseek.com/v1
# export OPENAI_API_KEY=your-key
```

---

## 4. DeepSeek API

DeepSeek API 兼容 OpenAI 格式，使用方式几乎完全一致。

### 4.1 基本调用

```python
from openai import OpenAI

client = OpenAI(
    base_url="https://api.deepseek.com",
    api_key="your-deepseek-api-key",
)

# Chat Completions
response = client.chat.completions.create(
    model="deepseek-chat",  # 或 deepseek-reasoner
    messages=[
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "什么是 AI Agent？"}
    ],
    temperature=0.7,
    max_tokens=2000,
)

print(response.choices[0].message.content)
```

### 4.2 DeepSeek Reasoner (深度推理)

```python
# deepseek-reasoner 模型会返回思维链
response = client.chat.completions.create(
    model="deepseek-reasoner",
    messages=[
        {"role": "user", "content": "证明根号2是无理数"}
    ],
)

message = response.choices[0].message
# 推理内容
if hasattr(message, 'reasoning_content') and message.reasoning_content:
    print("思维过程:")
    print(message.reasoning_content)

print("最终回答:")
print(message.content)
```

### 4.3 DeepSeek Tool Use

```python
tools = [
    {
        "type": "function",
        "function": {
            "name": "search",
            "description": "搜索互联网",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "搜索关键词"}
                },
                "required": ["query"]
            }
        }
    }
]

response = client.chat.completions.create(
    model="deepseek-chat",
    messages=[{"role": "user", "content": "搜索最新的 AI 新闻"}],
    tools=tools,
    tool_choice="auto",
)
```

### 4.4 DeepSeek 与 OpenAI 的差异

| 特性 | DeepSeek | OpenAI |
|------|----------|--------|
| base_url | `https://api.deepseek.com` | `https://api.openai.com/v1` |
| 推理模型 | `deepseek-reasoner` (返回 reasoning_content) | `o1`, `o3` (reasoning 用 token 计费) |
| Function Call | 支持，格式基本兼容 | 原生支持 |
| JSON 模式 | 支持 | 支持 (structured output 更强) |
| Context | 64K (chat), 64K (reasoner) | 128K (GPT-4o) |
| 多模态 | 不支持图片输入 (截至 2025 年初) | GPT-4o 支持 |

---

## 5. LiteLLM 统一接口

LiteLLM 提供统一的 Python SDK 来调用 100+ 个 LLM 提供商。

### 5.1 安装与配置

```bash
pip install litellm

# 环境变量
export ANTHROPIC_API_KEY="sk-ant-..."
export OPENAI_API_KEY="sk-..."
export DEEPSEEK_API_KEY="sk-..."
```

### 5.2 基本调用

```python
from litellm import completion

# Claude
response = completion(
    model="claude-sonnet-4-20250514",
    messages=[{"role": "user", "content": "Hello"}],
)

# OpenAI
response = completion(
    model="gpt-4o",
    messages=[{"role": "user", "content": "Hello"}],
)

# DeepSeek
response = completion(
    model="deepseek/deepseek-chat",
    messages=[{"role": "user", "content": "Hello"}],
)

# Gemini
response = completion(
    model="gemini/gemini-2.0-flash",
    messages=[{"role": "user", "content": "Hello"}],
)

# 统一访问结果
print(response.choices[0].message.content)
print(response.usage)
```

### 5.3 流式输出

```python
from litellm import completion

stream = completion(
    model="claude-sonnet-4-20250514",
    messages=[{"role": "user", "content": "写一首诗"}],
    stream=True,
)

for chunk in stream:
    content = chunk.choices[0].delta.content
    if content:
        print(content, end="", flush=True)
print()
```

### 5.4 Tool Use (统一格式)

```python
from litellm import completion

tools = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get weather info",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"}
                },
                "required": ["city"]
            }
        }
    }
]

# 对所有提供商使用相同格式
response = completion(
    model="claude-sonnet-4-20250514",  # 或 "gpt-4o", "deepseek/deepseek-chat"
    messages=[{"role": "user", "content": "北京天气怎么样？"}],
    tools=tools,
    tool_choice="auto",
)

msg = response.choices[0].message
if msg.tool_calls:
    for call in msg.tool_calls:
        print(f"Tool: {call.function.name}, Args: {call.function.arguments}")
```

### 5.5 异步调用

```python
from litellm import acompletion
import asyncio

async def main():
    # 单个调用
    response = await acompletion(
        model="gpt-4o",
        messages=[{"role": "user", "content": "Hello"}],
    )
    print(response.choices[0].message.content)

    # 并发调用不同模型
    tasks = [
        acompletion(
            model=model,
            messages=[{"role": "user", "content": "Hello"}],
        )
        for model in ["claude-sonnet-4-20250514", "gpt-4o", "deepseek/deepseek-chat"]
    ]
    results = await asyncio.gather(*tasks)
    for model, result in zip(["Claude", "GPT-4o", "DeepSeek"], results):
        print(f"{model}: {result.choices[0].message.content[:50]}...")

asyncio.run(main())
```

### 5.6 Fallback 与重试

```python
from litellm import completion

# 自动 fallback: 主模型失败时切换到备用模型
response = completion(
    model="claude-sonnet-4-20250514",
    messages=[{"role": "user", "content": "Hello"}],
    fallbacks=["gpt-4o", "deepseek/deepseek-chat"],
)

# 带重试的调用
response = completion(
    model="gpt-4o",
    messages=[{"role": "user", "content": "Hello"}],
    num_retries=3,
    retry_after=2,  # 重试间隔（秒）
)
```

### 5.7 成本追踪

```python
import litellm

# 设置回调来追踪每次调用的成本
litellm.success_callback = ["langfuse"]  # 或 ["langsmith"]

# 手动计算成本
response = completion(
    model="claude-sonnet-4-20250514",
    messages=[{"role": "user", "content": "Hello"}],
)

cost = litellm.completion_cost(
    model="claude-sonnet-4-20250514",
    prompt=response.usage.prompt_tokens,
    completion=response.usage.completion_tokens,
)
print(f"Cost: ${cost:.6f}")
```

### 5.8 Proxy Server

```bash
# 启动 LiteLLM Proxy (统一 API 网关)
pip install 'litellm[proxy]'
litellm --model claude-sonnet-4-20250514 --port 4000

# 通过代理访问 (兼容 OpenAI 格式)
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:4000/v1", api_key="any-key")

response = client.chat.completions.create(
    model="claude-sonnet-4-20250514",
    messages=[{"role": "user", "content": "Hello"}],
)
```

---

## 6. Token 计数

### 6.1 tiktoken (OpenAI 模型)

```python
import tiktoken

# GPT-4o / GPT-4 系列
enc = tiktoken.encoding_for_model("gpt-4o")
tokens = enc.encode("Hello, how are you?")
print(f"Token count: {len(tokens)}")  # 6

# cl100k_base (GPT-4, GPT-3.5-turbo)
enc = tiktoken.get_encoding("cl100k_base")
text = "AI Agent 是一种能够自主完成任务的智能系统"
tokens = enc.encode(text)
print(f"Token count: {len(tokens)}")

# 解码回文本
decoded = enc.decode(tokens)
print(decoded)  # 与原文相同
```

### 6.2 Anthropic Token 计数

```python
import anthropic

client = anthropic.Anthropic()

# 使用 count_tokens API
response = client.messages.count_tokens(
    model="claude-sonnet-4-20250514",
    messages=[
        {"role": "user", "content": "这是一段需要计算 token 的文本"}
    ],
)
print(f"Input tokens: {response.input_tokens}")

# 包含系统提示词和工具
response = client.messages.count_tokens(
    model="claude-sonnet-4-20250514",
    system="你是一个代码助手",
    tools=[{
        "name": "search",
        "description": "搜索",
        "input_schema": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"]
        }
    }],
    messages=[
        {"role": "user", "content": "搜索 Python 异步编程"}
    ],
)
print(f"Total input tokens: {response.input_tokens}")
```

### 6.3 估算公式 (快速估算)

```python
# 粗略估算: 英文 1 token ~= 4 characters, 中文 1 token ~= 1.5-2 字符
def estimate_tokens(text: str, lang: str = "auto") -> int:
    """粗略估算 token 数"""
    if lang == "en" or (lang == "auto" and all(ord(c) < 128 for c in text)):
        return len(text) // 4
    else:
        # 中文/混合文本
        chinese_chars = sum(1 for c in text if '一' <= c <= '鿿')
        other_chars = len(text) - chinese_chars
        return int(chinese_chars * 1.5 + other_chars // 4)

print(estimate_tokens("Hello, how are you today?"))  # ~6
print(estimate_tokens("AI Agent 是一种智能系统"))     # ~10
```

---

## 7. 错误处理模式

### 7.1 Anthropic SDK 错误处理

```python
import anthropic
import time

client = anthropic.Anthropic()

def call_claude_with_retry(messages, max_retries=3):
    for attempt in range(max_retries):
        try:
            response = client.messages.create(
                model="claude-sonnet-4-20250514",
                max_tokens=1024,
                messages=messages,
            )
            return response

        except anthropic.RateLimitError as e:
            # 429 Too Many Requests
            wait_time = 2 ** attempt * 5  # 指数退避
            print(f"Rate limited. Waiting {wait_time}s...")
            time.sleep(wait_time)

        except anthropic.APITimeoutError as e:
            # 请求超时
            print(f"Timeout: {e}")
            if attempt < max_retries - 1:
                time.sleep(2)
            else:
                raise

        except anthropic.APIConnectionError as e:
            # 连接失败
            print(f"Connection error: {e}")
            if attempt < max_retries - 1:
                time.sleep(5)
            else:
                raise

        except anthropic.BadRequestError as e:
            # 400 Bad Request (无效参数、上下文过长等)
            print(f"Bad request: {e}")
            raise  # 不重试

        except anthropic.AuthenticationError as e:
            # 401 Unauthorized
            print(f"Auth error: {e}")
            raise  # 不重试

        except anthropic.APIStatusError as e:
            # 其他 API 错误
            print(f"API error {e.status_code}: {e}")
            if e.status_code >= 500 and attempt < max_retries - 1:
                time.sleep(3)
            else:
                raise

    raise RuntimeError("Max retries exceeded")
```

### 7.2 OpenAI SDK 错误处理

```python
from openai import OpenAI, RateLimitError, APITimeoutError, APIConnectionError, BadRequestError
import time

client = OpenAI()

def call_openai_with_retry(messages, max_retries=3):
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model="gpt-4o",
                messages=messages,
            )
            return response

        except RateLimitError:
            wait_time = 2 ** attempt * 10
            print(f"Rate limited. Waiting {wait_time}s...")
            time.sleep(wait_time)

        except APITimeoutError:
            print(f"Timeout on attempt {attempt + 1}")
            if attempt < max_retries - 1:
                time.sleep(3)

        except APIConnectionError:
            print(f"Connection error on attempt {attempt + 1}")
            if attempt < max_retries - 1:
                time.sleep(5)

        except BadRequestError as e:
            print(f"Bad request: {e}")
            raise

    raise RuntimeError("Max retries exceeded")
```

### 7.3 统一错误处理 (LiteLLM)

```python
from litellm import completion
import litellm
import time

# LiteLLM 自带重试机制
def call_with_fallback(prompt: str) -> str:
    models = [
        "claude-sonnet-4-20250514",
        "gpt-4o",
        "deepseek/deepseek-chat",
    ]

    for model in models:
        try:
            response = completion(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=1024,
                num_retries=2,
                timeout=30,
            )
            return response.choices[0].message.content

        except litellm.RateLimitError:
            print(f"Rate limited on {model}, trying next...")
            continue

        except litellm.Timeout:
            print(f"Timeout on {model}, trying next...")
            continue

        except Exception as e:
            print(f"Error on {model}: {e}")
            continue

    raise RuntimeError("All models failed")
```

### 7.4 OverloadedError 处理

```python
import anthropic

client = anthropic.Anthropic()

# Claude 特有: 529 Overloaded 错误
try:
    response = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=1024,
        messages=[{"role": "user", "content": "Hello"}],
    )
except anthropic.OverloadedError:
    print("Claude is overloaded. Please retry later.")
    # 通常需要等待较长时间后重试
```

---

## 8. 模型 ID 参考表

### 8.1 Anthropic Claude 模型

| 模型 ID | 发布时间 | 上下文窗口 | 特点 | 适用场景 |
|---------|----------|------------|------|----------|
| `claude-opus-4-20250514` | 2025-05 | 200K | 最强推理能力 | 复杂推理、研究、编码 |
| `claude-sonnet-4-20250514` | 2025-05 | 200K | 平衡性能与速度 | 通用 Agent、编码、分析 |
| `claude-3-5-sonnet-20241022` | 2024-10 | 200K | 上代 Sonnet | 通用任务 (仍在服务) |
| `claude-3-5-haiku-20241022` | 2024-10 | 200K | 快速轻量 | 低延迟任务、分类 |

### 8.2 OpenAI 模型

| 模型 ID | 上下文窗口 | 特点 | 适用场景 |
|---------|------------|------|----------|
| `gpt-4o` | 128K | 旗舰多模态 | 通用 Agent、多模态 |
| `gpt-4o-mini` | 128K | 性价比高 | 低预算场景、分类 |
| `o1` | 200K | 深度推理 | 复杂推理、数学、编程 |
| `o3` | 200K | 最新推理模型 | 最复杂推理任务 |
| `o3-mini` | 200K | 推理+速度平衡 | 代码、逻辑推理 |
| `o4-mini` | 200K | 最新小推理模型 | 高效推理 |

### 8.3 DeepSeek 模型

| 模型 ID | 上下文窗口 | 特点 | 适用场景 |
|---------|------------|------|----------|
| `deepseek-chat` | 64K | 通用对话 | 对话、代码生成 |
| `deepseek-reasoner` | 64K | 深度推理 (返回思维链) | 复杂推理、数学证明 |

### 8.4 Google Gemini 模型

| 模型 ID | 上下文窗口 | 特点 | 适用场景 |
|---------|------------|------|----------|
| `gemini-2.0-flash` | 1M | 快速、大上下文 | 长文档处理、通用 |
| `gemini-2.5-pro` | 1M | 最强推理 | 复杂任务、编码 |
| `gemini-2.5-flash` | 1M | 推理+速度平衡 | 通用 Agent |

### 8.5 选择建议

```
复杂推理/研究任务  → Claude Opus 4 / o3 / Gemini 2.5 Pro
日常 Agent 任务    → Claude Sonnet 4 / GPT-4o (性价比最优)
低延迟/高吞吐     → Claude 3.5 Haiku / GPT-4o-mini / Gemini 2.0 Flash
超长上下文        → Gemini 2.5 系列 (1M tokens)
预算敏感         → DeepSeek Chat / GPT-4o-mini
```

---

## 9. 定价对比表

> 价格单位: USD per 1M tokens。数据截至 2025 年中，实际价格请以官方为准。

### 9.1 主要模型定价

| 模型 | 输入价格 | 输出价格 | 备注 |
|------|----------|----------|------|
| **Anthropic** | | | |
| Claude Opus 4 | $15.00 | $75.00 | 最强，最贵 |
| Claude Sonnet 4 | $3.00 | $15.00 | 性价比最佳 |
| Claude 3.5 Haiku | $0.80 | $4.00 | 快速廉价 |
| **OpenAI** | | | |
| GPT-4o | $2.50 | $10.00 | |
| GPT-4o-mini | $0.15 | $0.60 | 极高性价比 |
| o1 | $15.00 | $60.00 | 推理 token 计费 |
| o3 | $10.00 | $40.00 | |
| o3-mini | $1.10 | $4.40 | |
| o4-mini | $1.10 | $4.40 | |
| **DeepSeek** | | | |
| deepseek-chat | $0.27 | $1.10 | 极便宜 |
| deepseek-reasoner | $0.55 | $2.19 | |
| **Google** | | | |
| Gemini 2.0 Flash | $0.10 | $0.40 | 极高性价比 |
| Gemini 2.5 Pro | $1.25-2.50 | $10.00 | >200K 输入翻倍 |
| Gemini 2.5 Flash | $0.15 | $0.60 | |

### 9.2 Embeddings 定价

| 模型 | 价格/1M tokens | 维度 |
|------|----------------|------|
| `text-embedding-3-small` (OpenAI) | $0.02 | 1536 |
| `text-embedding-3-large` (OpenAI) | $0.13 | 3072 |
| `voyage-3` (Voyage AI) | $0.06 | 1024 |

### 9.3 成本优化建议

```python
# 1. 使用提示缓存 (Claude)
# 系统提示词设置 cache_control，重复前缀只计费一次
system = [{"type": "text", "text": long_system_prompt, "cache_control": {"type": "ephemeral"}}]

# 2. 选择合适的模型
# 简单分类 → Haiku / GPT-4o-mini (省 90%+)
# 通用 Agent → Sonnet / GPT-4o
# 只有最复杂任务才用 Opus / o1

# 3. 控制 max_tokens
# 不要设置过大，按实际需要设置
response = client.messages.create(
    model="claude-sonnet-4-20250514",
    max_tokens=256,  # 如果只需要短回复
    messages=messages,
)

# 4. 使用结构化输出减少重试
# JSON mode / Structured Output 避免格式错误导致的浪费

# 5. 批量 API (如果支持)
# OpenAI Batch API 享 50% 折扣
```

---

## 附录: 快速开始模板

### 最小化 Agent Loop 模板 (Claude)

```python
import anthropic

client = anthropic.Anthropic()
tools = [...]  # 你的工具定义

messages = [{"role": "user", "content": "帮我查询天气"}]

while True:
    response = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=4096,
        tools=tools,
        messages=messages,
    )

    if response.stop_reason == "end_turn":
        print(response.content[0].text)
        break

    if response.stop_reason == "tool_use":
        messages.append({"role": "assistant", "content": response.content})
        tool_results = []
        for block in response.content:
            if block.type == "tool_use":
                # 执行工具
                result = execute_tool(block.name, block.input)
                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": result,
                })
        messages.append({"role": "user", "content": tool_results})
```

### 最小化 Agent Loop 模板 (LiteLLM 多模型)

```python
from litellm import completion

def agent_loop(user_input: str, model: str = "claude-sonnet-4-20250514"):
    tools = [...]
    messages = [{"role": "user", "content": user_input}]

    while True:
        response = completion(
            model=model,
            messages=messages,
            tools=tools,
        )
        msg = response.choices[0].message

        if not msg.tool_calls:
            return msg.content

        messages.append(msg)
        for call in msg.tool_calls:
            result = execute_tool(call.function.name, call.function.arguments)
            messages.append({
                "role": "tool",
                "tool_call_id": call.id,
                "content": str(result),
            })
```

---

> **提示**: 本手册中的价格和模型信息可能会更新，请以各提供商官方文档为准。
> - Anthropic: https://docs.anthropic.com
> - OpenAI: https://platform.openai.com/docs
> - DeepSeek: https://platform.deepseek.com/api-docs
> - LiteLLM: https://docs.litellm.ai
