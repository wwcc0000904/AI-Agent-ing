# 阶段 1：LLM 基础与 Prompt 工程

> 理解 LLM 的本质，掌握 Prompt Engineering，调通主流 API。
> 预计时长：3 周 | 每天 3-4 小时

---

## 本阶段概览

### 学习目标
完成本阶段后，你将能够：
1. 用直觉理解 Transformer 和 LLM 的工作原理
2. 掌握 6 种 Prompt Engineering 核心技术
3. 调通 Claude / OpenAI / DeepSeek 三个 API
4. 理解 Token 经济学，控制 API 成本

### 每周安排

| 周 | 主题 | 产出 |
|---|------|------|
| 第 1 周 | LLM 基础 + Token | 理解原理，获取 API Key |
| 第 2 周 | Prompt Engineering | 10 个 Prompt 实验 |
| 第 3 周 | API 对接 + Token 经济学 | api-playground + prompt-lab |

---

## 第 1 章：什么是大语言模型（LLM）

### 1.1 用比喻理解 Transformer

你不需要懂数学公式，只需要理解核心直觉。

**Transformer = 一个超级"阅读理解"机器**

想象你在一个巨大的图书馆里，面前有一段文字。你的任务是预测下一个词。

**注意力机制 = 聚光灯**

当你读到"苹果发布了新"时，你的大脑会自动"聚焦"到前面出现过的"苹果"这个词，判断这里的"苹果"是水果还是公司。注意力机制就是这个"聚光灯"——它让模型在处理每个词时，能"看到"并"关注"输入中所有其他词，根据相关性分配不同的注意力权重。

```
输入：苹果 公司 今天 发布了 新 产品

当模型处理"发布了"时，注意力分配：
  苹果 → 0.3  (高关注，是主语)
  公司 → 0.25 (高关注，是苹果的修饰)
  今天 → 0.1  (中关注，时间状语)
  发布了 → 0.05 (低关注，是自己)
  新   → 0.2  (高关注，修饰产品)
  产品 → 0.1  (中关注，是宾语)
```

**位置编码 = 座位号**

"狗咬人"和"人咬狗"用的词完全一样，但意思完全不同。Transformer 需要知道每个词的"位置"。位置编码就像给每个座位贴上编号——即使把所有人打乱，也知道谁原来坐在哪里。

**Token = LLM 的"原子单位"**

LLM 不是一个字一个字地处理文本，而是以"token"为单位。一个 token 可能是一个英文单词、一个中文字、甚至半个词：

```
"Hello World" → ["Hello", " World"]     → 2 个 token
"人工智能" → ["人工", "智能"]           → 2 个 token
"Transformer" → ["Trans", "former"]     → 2 个 token
```

### 1.2 LLM 的训练过程（简化版）

```
阶段 1：预训练（Pre-training）
├── 输入：互联网上的海量文本（万亿 token）
├── 目标：预测下一个 token
├── 结果：学会了语言的"模式"
└── 类比：一个读了所有书的学生，知识渊博但不会做题

阶段 2：微调（Fine-tuning）
├── 输入：高质量的问答对（人工标注）
├── 目标：学会"对话"的格式
├── 结果：能理解指令、回答问题
└── 类比：教会学生"答题技巧"

阶段 3：RLHF（人类反馈强化学习）
├── 输入：人类对多个回答的偏好排序
├── 目标：生成人类更喜欢的回答
├── 结果：更安全、更有帮助、更诚实
└── 类比：老师纠正学生的答案，学生越来越靠谱
```

### 1.3 LLM 能做什么 vs 不能做什么

**能做的（强项）：**
- ✅ 文本理解和生成（写作、翻译、摘要）
- ✅ 代码编写和理解（多语言支持）
- ✅ 逻辑推理（在 context 内）
- ✅ 信息提取和分类
- ✅ 角色扮演和对话
- ✅ 创意生成（头脑风暴、方案设计）

**不能做的（弱项）：**
- ❌ 精确数学计算（需要工具辅助）
- ❌ 获取实时信息（知识有截止日期）
- ❌ 保证 100% 准确（会幻觉）
- ❌ 保持超长上下文的一致性
- ❌ 理解物理世界（不能看、听、触摸）
- ❌ 长期记忆（每次对话独立）

### 1.4 常见幻觉类型

| 类型 | 示例 | 识别方法 |
|------|------|---------|
| **事实编造** | "张三在 2024 年发表了论文 X"（不存在） | 交叉验证、要求引用来源 |
| **数字幻觉** | "该公司 2024 年营收 523.7 亿"（实际 482.1 亿） | 用工具获取真实数据 |
| **逻辑幻觉** | 推理过程看似正确但有隐藏错误 | 让模型分步验证 |
| **引用幻觉** | 引用不存在的论文、书籍、URL | 检查引用来源是否存在 |
| **自信幻觉** | 非常确定地说错误的答案 | 让模型表达不确定性 |

**应对策略：**
1. 用 RAG 提供外部知识
2. 用工具获取精确数据
3. 要求模型引用来源
4. 设计验证步骤

---

## 第 2 章：Token 深度理解

### 2.1 BPE 算法直觉

BPE（Byte Pair Encoding）是 LLM 最常用的 tokenization 算法：

```
初始：每个字符是一个 token
  "hello" → ['h', 'e', 'l', 'l', 'o']

第 1 轮：合并最频繁的相邻对 'l', 'l' → 'll'
  "hello" → ['h', 'e', 'll', 'o']

第 2 轮：合并 'll', 'o' → 'llo'（如果频率够高）
  "hello" → ['h', 'e', 'llo']

最终词表可能有 50,000-100,000 个 token
```

### 2.2 中文 vs 英文 Token 差异

```python
import tiktoken

# GPT 系列的 tokenizer
enc = tiktoken.get_encoding("cl100k_base")

# 英文
print(enc.encode("Hello World"))
# → [9906, 4435] → 2 个 token

# 中文
print(enc.encode("你好世界"))
# → [57668, 99598, 53902, 104938] → 4 个 token!

# 同样意思，中文消耗的 token 更多
# "人工智能" → 4 个 token
# "Artificial Intelligence" → 2 个 token
```

**对成本的影响：**
- 中文内容的 token 成本约为英文的 2 倍
- 这就是为什么中文用户更倾向使用 DeepSeek（中文 tokenizer 更高效）

### 2.3 Token 计数实战

```python
"""
Token 计数工具
pip install tiktoken
"""
import tiktoken

def count_tokens(text: str, model: str = "gpt-4o") -> int:
    """计算文本的 token 数"""
    try:
        enc = tiktoken.encoding_for_model(model)
    except KeyError:
        enc = tiktoken.get_encoding("cl100k_base")
    return len(enc.encode(text))

def estimate_cost(text: str, model: str, is_output: bool = False) -> float:
    """估算 token 成本（美元）"""
    token_count = count_tokens(text, model)
    pricing = {
        "gpt-4o": {"input": 2.5, "output": 10.0},
        "gpt-4o-mini": {"input": 0.15, "output": 0.6},
        "deepseek-chat": {"input": 0.14, "output": 0.28},
    }
    rate = pricing.get(model, {}).get("output" if is_output else "input", 0)
    return token_count * rate / 1_000_000

# 测试
text = "人工智能是计算机科学的一个分支，它企图了解智能的实质。"
print(f"文本：{text}")
print(f"Token 数：{count_tokens(text)}")
print(f"GPT-4o 输入成本：${estimate_cost(text, 'gpt-4o'):.6f}")
```

### 2.4 Context Window 策略

```python
class ContextWindowManager:
    """Context Window 管理器"""

    def __init__(self, max_tokens: int = 128000):
        self.max_tokens = max_tokens
        self.reserved_for_output = 4096
        self.available = max_tokens - self.reserved_for_output

    def can_fit(self, messages: list) -> bool:
        """检查消息是否能放进 context window"""
        total = sum(count_tokens(str(m)) for m in messages)
        return total <= self.available

    def trim_messages(self, messages: list, system_prompt_tokens: int) -> list:
        """裁剪消息以适应 context window"""
        budget = self.available - system_prompt_tokens
        result = []
        used = 0

        # 从最新的消息开始，向前添加
        for msg in reversed(messages):
            msg_tokens = count_tokens(str(msg))
            if used + msg_tokens > budget:
                break
            result.insert(0, msg)
            used += msg_tokens

        return result
```

---

## 第 3 章：Prompt Engineering 系统教程

### 3.1 Prompt 的基本结构

```
一个好的 Prompt 包含 4 个部分：

┌─────────────────────────────────────┐
│ 1. 角色（Role）                      │
│    "你是一个专业的金融分析师"          │
├─────────────────────────────────────┤
│ 2. 任务（Task）                      │
│    "分析以下公司的投资价值"           │
├─────────────────────────────────────┤
│ 3. 约束（Constraints）               │
│    "使用中文，不超过 500 字"          │
├─────────────────────────────────────┤
│ 4. 输出格式（Format）                │
│    "按以下格式输出：..."              │
└─────────────────────────────────────┘
```

### 3.2 六种核心技术

#### 技术 1：Zero-shot Prompting（零样本）

不提供示例，直接给指令。

```python
prompt = """请将以下文本分类为"正面"、"负面"或"中性"。

文本：这家公司的财报超出预期，股价大涨 15%。
分类："""
# 输出：正面
```

#### 技术 2：Few-shot Prompting（少样本）

提供 2-5 个示例引导模型。

```python
prompt = """请将以下文本分类为"正面"、"负面"或"中性"。

文本：公司利润大幅增长，前景看好。
分类：正面

文本：产品召回事件导致股价暴跌。
分类：负面

文本：公司发布了常规季度报告。
分类：中性

文本：分析师下调了目标价，但仍有上涨空间。
分类："""
# 输出：中性（或正面，取决于分析）
```

#### 技术 3：Chain-of-Thought（思维链）

让模型展示推理过程。

```python
prompt = """请一步一步思考，然后给出答案。

问题：小明有 100 元，他买了 3 本书，每本 25 元，又买了一杯咖啡 18 元。
他还剩多少钱？

让我们一步一步思考：
1. 买书花了：3 × 25 = 75 元
2. 买咖啡花了：18 元
3. 总共花了：75 + 18 = 93 元
4. 剩余：100 - 93 = 7 元

答案：小明还剩 7 元。"""
```

#### 技术 4：结构化输出

让模型输出 JSON 或其他结构化格式。

```python
prompt = """请分析以下股票，以 JSON 格式输出结果。

股票：贵州茅台（600519）
当前价格：1850 元
市盈率：30

输出格式：
{
    "stock_name": "股票名称",
    "current_price": 当前价格,
    "valuation": "低估/合理/高估",
    "risk_level": "低/中/高",
    "recommendation": "买入/持有/卖出",
    "reason": "分析原因"
}"""
```

#### 技术 5：Self-Consistency（自一致性）

多次采样，取多数票。

```python
def self_consistency(prompt: str, n_samples: int = 5) -> str:
    """多次采样，取最常见的答案"""
    from collections import Counter
    answers = []
    for _ in range(n_samples):
        response = call_llm(prompt, temperature=0.7)
        answers.append(extract_answer(response))
    # 多数投票
    most_common = Counter(answers).most_common(1)[0][0]
    return most_common
```

#### 技术 6：角色扮演

```python
prompt = """你是一位有 20 年经验的 A 股投资分析师，擅长技术分析和基本面分析。
你的风格是严谨、客观、数据驱动，从不给出没有依据的建议。

用户问题：茅台现在值得投资吗？

请从以下角度分析：
1. 基本面（财务数据、行业地位）
2. 技术面（近期走势、关键价位）
3. 风险提示
4. 你的建议（明确、可操作）"""
```

### 3.3 Prompt 设计 10 条黄金法则

```
1. 明确具体 — 不要说"分析一下"，要说"从财务、技术、情绪三个角度分析"
2. 提供上下文 — 给模型足够的背景信息
3. 指定输出格式 — JSON/Markdown/表格/纯文本
4. 设定约束 — 字数、语言、范围、语气
5. 使用分隔符 — 用 ``` """ --- ### 等分隔不同部分
6. 给出示例 — Few-shot 比 Zero-shot 更稳定
7. 要求推理 — "请一步一步思考"比直接要答案更准
8. 否定不如肯定 — 说"用专业术语"比"不要用口语"好
9. 迭代优化 — Prompt 不是写一次就完美的
10. 版本管理 — 记录每次修改和效果
```

### 3.4 常见 Prompt 反模式

```
❌ 太模糊：  "分析一下这个公司"
✅ 改进：    "从营收增长、利润率、现金流三个角度分析腾讯 2024 年财报"

❌ 太长：    3000 字的 system prompt
✅ 改进：    精简到 500 字以内，只保留核心指令

❌ 矛盾：    "请简洁回答，但要包含所有细节"
✅ 改进：    "请在 200 字以内回答，重点列出 3 个关键点"

❌ 过度约束：太多限制导致模型无法正常发挥
✅ 改进：    只约束必要的部分，留出灵活空间

❌ 忽略模型能力：让 LLM 做精确计算
✅ 改进：    用工具做计算，让 LLM 做分析和判断
```

---

## 第 4 章：LLM API 完整对接

### 4.1 Claude API（Anthropic）

```python
"""
Claude API 完整教程
pip install anthropic
"""
import anthropic

client = anthropic.Anthropic()  # 从环境变量 ANTHROPIC_API_KEY 读取

# ---- 基础调用 ----
response = client.messages.create(
    model="claude-sonnet-4-20250514",
    max_tokens=1024,
    system="你是一个专业的投资分析助手。",
    messages=[
        {"role": "user", "content": "什么是市盈率？"}
    ]
)
print(response.content[0].text)

# ---- 流式输出 ----
with client.messages.stream(
    model="claude-sonnet-4-20250514",
    max_tokens=1024,
    messages=[{"role": "user", "content": "解释 MACD 指标"}],
) as stream:
    for text in stream.text_stream:
        print(text, end="", flush=True)

# ---- 多轮对话 ----
messages = []
while True:
    user_input = input("你: ")
    messages.append({"role": "user", "content": user_input})

    response = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=2048,
        system="你是投资分析助手。",
        messages=messages,
    )
    reply = response.content[0].text
    messages.append({"role": "assistant", "content": reply})
    print(f"Claude: {reply}")

# ---- 错误处理 ----
try:
    response = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=1024,
        messages=[{"role": "user", "content": "hello"}],
    )
except anthropic.RateLimitError:
    print("速率限制，请稍后重试")
except anthropic.APIError as e:
    print(f"API 错误: {e}")
except anthropic.AuthenticationError:
    print("API Key 无效")
```

### 4.2 OpenAI API

```python
"""
OpenAI API 完整教程
pip install openai
"""
from openai import OpenAI

client = OpenAI()  # 从环境变量 OPENAI_API_KEY 读取

# ---- 基础调用 ----
response = client.chat.completions.create(
    model="gpt-4o",
    messages=[
        {"role": "system", "content": "你是一个投资分析助手。"},
        {"role": "user", "content": "什么是市盈率？"}
    ],
    max_tokens=1024,
    temperature=0.7,
)
print(response.choices[0].message.content)

# ---- 流式输出 ----
stream = client.chat.completions.create(
    model="gpt-4o",
    messages=[{"role": "user", "content": "解释 MACD"}],
    stream=True,
)
for chunk in stream:
    if chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)

# ---- 结构化输出（JSON mode）----
response = client.chat.completions.create(
    model="gpt-4o",
    messages=[
        {"role": "user", "content": "分析茅台，以 JSON 格式输出"}
    ],
    response_format={"type": "json_object"},
)
print(response.choices[0].message.content)
```

### 4.3 DeepSeek API（兼容 OpenAI 格式）

```python
"""
DeepSeek API — 兼容 OpenAI 格式
pip install openai  # 用同一个 SDK
"""
from openai import OpenAI

client = OpenAI(
    api_key="your-deepseek-key",
    base_url="https://api.deepseek.com/v1",
)

# 用法和 OpenAI 完全一样
response = client.chat.completions.create(
    model="deepseek-chat",
    messages=[
        {"role": "system", "content": "你是投资分析助手。"},
        {"role": "user", "content": "什么是市盈率？"}
    ],
    max_tokens=1024,
)
print(response.choices[0].message.content)
```

### 4.4 LiteLLM 统一调用

```python
"""
LiteLLM — 一个接口调所有 Provider
pip install litellm
"""
import litellm

# Claude
response = litellm.completion(
    model="anthropic/claude-sonnet-4-20250514",
    messages=[{"role": "user", "content": "你好"}],
)
print(response.choices[0].message.content)

# OpenAI
response = litellm.completion(
    model="gpt-4o",
    messages=[{"role": "user", "content": "你好"}],
)

# DeepSeek
response = litellm.completion(
    model="deepseek/deepseek-chat",
    messages=[{"role": "user", "content": "你好"}],
)

# 流式
response = litellm.completion(
    model="anthropic/claude-sonnet-4-20250514",
    messages=[{"role": "user", "content": "你好"}],
    stream=True,
)
for chunk in response:
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

---

## 第 5 章：Token 经济学

### 5.1 主流模型价格对比（2025-2026）

| 模型 | 输入 ($/1M token) | 输出 ($/1M token) | Context Window | 特点 |
|------|-------------------|-------------------|----------------|------|
| Claude Opus 4 | 15 | 75 | 200K | 最强推理 |
| Claude Sonnet 4 | 3 | 15 | 200K | 性价比之王 |
| Claude Haiku 4.5 | 1 | 5 | 200K | 快速便宜 |
| GPT-4o | 2.5 | 10 | 128K | 通用能力强 |
| GPT-4o-mini | 0.15 | 0.6 | 128K | 超高性价比 |
| DeepSeek Chat | 0.14 | 0.28 | 64K | 最便宜 |

### 5.2 降低成本的 8 种策略

```
1. 选对模型 — 简单任务用小模型（Haiku/GPT-4o-mini）
2. Prompt Caching — 缓存重复的 system prompt（Claude 支持）
3. 压缩上下文 — 只发送必要的历史消息
4. 限制输出 — 设置合理的 max_tokens
5. 批处理 — 合并多个小请求
6. 缓存结果 — 相同查询不重复调用
7. 异步处理 — 非实时任务用更便宜的模型
8. 监控用量 — 实时追踪 token 消耗
```

### 5.3 Token 用量追踪器

```python
class TokenTracker:
    """Token 用量追踪器"""

    PRICING = {
        "claude-sonnet-4-20250514": {"input": 3.0, "output": 15.0},
        "claude-haiku-4-5-20251001": {"input": 1.0, "output": 5.0},
        "gpt-4o": {"input": 2.5, "output": 10.0},
        "gpt-4o-mini": {"input": 0.15, "output": 0.6},
        "deepseek-chat": {"input": 0.14, "output": 0.28},
    }

    def __init__(self):
        self.calls = []

    def record(self, model: str, input_tokens: int, output_tokens: int):
        pricing = self.PRICING.get(model, {"input": 0, "output": 0})
        cost = (
            input_tokens * pricing["input"] / 1_000_000 +
            output_tokens * pricing["output"] / 1_000_000
        )
        self.calls.append({
            "model": model,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cost": cost,
        })

    def report(self):
        total_in = sum(c["input_tokens"] for c in self.calls)
        total_out = sum(c["output_tokens"] for c in self.calls)
        total_cost = sum(c["cost"] for c in self.calls)
        print(f"调用次数: {len(self.calls)}")
        print(f"输入 Token: {total_in:,}")
        print(f"输出 Token: {total_out:,}")
        print(f"总成本: ${total_cost:.4f}")
```

---

## 第 6 章：pi-agent 源码对照

### 6.1 packages/ai 的多 Provider 抽象

pi-agent 用三层架构统一了 40+ 个 LLM Provider：

```
Models（注册表）
├── Provider（Anthropic / OpenAI / Google / ...）
│   ├── Model（claude-sonnet / gpt-4o / ...）
│   ├── auth（API Key / OAuth）
│   └── stream() → ProviderStreams
│       ├── stream() — 完整流式
│       ├── streamSimple() — 简单流式
│       └── 流式事件：text_delta / thinking_delta / toolcall_delta
```

### 6.2 对比我们的 API 调用

| 方面 | 我们的代码 | pi-agent |
|------|-----------|----------|
| 调用方式 | 直接用 SDK | 统一 ProviderStreams 接口 |
| 多 Provider | 分别写代码 | Models 注册表统一调度 |
| Auth | 环境变量 | CredentialStore 持久化 |
| 流式 | 每个 SDK 不同 | 统一事件流 |
| 加载 | 启动时全加载 | lazyApi 按需加载 |
| 模型信息 | 硬编码 | 自动生成 models.generated.ts |

### 6.3 核心启发

pi-agent 的设计告诉我们：
1. **抽象层很重要** — 统一接口后，换 Provider 只改配置
2. **懒加载节省资源** — 只在需要时才加载 Provider 模块
3. **事件驱动是好模式** — 流式事件让 UI 可以实时更新
4. **类型安全不能少** — TypeBox 保证运行时和编译时一致

---

## 阶段项目指引

### 项目 1：01-api-playground

**目标**：调通 3 个 Provider，统一封装。

**功能要求**：
- [ ] 调通 Claude API（基础 + 流式）
- [ ] 调通 OpenAI API（基础 + 流式）
- [ ] 调通 DeepSeek API（基础 + 流式）
- [ ] 统一封装：一个函数调 3 个 Provider
- [ ] Token 计数和成本计算
- [ ] 交互式 CLI

### 项目 2：02-prompt-lab

**目标**：10 个 Prompt 实验。

**实验清单**：
- [ ] 实验 1：Zero-shot vs Few-shot 对比
- [ ] 实验 2：CoT 提升推理准确率
- [ ] 实验 3：结构化输出（JSON）
- [ ] 实验 4：角色扮演效果对比
- [ ] 实验 5：Prompt 长度 vs 质量
- [ ] 实验 6：温度参数影响
- [ ] 实验 7：中文 vs 英文 Prompt
- [ ] 实验 8：系统提示设计
- [ ] 实验 9：多轮对话管理
- [ ] 实验 10：错误处理和重试

---

## 阶段总结 Checklist

- [ ] 理解 Transformer 注意力机制的直觉
- [ ] 理解 Token 概念和中文 Token 差异
- [ ] 掌握 6 种 Prompt Engineering 技术
- [ ] 掌握 Prompt 设计黄金法则
- [ ] 调通 Claude / OpenAI / DeepSeek API
- [ ] 理解 Token 计价和成本控制
- [ ] 完成 api-playground 项目
- [ ] 完成 prompt-lab 项目
