# AI Agent 开发常见问题 (FAQ)

> 汇集 AI Agent 工程师学习和实践中最高频遇到的问题与解答。
> 覆盖 LLM、Prompt Engineering、Function Calling、Agent Loop、RAG、多 Agent、生产部署等领域。

---

## 目录

1. [LLM 基础问题](#1-llm-基础问题)
2. [Prompt Engineering](#2-prompt-engineering)
3. [Function Calling / Tool Use](#3-function-calling--tool-use)
4. [Agent Loop](#4-agent-loop)
5. [RAG (检索增强生成)](#5-rag-检索增强生成)
6. [多 Agent 系统](#6-多-agent-系统)
7. [生产部署与运维](#7-生产部署与运维)
8. [学习与职业](#8-学习与职业)

---

## 1. LLM 基础问题

### Q1: LLM 的"幻觉"是怎么回事？如何应对？

**A**: 幻觉 (Hallucination) 指模型生成看似合理但实际不正确的信息。这是 LLM 本质特性——它基于概率预测下一个 token，而非"理解"事实。

**应对策略**:
- **RAG**: 用检索到的真实文档约束生成
- **工具调用**: 让模型通过工具获取实时数据而非凭记忆回答
- **自一致性检查**: 多次生成，交叉验证结果
- **限定回答范围**: 系统提示词中要求"不确定时说不知道"
- **结构化输出**: 用 JSON schema 约束输出格式，减少自由发挥

### Q2: Context Window 和 Context Length 有什么区别？

**A**: 两者常互换使用，都指模型单次请求能处理的最大 token 数。Context Window 更精确地指"窗口"概念——包含输入 (prompt + history) 和输出 (completion) 的总长度。例如 Claude Sonnet 4 的 200K context window 意味着输入 + 输出合计不能超过 200K tokens。

### Q3: 如何选择模型？什么场景用大模型，什么场景用小模型？

**A**: 按任务复杂度分层选择:

| 场景 | 推荐模型层级 | 示例 |
|------|-------------|------|
| 简单分类/提取 | 小模型 (Haiku, GPT-4o-mini) | 情感分析、实体提取 |
| 通用对话/Agent | 中等模型 (Sonnet, GPT-4o) | 日常 Agent 任务 |
| 复杂推理/代码 | 大模型 (Opus, o3) | 架构设计、数学证明 |
| 超长文档 | 大上下文模型 (Gemini) | 整本书分析 |

**核心原则**: 先用小模型验证流程，再按需升级。小模型能搞定的事不要用大模型。

### Q4: temperature=0 就是确定性输出吗？

**A**: 大部分情况下是，但不完全保证。temperature=0 使模型始终选择概率最高的 token，但浮点精度差异、并行计算等因素可能导致微小差异。如果需要 100% 可复现，还需设置 `seed` 参数 (OpenAI 支持)。对于 Agent 流程测试，建议 temperature=0 + seed。

### Q5: 上下文太长怎么办？

**A**: 多种策略组合使用:
1. **摘要压缩**: 定期将长对话历史压缩为摘要
2. **滑动窗口**: 只保留最近 N 轮对话
3. **RAG 选择性加载**: 只检索相关上下文，不全部塞入
4. **长上下文模型**: 使用 Gemini 等支持 1M tokens 的模型
5. **分块处理**: 将大任务拆分为多个子任务

### Q6: token 和字符的换算关系？

**A**: 粗略估算:
- **英文**: 1 token ~= 4 个字符 ~= 0.75 个单词
- **中文**: 1 个汉字 ~= 1.5-2 个 tokens
- **代码**: 1 token ~= 3-4 个字符 (关键字、符号单独算)

精确计数需使用 tiktoken (OpenAI) 或 Anthropic 的 count_tokens API。

### Q7: 同一个 prompt 为什么每次结果不同？

**A**: LLM 每次推理都是概率采样过程。即使 temperature=0，不同批次的浮点计算也可能有微小差异。影响因素:
- `temperature` 越高越随机
- `top_p` 限制采样范围
- 不同模型版本行为可能变化
- 并行推理的浮点精度差异

### Q8: 批量 API 和实时 API 有什么区别？

**A**: 
- **实时 API**: 同步请求-响应，延迟低 (秒级)，适合用户交互
- **批量 API**: 异步处理大量请求，延迟高 (分钟-小时级)，价格更低 (OpenAI 批量 API 打 5 折)
- **适用场景**: 批量 API 适合离线数据处理、评估、大规模标注等非实时任务

### Q9: 系统提示词 (System Prompt) 有多大作用？

**A**: 作用非常大，是控制 LLM 行为的首要手段:
- 设定角色、语气、输出格式
- 提供背景知识和约束条件
- 定义工具使用规则
- 但不要期望系统提示词能 100% 约束模型——某些边界情况仍需代码层面的校验

### Q10: 如何评估 LLM 输出质量？

**A**: 常用评估方法:
- **自动指标**: BLEU、ROUGE (翻译/摘要)、准确率 (分类)
- **LLM-as-Judge**: 用另一个 LLM 评分
- **人工评估**: 金标准但成本高
- **A/B 测试**: 实际用户场景中对比
- **回归测试**: 维护测试用例集，每次更新后检查

---

## 2. Prompt Engineering

### Q11: 为什么我的 prompt 不起作用？

**A**: 常见原因:
1. **指令模糊**: "帮我写代码" → 改为 "用 Python 写一个读取 CSV 并计算平均值的函数"
2. **缺少上下文**: 模型不知道你的项目背景
3. **格式不明确**: 没说清楚要什么格式的输出
4. **任务过于复杂**: 一个 prompt 要做太多事，应拆解
5. **矛盾指令**: 前后要求不一致

### Q12: Few-shot 和 Zero-shot 哪个好？

**A**: 取决于任务:
- **Zero-shot**: 模型已经很擅长的任务 (翻译、摘要、分类)
- **Few-shot**: 特定格式、特定领域、模型不常见的任务
- **One-shot**: 给一个好例子通常就够

**关键**: Few-shot 的例子质量比数量重要。3 个高质量例子 > 10 个低质量例子。

### Q13: Chain-of-Thought (CoT) 什么时候用？

**A**: CoT 适用于需要多步推理的任务:
- 数学计算
- 逻辑推理
- 代码调试
- 复杂决策

**不需要 CoT 的场景**: 简单分类、实体提取、格式转换——加 CoT 反而浪费 token。

**用法**: 简单加一句"让我们一步一步思考"或在例子中展示推理过程。

### Q14: 如何让 LLM 输出稳定的 JSON？

**A**: 多重保障:
1. **系统提示词**: 明确要求输出 JSON，给出格式示例
2. **response_format**: 使用 API 的 JSON mode 或 Structured Output
3. **Pydantic 校验**: 代码层面解析和验证
4. **重试逻辑**: JSON 解析失败时重新请求
5. **提取技巧**: 从 markdown 代码块中提取 JSON (`json.loads(re.search(r'\{.*\}', text, re.DOTALL).group())`)

### Q15: Prompt 的长度有影响吗？

**A**: 有，多方面影响:
- **成本**: 按 token 计费，prompt 越长越贵
- **延迟**: 处理更多 token 需要更长时间
- **注意力分散**: 过长的 prompt 可能导致模型忽略中间部分 ("Lost in the Middle" 问题)
- **最佳实践**: 把最重要的信息放在开头和结尾

### Q16: 如何调试效果不好的 prompt？

**A**: 系统化调试流程:
1. **明确失败案例**: 收集具体的失败输出
2. **分析原因**: 是指令不清、上下文不足、还是格式问题
3. **逐一修改**: 每次只改一个变量，观察效果
4. **添加约束**: "不要做 X"比"做 Y"更明确
5. **迭代测试**: 在测试集上验证，不只看单个案例

### Q17: 系统提示词有什么最佳实践？

**A**: 
- 开头声明角色和核心目标
- 用编号列出具体规则
- 给出输入输出示例
- 明确禁止行为
- 使用 XML 标签或 markdown 分隔不同部分
- 控制长度: 通常 200-2000 tokens 足够

### Q18: 如何处理多语言场景？

**A**: 
- 主流模型 (Claude, GPT-4o) 多语言能力都很强
- 在系统提示词中指定输出语言
- Few-shot 例子用目标语言
- 对中文场景，明确要求"用中文回答"

### Q19: ReAct 模式和普通 CoT 有什么区别？

**A**: 
- **CoT**: 纯推理链，模型只"想"不"做"
- **ReAct**: 推理 + 行动交织，模型可以调用工具、获取外部信息
- ReAct 更适合 Agent 场景，因为它允许模型在推理过程中获取实时信息

### Q20: 如何构建可复用的 prompt 模板？

**A**: 
```python
# 使用 Jinja2 模板
from jinja2 import Template

template = Template("""
你是一个{{ role }}。

任务: {{ task }}

输出格式:
{% for field in output_fields %}
- {{ field }}
{% endfor %}

{% if examples %}
示例:
{% for ex in examples %}
输入: {{ ex.input }}
输出: {{ ex.output }}
{% endfor %}
{% endif %}
""")

prompt = template.render(
    role="代码审查员",
    task="审查以下 Python 代码",
    output_fields=["问题列表", "改进建议", "评分(1-10)"],
    examples=[{"input": "def add(a,b): return a+b", "output": "..."}]
)
```

---

## 3. Function Calling / Tool Use

### Q21: Function Calling 和 Tool Use 是一回事吗？

**A**: 本质相同，不同厂商的叫法不同:
- **OpenAI**: Function Calling
- **Anthropic**: Tool Use
- **Google**: Function Calling

都是让 LLM 根据用户需求决定调用哪个外部函数，并传入正确参数。

### Q22: 工具调用失败怎么处理？

**A**: 常见失败场景和处理:
```python
try:
    result = execute_tool(tool_name, tool_input)
except ToolNotFoundError:
    # 告诉模型这个工具不存在
    error_msg = f"工具 '{tool_name}' 不存在。可用工具: {available_tools}"
except ToolInputError as e:
    # 参数格式错误，让模型修正
    error_msg = f"参数错误: {e}。请检查参数格式。"
except ToolTimeoutError:
    error_msg = f"工具 '{tool_name}' 执行超时，请稍后重试。"
except Exception as e:
    error_msg = f"工具执行异常: {e}"

# 将错误信息返回给模型，让它自行修正
messages.append({"role": "tool", "content": error_msg})
```

### Q23: 工具的 JSON Schema 怎么写才好？

**A**: 关键原则:
1. **description 要详细**: 这是模型选择和使用工具的依据
2. **参数名要语义化**: `city` 比 `p1` 好
3. **加 enum 约束**: 有限选项时用 enum
4. **标记 required**: 必填参数必须标注
5. **不要过度嵌套**: 复杂 schema 模型容易出错

```python
# 好的 schema
{
    "name": "search_documents",
    "description": "在知识库中搜索文档。当用户询问事实性问题时使用此工具。",
    "input_schema": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "搜索查询，应为关键词或短语，不要写完整句子"
            },
            "top_k": {
                "type": "integer",
                "description": "返回结果数量，默认5",
                "default": 5
            },
            "source": {
                "type": "string",
                "enum": ["wiki", "docs", "all"],
                "description": "搜索范围"
            }
        },
        "required": ["query"]
    }
}
```

### Q24: 并行工具调用 vs 顺序工具调用？

**A**: 
- **并行 (Parallel Tool Use)**: 模型一次返回多个工具调用，互不依赖时可同时执行
  - 优点: 减少往返次数，提高效率
  - 适用: "搜索天气" + "搜索新闻" (两个独立查询)
- **顺序 (Sequential)**: 一个工具的结果是另一个的输入
  - 适用: "搜索文档" → "读取文档详情" (依赖关系)

**Claude 和 OpenAI 都支持并行工具调用**。实现时需要检查返回的 tool_calls 数量。

### Q25: 模型不调用工具怎么办？

**A**: 多种策略:
1. **优化工具描述**: 让 description 更明确地说明使用场景
2. **tool_choice 强制**: 设置为 `"any"` 或指定具体工具名
3. **系统提示词**: 明确指示何时使用工具
4. **简化工具数量**: 工具太多时模型选择困难，保持 5-15 个以内
5. **示例引导**: 在 system prompt 中给出工具调用的示例

### Q26: 如何安全地执行 LLM 生成的代码/工具调用？

**A**: 安全原则:
- **沙箱执行**: Docker 容器或 WebAssembly 沙箱
- **权限最小化**: 工具只拥有必要的权限
- **输入校验**: 验证工具参数，防止注入
- **执行超时**: 设置最大执行时间
- **资源限制**: 限制内存、CPU、网络访问
- **人工审批**: 敏感操作 (删文件、发邮件) 需要用户确认

---

## 4. Agent Loop

### Q27: Agent Loop 的基本结构是什么？

**A**: 
```
1. 接收用户输入
2. 添加到消息历史
3. 循环:
   a. 调用 LLM (带工具定义)
   b. 如果 stop_reason == "end_turn" → 返回最终回复
   c. 如果 stop_reason == "tool_use" → 执行工具
   d. 将工具结果添加到消息历史
   e. 继续循环 (回到步骤 a)
```

### Q28: 如何防止 Agent 无限循环？

**A**: 多重防护:
1. **最大循环次数**: 设置上限 (如 20 轮)
2. **重复检测**: 如果连续 N 轮调用相同工具且参数相同，强制停止
3. **成本限制**: 累计 token 超过阈值时停止
4. **超时**: 整体执行时间限制
5. **模型自我纠正**: 在系统提示词中要求模型在无法完成时明确说明

```python
MAX_ITERATIONS = 20
MAX_TOKENS = 100_000

for i in range(MAX_ITERATIONS):
    response = call_llm(messages)
    if response.stop_reason == "end_turn":
        break
    # ... 执行工具 ...
    if total_tokens > MAX_TOKENS:
        messages.append({"role": "user", "content": "请总结当前进展并结束。"})
```

### Q29: Agent 的状态如何管理？

**A**: 常见状态管理方式:
- **消息列表**: 最简单的状态，就是完整的对话历史
- **摘要压缩**: 定期将历史压缩为摘要，减少上下文占用
- **外部状态存储**: 关键信息存到数据库或文件
- **Scratchpad**: 模型的工作区，记录中间推理结果
- **检查点**: 保存 Agent 执行状态，支持中断恢复

### Q30: 如何处理 Agent 执行中的错误？

**A**: 分层错误处理:
1. **工具层**: 工具返回错误信息给模型，让它自行修正
2. **循环层**: 捕获异常，决定重试还是中断
3. **会话层**: 整体超时或成本超限的兜底处理
4. **用户层**: 无法自动恢复时通知用户

### Q31: Agent 执行慢怎么优化？

**A**: 
- **减少 LLM 调用次数**: 合并多个小步骤
- **并行工具执行**: 互不依赖的工具同时运行
- **选择更快的模型**: 非关键步骤用小模型
- **缓存**: 相同查询的结果缓存
- **流式输出**: 让用户先看到部分结果
- **预测执行**: 在等待 LLM 响应时预加载可能需要的资源

---

## 5. RAG (检索增强生成)

### Q32: RAG 和微调 (Fine-tuning) 什么时候用哪个？

**A**: 
| 维度 | RAG | 微调 |
|------|-----|------|
| 知识更新 | 实时更新，改文档即可 | 需要重新训练 |
| 成本 | 低 (无需 GPU 训练) | 高 (需要训练资源) |
| 适用场景 | 知识密集型问答 | 特定风格/格式/领域 |
| 幻觉控制 | 好 (有明确来源) | 一般 |
| 上下文长度 | 受限于 context window | 知识内化到参数 |

**最佳实践**: 先用 RAG，不够再考虑微调。两者也可以结合。

### Q33: 文档分块 (Chunking) 策略怎么选？

**A**: 常见策略:
1. **固定大小分块**: 500-1000 tokens 一块，简单高效
2. **语义分块**: 按段落、章节等自然边界分
3. **递归分块**: 先按大块分，大块超限再细分
4. **重叠分块**: 相邻块之间有 10-20% 重叠，避免切断上下文

**推荐**: 从 LangChain 的 `RecursiveCharacterTextSplitter` 开始，chunk_size=500-1000，overlap=50-100。

### Q34: Embedding 模型怎么选？

**A**: 
- **通用场景**: OpenAI `text-embedding-3-small` (性价比最高)
- **高质量**: OpenAI `text-embedding-3-large` 或 Cohere `embed-v3`
- **开源本地**: `bge-large-zh-v1.5` (中文优化)、`e5-large-v2`
- **多语言**: `multilingual-e5-large`

**评估方法**: 在你的数据上测试 MTEB 排行榜前几名，选效果最好的。

### Q35: 检索质量不好怎么办？

**A**: 排查和优化:
1. **查询改写**: 用 LLM 将用户问题改写为更好的搜索查询
2. **混合检索**: 同时用向量检索 + 关键词检索 (BM25)，取并集
3. **重排序 (Reranking)**: 用 Cross-Encoder 对检索结果重新排序
4. **元数据过滤**: 按来源、时间、类别等过滤
5. **分块优化**: 调整 chunk size，太大信息不聚焦，太小缺乏上下文
6. **HyDE**: 先让 LLM 生成假设性回答，用回答做检索

### Q36: 向量数据库怎么选？

**A**: 
| 场景 | 推荐 |
|------|------|
| 快速原型 | ChromaDB (嵌入式，零配置) |
| 生产级 | Qdrant / Weaviate / Pinecone |
| 大规模 | Milvus / pgvector |
| 本地离线 | ChromaDB / FAISS |

### Q37: RAG 的评估指标有哪些？

**A**: 
- **检索质量**: Recall@K (前 K 个结果中包含正确答案的比例)、MRR
- **生成质量**: Faithfulness (回答是否忠于检索到的内容)、Relevance (回答是否切题)
- **端到端**: RAGAS 框架提供自动评估 (Context Recall、Faithfulness、Answer Relevancy)
- **人工评估**: 抽样检查回答准确性

### Q38: Advanced RAG 有什么技巧？

**A**: 
1. **Query Transformation**: 多查询、假设文档嵌入 (HyDE)、分解子问题
2. **Routing**: 根据问题类型选择不同的检索策略
3. **Self-RAG**: 模型自己判断是否需要检索、检索结果是否相关
4. **Corrective RAG**: 检索后评估相关性，不相关则重新检索或使用网络搜索
5. **Graph RAG**: 结合知识图谱进行结构化推理
6. **Agentic RAG**: Agent 决定何时检索、检索什么、如何组合多个来源

---

## 6. 多 Agent 系统

### Q39: 什么时候需要多 Agent？

**A**: 适合多 Agent 的场景:
- 任务需要多种专业能力 (编码 + 测试 + 部署)
- 需要对抗性检查 (写代码 vs 审代码)
- 任务可并行分解
- 需要模拟多方对话 (辩论、协商)

**不需要多 Agent 的场景**: 单一明确的任务——单 Agent + 好的工具通常就够了。

### Q40: 多 Agent 如何通信？

**A**: 常见模式:
1. **消息传递**: Agent 间通过结构化消息通信
2. **共享黑板**: 共享状态空间，Agent 读写公共数据
3. **层级委派**: Manager Agent 分配任务给 Worker Agent
4. **发布-订阅**: 事件驱动，Agent 订阅感兴趣的事件

### Q41: 多 Agent 的开销如何控制？

**A**: 
- 每个 Agent 调用都是一个 LLM 请求，成本和延迟线性增长
- 优化: 用小模型做简单 Agent，大模型做复杂 Agent
- 减少不必要的 Agent 间通信轮次
- 缓存 Agent 的中间结果
- 评估: 是否真的需要多 Agent？单 Agent + 更多工具可能更高效

---

## 7. 生产部署与运维

### Q42: Agent 上线需要考虑哪些安全问题？

**A**: 
1. **Prompt Injection**: 用户输入可能包含恶意指令
   - 防御: 输入清洗、系统提示词加固、分隔符隔离用户输入
2. **工具权限**: Agent 不应拥有超出需要的权限
   - 防御: 最小权限原则、沙箱执行
3. **数据泄露**: 模型可能在输出中暴露敏感信息
   - 防御: 输出过滤、PII 检测
4. **成本失控**: 恶意用户可能故意消耗大量 token
   - 防御: 请求限流、成本上限
5. **Rate Limit**: API 提供商的限流

### Q43: 如何监控 Agent 系统？

**A**: 关键监控指标:
- **延迟**: P50/P95/P99 响应时间
- **成功率**: 请求成功率、工具调用成功率
- **Token 用量**: 每次请求的 token 消耗
- **成本**: 每日/每周 API 费用
- **工具调用**: 各工具的使用频率和失败率
- **循环次数**: Agent 平均循环次数

**工具**: LangSmith、Langfuse、Helicone、自建日志系统。

### Q44: 如何控制 LLM API 成本？

**A**: 
1. **模型分层**: 简单任务用小模型
2. **缓存**: 相同输入的缓存响应 (Semantic Cache)
3. **Prompt 压缩**: 减少冗余上下文
4. **最大 token 限制**: 设置合理的 max_tokens
5. **批量处理**: 使用 Batch API (价格减半)
6. **预算告警**: 设置每日/每月成本上限
7. **流式输出**: 不减少成本，但改善用户体验

### Q45: Agent 系统如何做测试？

**A**: 
1. **单元测试**: 工具函数的单元测试
2. **集成测试**: Agent + 工具的端到端测试
3. **Prompt 回归**: 维护测试用例集，prompt 修改后检查结果
4. **评估数据集**: 构建标准问答对，计算准确率
5. **红队测试**: 安全团队尝试突破 Agent 防线
6. **金丝雀发布**: 新版本先接少量流量

### Q46: 如何实现 Agent 的可观测性？

**A**: 
```python
# Trace 每次 Agent 执行的完整过程
{
    "trace_id": "abc-123",
    "user_input": "帮我查询天气",
    "steps": [
        {"type": "llm_call", "model": "claude-sonnet-4-20250514", "tokens": 500, "latency_ms": 1200},
        {"type": "tool_call", "tool": "get_weather", "input": {"city": "北京"}, "latency_ms": 300, "status": "success"},
        {"type": "llm_call", "model": "claude-sonnet-4-20250514", "tokens": 200, "latency_ms": 800},
    ],
    "total_tokens": 700,
    "total_latency_ms": 2300,
    "total_cost_usd": 0.003,
    "success": true
}
```

### Q47: 如何处理 API 限流 (Rate Limiting)？

**A**: 
1. **指数退避重试**: `wait_time = base * 2^attempt`
2. **请求队列**: 用队列控制并发请求数
3. **多 Key 轮询**: 多个 API Key 轮流使用
4. **本地缓存**: 减少重复请求
5. **模型 Fallback**: 主模型限流时切换到备用模型

---

## 8. 学习与职业

### Q48: 零基础学 AI Agent 需要多久？

**A**: 
- **有编程基础**: 2-4 周可以做出简单 Agent
- **需要补充的技能**: Python、API 调用、基本的 prompt engineering
- **不需要深入的**: 深度学习原理、模型训练 (除非做模型开发)
- **学习路径**: API 调用 → Prompt Engineering → Tool Use → Agent Loop → RAG → 多 Agent

### Q49: 应该先学 LangChain 还是直接用原生 API？

**A**: 建议**先学原生 API**:
- 原生 API 帮你理解底层原理
- LangChain 更新频繁，API 经常变化
- 自己实现 Agent Loop 能加深理解
- 之后再学 LangChain/LangGraph 可以更好地利用框架
- **类比**: 先学原生 SQL，再学 ORM

### Q50: 哪些框架值得学？

**A**: 按优先级:
1. **Anthropic SDK / OpenAI SDK**: 基础必须掌握
2. **LangGraph**: Agent 工作流编排的事实标准
3. **CrewAI / AutoGen**: 多 Agent 框架
4. **LlamaIndex**: RAG 专用框架
5. **LangChain**: 生态最完整但学习曲线较陡

### Q51: AI Agent 工程师的核心竞争力是什么？

**A**: 
- **系统设计能力**: 能设计可靠的 Agent 架构
- **Prompt Engineering**: 这是"编程语言"，写得好直接影响效果
- **工程实践**: 错误处理、监控、测试、成本控制
- **领域知识**: 结合特定领域的 Agent 更有价值
- **评估能力**: 知道如何衡量 Agent 的好坏

### Q52: 做什么项目最能展示 Agent 能力？

**A**: 推荐项目:
1. **个人知识库 Agent**: RAG + 工具调用 + 多轮对话
2. **代码 Agent**: 读代码、写代码、运行测试
3. **数据分析 Agent**: 自然语言查询数据库并可视化
4. **客服 Agent**: 多轮对话 + 知识检索 + 工单系统集成
5. **研究 Agent**: 自动搜索、阅读文献、生成报告

### Q53: 如何跟上 AI Agent 领域的快速发展？

**A**: 
- **核心信息源**: Anthropic Blog、OpenAI Blog、arXiv (每周扫)
- **社区**: Twitter/X 上关注 AI 领域 KOL
- **实践**: 每个新模型/工具发布后亲手试用
- **不要追所有热点**: 专注 Agent 方向，只关注相关的进展
- **写博客/笔记**: 输出是最好的学习方式

### Q54: 开源 Agent 项目有哪些值得阅读？

**A**: 
- **pi.dev**: 极简可嵌入 agent harness，4 层嵌入点
- **Open Interpreter**: 代码执行 Agent
- **AutoGPT / AgentGPT**: 自主 Agent 先驱
- **MetaGPT**: 多 Agent 软件开发
- **CrewAI**: 多 Agent 编排框架
- **LangGraph**: LangChain 生态的 Agent 框架

### Q55: AI Agent 领域的未来趋势？

**A**: (截至 2025 年中的观察)
1. **Agent 基础设施成熟**: 更好的工具协议 (MCP)、状态管理、可观测性
2. **多模态 Agent**: 不只处理文本，还能看图、听音频、操作 GUI
3. **Computer Use**: Agent 直接操作电脑界面
4. **企业级 Agent**: 生产环境中可靠运行的 Agent
5. **个人 Agent**: 每个人的 AI 助手，管理日常任务

---

> **提示**: 这些问题和答案基于 2025 年中的行业现状。AI 领域发展极快，具体技术细节可能会有变化，
> 但核心概念和设计原则是相对稳定的。建议结合实际项目实践来加深理解。
