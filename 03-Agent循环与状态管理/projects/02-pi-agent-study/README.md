# pi-agent 源码精读指南

> 从零理解一个生产级 Agent 是怎么设计和实现的。
> 源码位置：`~/github-clone/pi-agent/`
> 预计耗时：3 天（每天 3-4 小时）

---

## 为什么读 pi-agent

```
你写的 mini-agent：50 行，能跑，但只是 demo
pi-agent：20000+ 行，生产级，40+ Provider，扩展系统，沙箱化

读完它，你知道"生产级 Agent"和"demo Agent"的差距在哪。
```

---

## 阅读原则

### 1. 不要从头到尾读

```
错误：打开 packages/ai/src/index.ts，一行一行往下读
正确：按"层"读，每层读完写笔记再进下一层
```

### 2. 带着问题读

每读一个文件，问自己：
- 这个文件解决什么问题？
- 如果是我来写，我会怎么做？
- 他的做法和我的有什么不同？为什么？

### 3. 对照你的 mini-agent

你的 `mini-agent/main.py` 是理解 pi-agent 的钥匙。每读一段 pi-agent 代码，就找 mini-agent 中对应的实现做对比。

### 4. 先读类型，再读实现

```
先看 interface/type 定义 → 知道"有什么"
再看函数实现 → 知道"怎么做"
```

---

## 阅读路线图

```
第 1 天：LLM 抽象层 + Agent Loop（核心）
         ┌─────────────┐    ┌──────────────┐
         │ packages/ai  │ →  │ packages/agent│
         │ 类型+Provider│    │ Agent Loop   │
         └─────────────┘    └──────────────┘

第 2 天：Agent 类 + Harness + Session
         ┌──────────────┐    ┌──────────────┐
         │  Agent 类    │ →  │   Harness    │
         │  状态管理    │    │   会话感知   │
         └──────────────┘    └──────────────┘

第 3 天：应用层 + 协议层 + 写笔记
         ┌──────────────┐    ┌──────────────┐
         │ coding-agent │ →  │  protocol    │
         │  扩展系统    │    │  client/svr  │
         └──────────────┘    └──────────────┘
```

---

## 第 1 天：LLM 抽象层 + Agent Loop

### 1.1 先看项目结构（10 分钟）

```bash
cd ~/github-clone/pi-agent
ls packages/
# ai  agent  client  coding-agent  evals  protocol  server  session-backends  tui

# 看每个包的入口
for pkg in ai agent coding-agent tui; do
  echo "=== $pkg ==="
  head -20 packages/$pkg/src/index.ts
done
```

### 1.2 类型定义：packages/ai/src/types.ts（30 分钟）

**目标**：理解 LLM 层的类型系统

**看什么**：
1. 搜索 `interface Model` — LLM 模型的完整定义
2. 搜索 `interface Provider` — Provider 工厂的接口
3. 搜索 `interface ProviderStreams` — 统一的流式调用接口
4. 搜索 `type KnownApi` — 10 种 API 形态的联合类型

**对照你的代码**：
```
pi-agent 的 Model 接口有 20+ 个字段（id, name, api, cost, contextWindow...）
你的 mini-agent 只有一个 MODEL = "claude-sonnet-4-20250514" 字符串

启发：生产级系统需要丰富的模型元数据来支持智能路由
```

**记录**：
```markdown
### 设计决策 1：为什么需要 Model 接口？

**现象**：pi-agent 的 Model 接口有 id/name/api/cost/contextWindow/reasoning 等 20+ 字段

**问题**：为什么不直接用 model_id 字符串？

**分析**：（写你的理解）

**启发**：（对你的开发有什么启发）
```

### 1.3 类型定义：packages/agent/src/types.ts（30 分钟）

**目标**：理解 Agent 层的类型系统

**看什么**：
1. 搜索 `interface AgentMessage` — Agent 消息的完整定义
2. 搜索 `type AgentEvent` — Agent 事件的所有变体
3. 搜索 `interface AgentTool` — 工具的定义（比你写的复杂在哪）
4. 搜索 `interface AgentLoopConfig` — 循环配置

**重点对比**：

| 你的 mini-agent | pi-agent |
|----------------|----------|
| `messages: list[dict]` | `AgentMessage[]`（类型安全） |
| `tool_calls: list` | `AgentEvent` 事件流 |
| 硬编码 MODEL | `AgentLoopConfig` 可配置 |
| 无 beforeToolCall | 有完整的钩子系统 |

### 1.4 ⭐ Agent Loop：packages/agent/src/agent-loop.ts（2 小时）

**这是整个项目最重要的文件，精读。**

**第 1 遍：通读结构（20 分钟）**

```bash
# 看文件有多大
wc -l packages/agent/src/agent-loop.ts

# 看所有函数定义
grep -n "function \|async function \|export " packages/agent/src/agent-loop.ts
```

**第 2 遍：找 runLoop（40 分钟）**

```bash
# 搜索 runLoop 函数
grep -n "function runLoop\|async function runLoop" packages/agent/src/agent-loop.ts
```

**runLoop 是双层循环**：

```
runLoop()
├── 外层 while 循环
│   ├── 处理 follow-up 消息队列
│   │
│   └── 内层 while 循环
│       ├── 1. 注入 steering 消息
│       ├── 2. streamAssistantResponse() ← 调 LLM
│       ├── 3. 提取 toolCall
│       ├── 4. executeToolCalls()       ← 执行工具
│       ├── 5. 追加工具结果
│       ├── 6. prepareNextTurn()
│       ├── 7. shouldStopAfterTurn()    ← 终止判断
│       └── 8. getSteeringMessages()    ← 中途注入
│
└── 如果 followUpQueue 有消息 → 回到外层
```

**对照你的 mini-agent**：
```python
# 你的：单层循环
while True:
    response = call_llm(messages)
    if not tool_calls:
        break
    execute_tools(tool_calls)

# pi-agent：双层循环
# 外层处理 follow-up（对话结束后的新输入）
# 内层处理工具循环（一次对话内的多轮工具调用）
```

**记录**：为什么是双层而不是单层？

**第 3 遍：找 streamAssistantResponse（30 分钟）**

这个函数负责调用 LLM。看它：
1. 怎么做 `transformContext`（消息变换）
2. 怎么做 `convertToLlm`（转为 LLM 格式）
3. 怎么处理流式事件
4. 怎么处理错误

**第 4 遍：找 executeToolCalls（30 分钟）**

这个函数是工具执行的核心。看它的三阶段：

```
阶段 1: prepareToolCall()
  → 查找工具
  → 校验参数（TypeBox）
  → beforeToolCall 钩子（可阻断）

阶段 2: executePreparedToolCall()
  → tool.execute(args, updateCallback)
  → 流式更新

阶段 3: finalizeExecutedToolCall()
  → afterToolCall 钩子
  → 可覆盖结果/标记终止
```

**对照你的 mini-agent**：
```python
# 你的：直接执行
result = tool_func(**tc.input)

# pi-agent：三阶段
# prepare → 可以做权限检查、参数修正
# execute → 可以流式更新
# finalize → 可以覆盖结果、触发终止
```

**记录**：三阶段设计的价值是什么？

---

## 第 2 天：Agent 类 + Harness + Session

### 2.1 Agent 类：packages/agent/src/agent.ts（1.5 小时）

**目标**：理解有状态 Agent 的封装

**看什么**：

1. **MutableAgentState**（搜索这个关键词）
```
包含：systemPrompt, model, thinkingLevel, tools,
      messages, isStreaming, streamingMessage,
      pendingToolCalls, errorMessage
```

2. **消息队列**（搜索 `steeringQueue` 和 `followUpQueue`）
```
steering: 中途插入的指令（"换个方向分析"）
followUp: 对话结束后的新输入（"继续说说"）
两种队列都有 drainMode: "all" | "one-at-a-time"
```

3. **事件处理**（搜索 `processEvents`）
```
Agent Loop 发出的事件 → processEvents() → 更新状态 → 通知订阅者
```

**对照你的 mini-agent**：
```
pi-agent 的 Agent 类：
  - 状态管理（MutableAgentState）
  - 消息队列（steering + followUp）
  - 事件订阅（subscribe）
  - 取消能力（abort）

你的 mini-agent：
  - 状态？没有，messages 列表就是全部
  - 队列？没有
  - 事件？没有
  - 取消？没有

差距在这里。
```

### 2.2 Harness 系统：packages/agent/src/harness/（1.5 小时）

**目标**：理解会话感知层

**先看 types.ts**（10 分钟）：
```
FileSystem — 抽象文件系统（readTextFile, writeFile, listDir...）
Shell — 抽象 Shell（exec(command, options)）
ExecutionEnv — FileSystem + Shell
Skill — 从 SKILL.md 加载的技能
PromptTemplate — 带参数的 Prompt 模板
```

**再看 agent-harness.ts**（1 小时）：

搜索以下关键词：
1. `class AgentHarness` — 看它实现的接口
2. `session` — 看 Session 怎么被持有和操作
3. `compact` — 看上下文压缩怎么实现
4. `navigateTree` — 看树结构导航
5. `Result` — 看错误处理模式

**关键设计**：
```typescript
// pi-agent 用 Result<T,E> 而非 throw
type Result<T, E = Error> = { ok: true; value: T } | { ok: false; error: E }

// 你的 mini-agent 用 try/except
try:
    result = tool_func(**input)
except Exception as e:
    result = f"错误: {e}"

// Result 的好处：类型系统强制你处理错误，不会遗漏
```

### 2.3 Session 持久化（30 分钟）

搜索 `packages/agent/src/harness/` 中的 `Session` 相关代码。

**看什么**：
- JSONL 文件格式（每行一个 JSON 对象）
- 树结构（fork/branch/navigate）
- Entry 类型：SessionMessageEntry / CompactionEntry / BranchSummaryEntry

**对照你的 mini-agent**：
```
pi-agent: JSONL 持久化，支持分支/fork/恢复
你的: 无持久化，对话结束就没了
```

---

## 第 3 天：应用层 + 协议层 + 总结

### 3.1 扩展系统：packages/coding-agent/src/core/extensions/（1 小时）

**先看 types.ts**（30 分钟）：
```
搜索 ExtensionAPI — 看扩展能做什么：
  pi.on(event, handler)        — 30+ 事件类型
  pi.registerTool(tool)        — 自定义工具
  pi.registerCommand(name)     — 斜杠命令
  pi.registerShortcut(key)     — 快捷键
  pi.registerFlag(name)        — CLI flag
  pi.registerProvider(provider) — 自定义 Provider
```

**再看 runner.ts**（30 分钟）：
```
搜索 ExtensionRunner — 看扩展怎么绑定到 Agent 生命周期
```

### 3.2 内置工具：packages/coding-agent/src/core/tools/（30 分钟）

选一个工具精读，推荐 `bash.ts` 或 `edit.ts`：
- 看 `ToolDefinition` 的完整结构
- 看 `execute()` 函数的实现
- 看 `renderCall()` / `renderResult()` 怎么做 TUI 渲染
- 看 `file-mutation-queue.ts` 怎么串行化写入

### 3.3 协议层：packages/protocol/src/（30 分钟）

**快速浏览**：
1. `schemas.ts` — TypeBox schema 定义
2. `framing.ts` — 长度前缀帧编解码
3. `codec.ts` — CBOR 编解码

### 3.4 写总结笔记（1 小时）

回到这个目录，写你的精读笔记：
```
~/Documents/学习ing/AI-Agent工程师/03-Agent循环与状态管理/projects/02-pi-agent-study/
```

---

## 产出清单

完成后你应该有以下产出：

### 1. 架构图

```
画一张 ASCII 图，展示 pi-agent 的 4 层结构和每层的核心组件。
参考：appendices/C-pi-agent架构图.md
```

### 2. Agent Loop 流程图

```
画 runLoop() 的双层循环流程图，标注每一步的函数名。
```

### 3. 工具系统流程图

```
画三阶段工具执行的流程图：prepare → execute → finalize
标注每个阶段能做什么（钩子/校验/覆盖）
```

### 4. 10 个设计决策记录

用以下模板：

```markdown
### 决策 N：[标题]

**文件**：`packages/xxx/src/xxx.ts` 第 XX 行

**现象**：[看到了什么代码/设计]

**问题**：[为什么这么做？]

**我的做法**：[如果是我来写，我会怎么做]

**pi-agent 的做法**：[他怎么做的]

**差距**：[两种做法的差距是什么]

**启发**：[对我的 Agent 开发有什么启发]
```

### 5. 对比表

```markdown
| 特性 | mini-agent | pi-agent | 差距 |
|------|-----------|----------|------|
| 循环结构 | 单层 while | 双层 | ... |
| 工具执行 | 直接调用 | 三阶段 | ... |
| 错误处理 | try/except | Result<T,E> | ... |
| 状态管理 | messages 列表 | MutableAgentState | ... |
| 流式输出 | 简单 stream | 事件驱动 | ... |
| 会话持久化 | 无 | JSONL 树结构 | ... |
| 扩展系统 | 无 | 30+ 事件 | ... |
```

---

## 阅读技巧

### 快速定位代码

```bash
# 搜索函数定义
grep -rn "function runLoop" packages/agent/src/
grep -rn "class Agent " packages/agent/src/
grep -rn "interface Model" packages/ai/src/

# 搜索类型使用
grep -rn "AgentMessage" packages/agent/src/ | head -20

# 看文件结构
tree packages/agent/src/ -L 2
```

### 在 VS Code 中阅读

```bash
# 打开项目
code ~/github-clone/pi-agent

# Ctrl+P 搜索文件
# agent-loop.ts

# Ctrl+Shift+F 全局搜索
# runLoop

# F12 跳转到定义
# 点击任何函数名/类型名
```

### 遇到看不懂的代码

1. 先看上下文（前后 20 行）
2. 搜索这个变量/函数在其他地方怎么用的
3. 看 git blame 看提交信息
4. 实在看不懂就跳过，先抓主干

---

## 时间安排

| 时间 | 内容 | 产出 |
|------|------|------|
| **Day 1 上午** | ai/types.ts + agent/types.ts | 类型关系图 |
| **Day 1 下午** | agent-loop.ts 精读 | Agent Loop 流程图 |
| **Day 2 上午** | agent.ts Agent 类 | Agent 类笔记 |
| **Day 2 下午** | harness/ 系统 | Harness 笔记 |
| **Day 3 上午** | coding-agent 扩展系统 | 扩展系统笔记 |
| **Day 3 下午** | 写总结 + 对比表 | 完整精读文档 |

---

## 最后的话

```
读源码不是目的，理解设计决策才是。

每读一段代码，问自己：
  "如果我来设计这个系统，我会怎么做？"
  "他的做法比我的好在哪？"
  "这个设计决策背后的 trade-off 是什么？"

读完后，你应该能回答：
  ✅ 生产级 Agent 和 demo Agent 的核心差距是什么
  ✅ 为什么 pi-agent 要用双层循环
  ✅ 为什么工具执行要分三阶段
  ✅ 为什么需要 Result<T,E> 而非 try/except
  ✅ 扩展系统的 30+ 事件类型覆盖了什么场景
```
