# pi-agent 源码架构图解

> pi-agent 的 4 层嵌入式架构，从 LLM 抽象到完整应用。
> 源码位置：`~/github-clone/pi-agent`

---

## 项目总览

```
pi-agent (monorepo v0.83.0)
├── packages/ai            # LLM 多 Provider 抽象层
├── packages/agent         # Agent 运行时核心
├── packages/coding-agent  # 完整 Coding Agent 应用
├── packages/tui           # 终端 UI 框架
├── packages/protocol      # 线路协议（CBOR + 帧）
├── packages/client        # 协议客户端
├── packages/server        # 协议服务器
└── packages/evals         # 评估框架
```

**技术栈**：TypeScript / Node.js / Bun / TypeBox / CBOR / Husky / Biome

---

## 分层架构图

```
┌─────────────────────────────────────────────────────────┐
│                   应用层 (Application)                    │
│  packages/coding-agent + packages/tui                    │
│  ┌──────────────┐  ┌──────────────┐  ┌───────────────┐  │
│  │   CLI 入口    │  │  Extension   │  │   内置工具     │  │
│  │  4种运行模式  │  │  30+事件类型  │  │ bash/edit/... │  │
│  └──────────────┘  └──────────────┘  └───────────────┘  │
├─────────────────────────────────────────────────────────┤
│                   协议层 (Protocol)                       │
│  packages/protocol + packages/client + packages/server   │
│  ┌──────────────┐  ┌──────────────┐  ┌───────────────┐  │
│  │ CBOR 编解码  │  │  PiClient    │  │   PiServer    │  │
│  │ 长度前缀帧   │  │ Session Lease│  │ 连接状态机    │  │
│  └──────────────┘  └──────────────┘  └───────────────┘  │
├─────────────────────────────────────────────────────────┤
│                   Agent 运行时 (Runtime)                  │
│  packages/agent                                          │
│  ┌──────────────┐  ┌──────────────┐  ┌───────────────┐  │
│  │  Agent Loop  │  │  Agent 类    │  │  AgentHarness │  │
│  │  双层循环    │  │  状态管理    │  │  会话感知     │  │
│  └──────────────┘  └──────────────┘  └───────────────┘  │
│  ┌──────────────┐  ┌──────────────┐                      │
│  │  工具系统    │  │  Session     │                      │
│  │  三阶段执行  │  │  JSONL树结构 │                      │
│  └──────────────┘  └──────────────┘                      │
├─────────────────────────────────────────────────────────┤
│                   LLM 抽象层 (AI)                        │
│  packages/ai                                             │
│  ┌──────────────┐  ┌──────────────┐  ┌───────────────┐  │
│  │   Models     │  │   Provider   │  │  40+ Providers│  │
│  │   注册表     │  │   工厂       │  │  Claude/GPT/..│  │
│  └──────────────┘  └──────────────┘  └───────────────┘  │
│  ┌──────────────┐  ┌──────────────┐  ┌───────────────┐  │
│  │ ProviderStreams│ │ Auth 系统    │  │  懒加载       │  │
│  │ 统一事件流   │  │ Key + OAuth  │  │  lazyApi()    │  │
│  └──────────────┘  └──────────────┘  └───────────────┘  │
└─────────────────────────────────────────────────────────┘
```

---

## packages/ai — 多 Provider LLM 抽象

### 核心类型关系

```
Models (注册表)
  └── providers: Map<string, Provider>
        └── Provider<TApi>
              ├── id: string
              ├── name: string
              ├── auth: ProviderAuth
              ├── getModels(): Model[]
              └── stream() → ProviderStreams
                    ├── stream()      → AssistantMessageEventStream
                    ├── streamSimple() → AssistantMessageEventStream
                    └── fetchDeferred()

Model<Api>
  ├── id: string
  ├── name: string
  ├── api: KnownApi (10种API形态)
  ├── provider: string
  ├── reasoning: boolean
  ├── input: Modality[]
  ├── cost: CostPerMillion
  ├── contextWindow: number
  └── compat: PerApiCompat
```

### 10 种 API 形态

| API | Provider 示例 |
|-----|-------------|
| anthropic-messages | Claude |
| openai-completions | GPT-3.5/4 |
| openai-responses | GPT-4o |
| azure-openai-responses | Azure OpenAI |
| bedrock-converse-stream | AWS Bedrock |
| google-generative-ai | Gemini |
| google-vertex | Vertex AI |
| mistral-conversations | Mistral |
| openai-codex-responses | Codex |
| pi-messages | 自定义 |

### 流式事件类型

```
AssistantMessageEventStream 发出：
├── start               — 流开始
├── text_start/delta/end — 文本输出
├── thinking_start/delta/end — 思考过程
├── toolcall_start/delta/end — 工具调用
├── done                — 成功完成
└── error               — 错误
```

### 懒加载模式

```typescript
// lazyApi() — 按需加载 Provider 模块
const api = lazyApi("anthropic-messages")
// 不会立即加载模块，第一次调用 stream() 时才加载

// lazyStream() — 同步返回 stream，异步后台加载
const stream = lazyStream(model, context, options)
// stream 立即返回，auth 和模块加载在后台进行
// 如果加载失败，错误作为 stream 事件而非抛出异常
```

---

## packages/agent — Agent 运行时核心

### Agent Loop 双层循环

```
runLoop()
├── 外层循环 (Outer Loop)
│   ├── 处理 follow-up 消息队列
│   │
│   └── 内层循环 (Inner Loop)
│       ├── 1. 注入 steering 消息
│       ├── 2. streamAssistantResponse()
│       │   ├── transformContext() — 消息变换
│       │   ├── convertToLlm() — 转为 LLM 格式
│       │   ├── resolveAuth() — 解析 API Key
│       │   └── stream() — 调用 LLM
│       ├── 3. 提取 toolCall（content 中 type="tool_use"）
│       ├── 4. executeToolCalls()
│       │   ├── prepareToolCall() — 查工具、校验参数、beforeToolCall
│       │   ├── executePreparedToolCall() — 执行 + 流式更新
│       │   └── finalizeExecutedToolCall() — afterToolCall、覆盖结果
│       ├── 5. 追加工具结果到 context
│       ├── 6. prepareNextTurn() — 模型/上下文切换
│       ├── 7. shouldStopAfterTurn() — 早停判断
│       └── 8. getSteeringMessages() — 中途注入
│
└── 如果 getFollowUpMessages() 有消息 → 回到外层循环
```

### 工具执行三阶段

```
阶段 1: prepareToolCall()
├── 查找工具（从 tools Map）
├── validateToolArguments()（TypeBox schema 校验）
└── beforeToolCall 钩子（可阻断执行）

阶段 2: executePreparedToolCall()
├── tool.execute(args, updateCallback)
└── updateCallback → 流式更新工具状态

阶段 3: finalizeExecutedToolCall()
├── afterToolCall 钩子
└── 可覆盖 content / details / isError / terminate
```

### Agent 类状态

```
Agent
├── state: MutableAgentState
│   ├── systemPrompt: string
│   ├── model: string
│   ├── thinkingLevel: string
│   ├── tools: Map<string, Tool>
│   ├── messages: AgentMessage[]
│   ├── isStreaming: boolean
│   ├── streamingMessage: AssistantMessage
│   ├── pendingToolCalls: ToolCall[]
│   └── errorMessage: string
│
├── steeringQueue: PendingMessageQueue
│   └── drainMode: "all" | "one-at-a-time"
│
├── followUpQueue: PendingMessageQueue
│   └── drainMode: "all" | "one-at-a-time"
│
├── activeRun: AbortController
└── subscribers: Function[]
```

### AgentHarness — 会话感知层

```
AgentHarness (implements AgentLane)
├── session: Session (持久化存储)
├── tools: Map<string, Tool>
├── skills: Skill[] (从 SKILL.md 加载)
├── promptTemplates: PromptTemplate[]
├── streamOptions: StreamOptions
├── retryPolicy: RetryPolicy
├── compactionSettings: CompactionSettings
│
├── prompt() → Result<LaneBusy | InvalidMessage>
├── skill() → Result<UnknownSkill>
├── compact() → Result<void>
├── navigateTree() → Result<void>
├── resume() → Result<void>
├── abort() → Result<void>
└── watch() → Observable<LaneSnapshot>
```

### Session — JSONL 树结构

```
~/.pi/agent/sessions/
├── session-id-1.jsonl
│   ├── {"type": "header", "created": "...", "model": "..."}
│   ├── {"type": "message", "role": "user", "content": "..."}
│   ├── {"type": "message", "role": "assistant", "content": "..."}
│   ├── {"type": "tool_call", "name": "bash", "input": {...}}
│   ├── {"type": "compaction", "summary": "..."}    ← 压缩点
│   ├── {"type": "branch", "from": "main"}          ← 分支点
│   └── {"type": "model_change", "model": "..."}
│
└── 支持：
    ├── fork — 从任意点分叉
    ├── branch — 创建分支
    ├── navigate — 在树中导航
    └── compact — 压缩历史
```

---

## packages/coding-agent — 应用层

### 4 种运行模式

```
main.ts → parseArgs()
├── interactive — TUI 交互模式
├── print — 非交互/管道输出
├── rpc — JSON-RPC over stdin/stdout
└── json — JSON 格式输出
```

### Extension 系统

```
extension = (pi: ExtensionAPI) => {
  // 30+ 事件类型
  pi.on('session_start', handler)
  pi.on('context', handler)
  pi.on('before_agent_start', handler)
  pi.on('agent_start', handler)
  pi.on('turn_start', handler)
  pi.on('turn_end', handler)
  pi.on('tool_execution_start', handler)
  pi.on('tool_call', handler)
  pi.on('tool_result', handler)
  pi.on('message_start', handler)
  pi.on('message_end', handler)
  pi.on('agent_settled', handler)
  // ... 更多

  // 注册自定义能力
  pi.registerTool(tool)         // 自定义工具
  pi.registerCommand('/foo')    // 斜杠命令
  pi.registerShortcut('ctrl+x') // 快捷键
  pi.registerFlag('--my-flag')  // CLI flag
  pi.registerProvider(provider) // 自定义 Provider
}
```

### 内置工具

```
packages/coding-agent/src/core/tools/
├── bash.ts    — 执行 shell 命令
├── edit.ts    — 编辑文件
├── read.ts    — 读取文件
├── write.ts   — 写入文件
├── grep.ts    — 搜索文件内容
├── find.ts    — 查找文件
└── ls.ts      — 列出目录
```

---

## packages/tui — 终端 UI

### Component 模型

```typescript
interface Component {
  render(width: number): string[]  // 返回终端行数组
  handleInput?(data: string): void
  invalidate(): void               // 标记需要重绘
}
```

### 渲染引擎

```
TuiBase
├── requestRender() → 16ms 最小间隔调度
├── doRender() → 差异化渲染（只重绘变更区域）
├── showOverlay() → 模态叠加层
│   ├── 定位：center / corners / edges
│   ├── 尺寸：百分比 / 固定
│   └── 焦点管理
├── Focusable → 硬件光标定位（APC escape sequence）
└── 组件库：Editor / Markdown / ScrollView / SelectList / Image
```

---

## packages/protocol + client + server — 传输层

### 线路协议

```
帧格式：4字节大端长度 + CBOR 编码消息体
最大帧长：16MB

解码流程：
  raw bytes → FrameDecoder（分割帧）→ CBOR decode → TypeBox validate
```

### 通信模型

```
Client → Server:
  ClientHello { version }
  RequestEnvelope { id, command: list | create | attach | prompt | steer | abort }

Server → Client:
  ServerHello { connectionId, snapshot }
  ResponseEnvelope { id, result | error }
  EventEnvelope { event }
    ├── server_snapshot — 全量状态
    ├── session_snapshot — 会话状态
    ├── session_progress — 增量更新
    │   ├── item_started
    │   ├── assistant_delta
    │   ├── item_updated
    │   └── item_finished
    └── session_removed
```

### PiServer 状态机

```
awaitingHello → handshaking → ready → closing → closed
```

### PiClient Session Lease

```
createSession() → exclusive lease（独占）
attachSession() → shared lease（共享）

引用计数：最后一个 lease 释放时自动清理
Generation tracking：处理 session 失效
```

---

## 可嵌入层级（4 层）

```
层级 1：仅 packages/ai
  → 多 Provider LLM 调用
  → 最轻量，适合只需要 LLM API 的场景

层级 2：packages/ai + packages/agent
  → Agent 运行时 + 工具循环
  → 适合嵌入到已有应用中
  → 这是天玑最适合的嵌入层级

层级 3：packages/ai + agent + protocol + client + server
  → 客户端/服务器分离架构
  → 适合需要远程 Agent 的场景

层级 4：全部（coding-agent + tui）
  → 完整的 Coding Agent
  → 适合独立使用
```

---

## 关键设计模式总结

| 模式 | 体现 | 价值 |
|------|------|------|
| **Result over Exception** | Harness 用 Result<T,E> | 类型安全的错误处理 |
| **Lazy Loading** | lazyApi / lazyStream | 按需加载，节省资源 |
| **Event-driven** | 30+ 生命周期事件 | 高度可扩展 |
| **Transport Abstraction** | ByteTransport 接口 | 支持 Unix/TCP/WS/SSE |
| **TypeBox** | 协议/工具/配置 | 运行时校验 + 静态类型 |
| **Session Tree** | JSONL 树结构 | 支持分支/fork/导航 |
| **Double Loop** | Agent Loop 双层 | 分离工具循环和消息队列 |
