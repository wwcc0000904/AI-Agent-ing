# AI Agent 开发工程师成长路径

> 从 Python 入门到能独立设计、开发、部署 AI Agent 系统的完整学习项目。
> 总时长 5-6 个月 | 每天 3-4 小时 | 12 个实战项目 | 6 个阶段

---

## 这个项目能让你学到什么

完成全部 6 个阶段后，你将具备以下能力：

| 能力 | 对应阶段 | 验证标准 |
|------|---------|---------|
| 调通主流 LLM API，写出高质量 Prompt | 阶段 1 | 能用 Prompt 解决实际问题，API Playground 可运行 |
| 设计和实现工具调用系统 | 阶段 2 | 投研工具集可被 LLM 正确调用 |
| 从零实现 Agent Loop | 阶段 3 | mini-agent 能自主完成多步任务 |
| 构建 RAG 和记忆系统 | 阶段 4 | 研报问答系统可运行 |
| 设计多 Agent 协作系统 | 阶段 5 | 投研分析流水线可运行 |
| 部署生产级 Agent 服务 | 阶段 6 | 天玑 v2 可实际使用 |

---

## 前置条件

- **Python 基础**：变量、函数、类、列表/字典操作（如果你正在学 Python 学习计划的前 4 周，就够了）
- **命令行基础**：能用终端导航目录、运行脚本
- **API Key**：至少有以下之一（推荐前两个）：
  - Anthropic Claude API Key（[console.anthropic.com](https://console.anthropic.com)）
  - OpenAI API Key（[platform.openai.com](https://platform.openai.com)）
  - DeepSeek API Key（[platform.deepseek.com](https://platform.deepseek.com)）
- **参考源码**：pi-agent 已克隆到 `~/github-clone/pi-agent`（可选但强烈推荐）

---

## 学习路线图

```
阶段 1 ──→ 阶段 2 ──→ 阶段 3 ──→ 阶段 4 ──→ 阶段 5 ──→ 阶段 6
LLM基础    工具调用    Agent循环   RAG记忆    多Agent    生产级
(3周)      (3周)      (4周)⭐     (4周)      (3周)      (4周)
                                                    ↓
                                              毕业项目：天玑 v2
```

### 阶段 1：LLM 基础与 Prompt 工程（3 周）
> 理解 LLM 的能力与边界，掌握 Prompt Engineering，调通主流 API

- Transformer 直觉理解（不推公式）
- LLM 能力与边界：token、context window、幻觉
- Prompt Engineering 系统教程
- Claude / GPT / DeepSeek API 对接
- Token 经济学与成本控制
- **pi-agent 对照**：`packages/ai/` 多 Provider 抽象
- 📁 项目：`01-api-playground`（多 Provider 调用）+ `02-prompt-lab`（Prompt 实验室）

### 阶段 2：工具调用与 Function Calling（3 周）
> 让 LLM 能调用外部工具，理解工具设计的最佳实践

- Function Calling 原理与协议
- 工具设计原则：命名、描述、参数
- 并行 vs 串行调用
- MCP 协议简介
- **pi-agent 对照**：三阶段工具调用（prepare → execute → finalize）
- 📁 项目：`01-function-calling`（基础工具）+ `02-stock-toolkit`（投研工具集）

### 阶段 3：Agent 循环与状态管理（4 周）⭐ 核心
> 从零实现一个完整的 Agent，理解 Agent 工程的核心难点

- Agent Loop 设计模式：ReAct / Plan-Execute / Reflexion
- 状态管理与上下文压缩
- 错误处理与容错
- 会话持久化与分支
- **pi-agent 对照**：双层循环 + AgentHarness + Session
- 📁 项目：`01-mini-agent`（从零写 Agent）+ `02-pi-agent-study`（源码精读）

### 阶段 4：RAG 与记忆系统（4 周）
> 让 Agent 能检索外部知识，拥有长期记忆

- Embedding 原理与模型选型
- 向量数据库：Chroma / Qdrant / Milvus
- 分块与检索策略
- 高级 RAG：Agentic RAG / Corrective RAG
- 记忆系统：短期 / 长期 / 工作记忆
- **pi-agent 对照**：Session 持久化 + compaction
- 📁 项目：`01-basic-rag`（RAG pipeline）+ `02-research-rag`（研报问答）

### 阶段 5：多 Agent 系统与编排（3 周）
> 多个 Agent 协作完成复杂任务

- 多 Agent 架构模式
- LangGraph 核心概念
- CrewAI / AutoGen 对比
- Agent 通信协议
- **pi-agent 对照**：Protocol + Client/Server
- 📁 项目：`01-multi-agent`（3 种协作模式）+ `02-langgraph-crewai`（投研流水线）

### 阶段 6：生产级 Agent 工程（4 周）
> 评估、监控、安全部署，完成毕业项目

- Agent 评估体系
- 可观测性与链路追踪
- 安全：Prompt 注入防御、沙箱化
- Docker 部署 + API 服务化
- **pi-agent 对照**：supply chain 安全、containerization
- 📁 毕业项目：`02-tianji-v2`（天玑 v2 投研 Agent）

---

## 目录结构

```
AI-Agent工程师/
├── README.md                              ← 你在这里
├── PROGRESS.md                            ← 进度追踪
│
├── 01-LLM基础与Prompt工程/
│   ├── README.md                          ← 详细学习文档（3 周课程）
│   ├── notes.md                           ← 学习笔记模板
│   └── projects/
│       ├── 01-api-playground/             ← 多 Provider API 调用
│       └── 02-prompt-lab/                 ← Prompt 实验室
│
├── 02-工具调用与Function-Calling/
│   ├── README.md                          ← 详细学习文档（3 周课程）
│   ├── notes.md
│   └── projects/
│       ├── 01-function-calling/           ← 基础工具调用
│       └── 02-stock-toolkit/              ← 投研工具集
│
├── 03-Agent循环与状态管理/
│   ├── README.md                          ← 详细学习文档（4 周课程）
│   ├── notes.md
│   └── projects/
│       ├── 01-mini-agent/                 ← 从零写 Agent
│       └── 02-pi-agent-study/             ← pi-agent 源码精读
│
├── 04-RAG与记忆系统/
│   ├── README.md                          ← 详细学习文档（4 周课程）
│   ├── notes.md
│   └── projects/
│       ├── 01-basic-rag/                  ← RAG pipeline
│       └── 02-research-rag/               ← 研报问答系统
│
├── 05-多Agent系统与编排/
│   ├── README.md                          ← 详细学习文档（3 周课程）
│   ├── notes.md
│   └── projects/
│       ├── 01-multi-agent/                ← 多 Agent 协作
│       └── 02-langgraph-crewai/           ← 投研分析流水线
│
├── 06-生产级Agent工程/
│   ├── README.md                          ← 详细学习文档（4 周课程）
│   ├── notes.md
│   └── projects/
│       ├── 01-agent-platform/             ← Agent 平台骨架
│       └── 02-tianji-v2/                  ← 毕业项目：天玑 v2
│
├── appendices/
│   ├── A-python速查.md                    ← Python 语法速查
│   ├── B-llm-api速查.md                   ← LLM API 速查表
│   ├── C-pi-agent架构图.md                ← pi-agent 源码架构图
│   ├── D-常见问题.md                      ← 学习 FAQ
│   └── E-面试准备.md                      ← 面试题集
│
└── templates/
    ├── project-template/                  ← 项目模板
    └── learning-log-template.md           ← 每日学习日志
```

---

## 使用方法

### 每日学习流程

```
1. 打开当前阶段的 README.md，找到今天的章节
2. 阅读理论部分（30-60 分钟）
3. 看代码示例，在本地运行（30-60 分钟）
4. 做练习项目（60-90 分钟）
5. 在 notes.md 记录学习笔记（15 分钟）
6. 更新 PROGRESS.md 的进度（2 分钟）
```

### 学习节奏建议

| 时间段 | 内容 | 占比 |
|--------|------|------|
| 前 30% | 精读文档 + 理解概念 | 30% |
| 中间 50% | 写代码 + 做项目 | 50% |
| 后 20% | 复习 + 笔记 + 拓展 | 20% |

### 遇到困难时

1. **先看文档中的"常见困惑"** — 每个阶段都有
2. **看 pi-agent 源码对照** — 理论→真实实现的桥梁
3. **查 appendices/D-常见问题.md** — 汇总了高频问题
4. **问 AI** — 用 Claude / ChatGPT 解释具体概念
5. **跳过，继续前进** — 有些东西做项目时自然就懂了

---

## 与现有学习计划的关系

如果你同时在执行其他学习计划：

| 计划 | 与本项目的关系 | 建议 |
|------|--------------|------|
| Python 学习计划 | 互补。本项目跳过 Python 基础，专注 Agent 工程 | Python 计划的阶段 4（AI/Agent）可以被本项目替代 |
| 算法学习计划 | 弱相关。Agent 开发不直接需要算法 | 可以降低优先级 |
| Java 学习计划 | 不相关 | 按自己节奏来 |
| Android 学习计划 | 不相关 | 按自己节奏来 |
| Shell 学习计划 | 有一定帮助（部署、自动化） | 保持，但不必加速 |

**核心建议**：如果你时间有限，优先保证本项目的进度，它是离你终极目标（第二大脑）最近的。

---

## 技术栈

本项目使用的 Python 库（按阶段）：

| 阶段 | 核心库 | 安装方式 |
|------|--------|---------|
| 1 | `anthropic`, `openai`, `litellm` | `pip install anthropic openai litellm` |
| 2 | `json`, `akshare` | `pip install akshare` |
| 3 | 上述 + `rich`（终端美化） | `pip install rich` |
| 4 | `chromadb`, `sentence-transformers`, `pypdf` | `pip install chromadb sentence-transformers pypdf` |
| 5 | `langgraph`, `crewai` | `pip install langgraph crewai` |
| 6 | `fastapi`, `docker`, `langfuse` | `pip install fastapi docker langfuse` |

每个项目的 `requirements.txt` 会列出精确依赖。

---

## 参考资源

### 必读（项目内已包含 95%）
- 每个阶段的 `README.md` — 详细教程
- `appendices/` — 速查表和参考

### 外部资源（5% 补充）
- [Anthropic Prompt Engineering](https://docs.anthropic.com/en/docs/build-with-claude/prompt-engineering) — Prompt 最佳实践
- [OpenAI Cookbook](https://cookbook.openai.com/) — API 使用示例
- [LangGraph 文档](https://langchain-ai.github.io/langgraph/) — 多 Agent 编排
- [RAGAS 文档](https://docs.ragas.io/) — RAG 评估
- [pi-agent 源码](https://github.com/earendil-works/pi) — Agent 工程参考

---

## 开始学习

准备好了？从这里开始：

👉 **[阶段 1：LLM 基础与 Prompt 工程](01-LLM基础与Prompt工程/README.md)**

记得先更新 `PROGRESS.md` 标记你开始了！
