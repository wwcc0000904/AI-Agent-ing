# 学习进度追踪

> 每完成一项，在 `[ ]` 中打 `x` 变成 `[x]`。
> 开始日期：____年____月____日
> 目标完成：____年____月____日

---

## 总览

| 阶段 | 状态 | 开始日期 | 完成日期 | 耗时 |
|------|------|---------|---------|------|
| 1. LLM 基础与 Prompt 工程 | ⬜ 未开始 | | | |
| 2. 工具调用与 Function Calling | ⬜ 未开始 | | | |
| 3. Agent 循环与状态管理 | ⬜ 未开始 | | | |
| 4. RAG 与记忆系统 | ⬜ 未开始 | | | |
| 5. 多 Agent 系统与编排 | ⬜ 未开始 | | | |
| 6. 生产级 Agent 工程 | ⬜ 未开始 | | | |

**进度**：0/6 阶段完成 | 0/12 项目完成

---

## 阶段 1：LLM 基础与 Prompt 工程（3 周）

**开始日期**：__________　　**完成日期**：__________

### 第 1 周：LLM 基础
- [ ] 理解 Transformer 架构直觉（注意力机制、位置编码）
- [ ] 理解 Token 概念（tokenization、token 计数）
- [ ] 理解 Context Window 及其限制
- [ ] 了解 LLM 的能力与边界（幻觉、知识截止、推理能力）
- [ ] 获取至少一个 API Key（Claude / GPT / DeepSeek）

### 第 2 周：Prompt Engineering
- [ ] 掌握基本 Prompt 结构（角色、任务、约束、输出格式）
- [ ] 掌握 Zero-shot / Few-shot Prompting
- [ ] 掌握 Chain-of-Thought (CoT) 推理
- [ ] 掌握结构化输出（JSON mode、XML 标签）
- [ ] 完成 10 个 Prompt 实验

### 第 3 周：API 对接与 Token 经济学
- [ ] 调通 Claude API（流式 + 非流式）
- [ ] 调通 OpenAI API
- [ ] 调通 DeepSeek API（或兼容 API）
- [ ] 理解 Token 计价模型
- [ ] 理解 Prompt Caching 原理
- [ ] **完成项目**：`01-api-playground`
- [ ] **完成项目**：`02-prompt-lab`

---

## 阶段 2：工具调用与 Function Calling（3 周）

**开始日期**：__________　　**完成日期**：__________

### 第 4 周：Function Calling 基础
- [ ] 理解 Function Calling 协议（JSON Schema → LLM → 执行 → 回传）
- [ ] 用 Claude 实现一个简单工具调用
- [ ] 用 OpenAI 实现一个简单工具调用
- [ ] 理解工具描述对调用成功率的影响

### 第 5 周：工具设计最佳实践
- [ ] 掌握工具命名、描述、参数设计原则
- [ ] 理解并行 vs 串行工具调用
- [ ] 实现 5 个基础工具（搜索/计算/文件/SQL/HTTP）
- [ ] 了解 MCP 协议基本概念

### 第 6 周：投研工具集
- [ ] 用 akshare 封装行情查询工具
- [ ] 用 akshare 封装财务数据工具
- [ ] 用 akshare 封装资金流向工具
- [ ] 用 akshare 封装公告/研报查询工具
- [ ] **完成项目**：`01-function-calling`
- [ ] **完成项目**：`02-stock-toolkit`

---

## 阶段 3：Agent 循环与状态管理（4 周）⭐

**开始日期**：__________　　**完成日期**：__________

### 第 7 周：Agent Loop 设计模式
- [ ] 理解 ReAct 模式（推理-行动-观察）
- [ ] 理解 Plan-Execute 模式
- [ ] 理解 Reflexion 模式（自我纠错）
- [ ] 画出 Agent Loop 流程图

### 第 8 周：从零实现 Agent Loop
- [ ] 实现基本循环（prompt → LLM → tool → result → next turn）
- [ ] 实现工具调用编排（串行 + 并行）
- [ ] 实现流式输出
- [ ] 实现错误处理与重试

### 第 9 周：状态管理与上下文
- [ ] 实现消息历史管理
- [ ] 实现上下文压缩/摘要
- [ ] 实现 Token 预算控制
- [ ] 实现 Human-in-the-Loop 机制

### 第 10 周：pi-agent 源码精读 + 会话管理
- [ ] 精读 `packages/agent/src/agent-loop.ts` 双层循环
- [ ] 精读 `packages/agent/src/agent.ts` Agent 类
- [ ] 精读 `packages/agent/src/harness/` Harness 系统
- [ ] 理解 Session 持久化（JSONL 树结构）
- [ ] **完成项目**：`01-mini-agent`
- [ ] **完成项目**：`02-pi-agent-study`

---

## 阶段 4：RAG 与记忆系统（4 周）

**开始日期**：__________　　**完成日期**：__________

### 第 11 周：Embedding 与向量数据库
- [ ] 理解 Embedding 原理（文本→向量→相似度）
- [ ] 对比 Embedding 模型（OpenAI / BGE / Jina）
- [ ] 安装和使用 ChromaDB
- [ ] 了解 Qdrant / Milvus 对比

### 第 12 周：RAG Pipeline
- [ ] 实现文档加载（PDF / TXT / Markdown）
- [ ] 实现分块策略（固定大小 / 递归 / 语义）
- [ ] 实现向量存储与检索
- [ ] 实现检索 + 生成的完整 pipeline

### 第 13 周：高级 RAG
- [ ] 实现混合检索（向量 + 关键词）
- [ ] 实现重排序（Reranking）
- [ ] 了解 Agentic RAG / Corrective RAG
- [ ] 实现 RAG 评估（忠实度、相关性）

### 第 14 周：记忆系统 + 研报 RAG
- [ ] 设计短期记忆（对话历史）
- [ ] 设计长期记忆（向量存储）
- [ ] 设计工作记忆（当前任务上下文）
- [ ] **完成项目**：`01-basic-rag`
- [ ] **完成项目**：`02-research-rag`

---

## 阶段 5：多 Agent 系统与编排（3 周）

**开始日期**：__________　　**完成日期**：__________

### 第 15 周：多 Agent 架构
- [ ] 理解多 Agent 架构模式（层级/协作/竞争/流水线）
- [ ] 实现顺序多 Agent（A → B → C）
- [ ] 实现并行多 Agent（A + B + C → 汇总）
- [ ] 实现层级多 Agent（Manager → Workers）

### 第 16 周：LangGraph
- [ ] 安装 LangGraph，理解核心概念（节点/边/状态/检查点）
- [ ] 用 LangGraph 实现一个简单工作流
- [ ] 用 LangGraph 实现投研分析流水线
- [ ] 了解 CrewAI / AutoGen 对比

### 第 17 周：Agent 通信 + 项目
- [ ] 设计 Agent 间通信协议
- [ ] 实现 Agent 共享状态
- [ ] 实现错误传播与恢复
- [ ] **完成项目**：`01-multi-agent`
- [ ] **完成项目**：`02-langgraph-crewai`

---

## 阶段 6：生产级 Agent 工程（4 周）

**开始日期**：__________　　**完成日期**：__________

### 第 18 周：评估与测试
- [ ] 设计 Agent 评估指标（成功率/幻觉率/延迟/成本）
- [ ] 实现自动化评估 pipeline
- [ ] 实现 A/B 测试框架
- [ ] 了解 RAGAS / LangSmith Eval

### 第 19 周：可观测性与监控
- [ ] 实现 Agent 链路追踪
- [ ] 实现结构化日志
- [ ] 实现成本监控（token 用量追踪）
- [ ] 了解 Langfuse / LangSmith

### 第 20 周：安全与部署
- [ ] 实现 Prompt 注入防御
- [ ] 实现工具权限控制
- [ ] 实现 Docker 容器化部署
- [ ] 实现 FastAPI 服务化

### 第 21-22 周：毕业项目
- [ ] 设计天玑 v2 架构
- [ ] 实现核心 Agent Loop
- [ ] 接入投研工具集
- [ ] 接入 RAG 系统
- [ ] 实现 Web UI 或 CLI 界面
- [ ] 部署并测试
- [ ] **完成项目**：`01-agent-platform`
- [ ] **完成项目**：`02-tianji-v2`

---

## 里程碑

- [ ] 🏁 **里程碑 1**：阶段 1-2 完成 — 能调 LLM API + 设计工具
- [ ] 🏁 **里程碑 2**：阶段 3 完成 — 能从零写 Agent（最关键的里程碑）
- [ ] 🏁 **里程碑 3**：阶段 4-5 完成 — 能构建 RAG + 多 Agent 系统
- [ ] 🏁 **里程碑 4**：阶段 6 完成 — 能部署生产级 Agent（毕业）

---

## 学习统计

| 统计项 | 值 |
|--------|-----|
| 总学习天数 | 0 |
| 总学习小时 | 0 |
| 完成项目数 | 0/12 |
| 完成阶段数 | 0/6 |
| 笔记条数 | 0 |
