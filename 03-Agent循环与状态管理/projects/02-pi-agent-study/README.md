# 02-pi-agent-study

pi-agent 源码精读项目。

## 目标
- 精读 pi-agent 核心源码（`~/github-clone/pi-agent/`）
- 画出架构图
- 理解生产级 Agent 的设计决策
- 写出至少 10 个"为什么"的设计决策记录

## 阅读清单（按顺序）

### 第 1 步：类型定义
```
packages/agent/src/types.ts
```
了解 AgentMessage、AgentTool、AgentEvent、AgentLoopConfig。

### 第 2 步：Agent Loop 核心 ⭐
```
packages/agent/src/agent-loop.ts
```
重点：
- `runLoop()` 双层循环（外层 follow-up，内层工具调用）
- `streamAssistantResponse()` 调 LLM
- `executeToolCalls()` 三阶段（prepare → execute → finalize）
- `shouldStopAfterTurn()` 终止条件

### 第 3 步：Agent 类
```
packages/agent/src/agent.ts
```
重点：MutableAgentState、steering/follow-up 队列、processEvents()。

### 第 4 步：Harness 系统
```
packages/agent/src/harness/agent-harness.ts
packages/agent/src/harness/types.ts
```
重点：Session 持久化、FileSystem/Shell 抽象、Result<T,E>。

### 第 5 步：AI 层
```
packages/ai/src/types.ts
packages/ai/src/models.ts
packages/ai/src/api/lazy.ts
```
重点：Model/Provider/Models 三层、懒加载。

## 产出清单

- [ ] 架构图（ASCII 或手绘）
- [ ] Agent Loop 流程图
- [ ] 工具系统流程图
- [ ] 10 个设计决策记录

## 设计决策记录模板

```markdown
### 决策 N：[标题]

**现象**：[看到了什么代码/设计]

**问题**：[为什么这么做？]

**分析**：[我的理解]

**启发**：[对我的 Agent 开发有什么启发]
```
