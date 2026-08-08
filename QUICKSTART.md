# 快速启动指南

> Day 0：从零到跑通第一个 Agent，30 分钟搞定。

---

## Step 1：环境准备（5 分钟）

### Python 环境

```bash
# 确认 Python 版本（需要 3.10+）
python3 --version

# 如果没有，用 Homebrew 安装
brew install python@3.11

# 创建虚拟环境
cd ~/Documents/学习ing/AI-Agent工程师
python3 -m venv .venv
source .venv/bin/activate

# 确认激活成功
which python  # 应该指向 .venv/bin/python
```

### 安装核心依赖

```bash
pip install anthropic openai litellm tiktoken python-dotenv rich
```

---

## Step 2：获取 API Key（5 分钟）

### 方案 A：Claude API（推荐）

1. 打开 https://console.anthropic.com
2. 注册/登录
3. 进入 API Keys 页面
4. 创建一个 Key（以 `sk-ant-` 开头）
5. 记下这个 Key

### 方案 B：DeepSeek API（最便宜）

1. 打开 https://platform.deepseek.com
2. 注册/登录
3. 创建 API Key（以 `sk-` 开头）
4. 充值 10 元（够用很久）

### 方案 C：OpenAI API

1. 打开 https://platform.openai.com
2. 注册/登录
3. 创建 API Key

**三选一即可**，推荐 Claude（课程示例都是 Claude 格式）。

---

## Step 3：配置环境变量（2 分钟）

```bash
# 进入第一个项目
cd ~/Documents/学习ing/AI-Agent工程师/01-LLM基础与Prompt工程/projects/01-api-playground

# 复制环境变量模板
cp .env.example .env

# 编辑 .env，填入你的 API Key
# 方法 1：用 vim
vim .env

# 方法 2：用 VS Code
code .env

# 方法 3：直接用命令（替换你的 Key）
echo "ANTHROPIC_API_KEY=sk-ant-你的Key" > .env
```

---

## Step 4：跑通第一个 LLM 调用（3 分钟）

```bash
# 确保在虚拟环境中
source ~/Documents/学习ing/AI-Agent工程师/.venv/bin/activate

# 进入项目目录
cd ~/Documents/学习ing/AI-Agent工程师/01-LLM基础与Prompt工程/projects/01-api-playground

# 运行！
python main.py
```

**预期输出**：
```
==================================================
  API Playground — 多 Provider LLM 实验
==================================================

--- CLAUDE ---
🤖 Claude (streaming): 市盈率是股票价格与每股收益的比率...
  Token 数: 25
  耗时: 1.23s
```

如果报错，看下面的排错指南。

---

## Step 5：跑通 Agent（5 分钟）

```bash
# 进入 mini-agent 项目
cd ~/Documents/学习ing/AI-Agent工程师/03-Agent循环与状态管理/projects/01-mini-agent

# 复制环境变量
cp ../.env.example .env 2>/dev/null || cp ../../01-LLM基础与Prompt工程/projects/01-api-playground/.env .env

# 运行 Agent
python main.py
```

**试试这些输入**：
```
你: 计算 100 * 1.05 的 10 次方
你: 现在几点了？
你: 帮我算一下 (23 + 45) * 12 等于多少
你: quit
```

**预期**：Agent 会自动调用 calculate 或 get_time 工具，然后给出回答。

---

## Step 6：跑通投研工具（5 分钟）

```bash
# 安装 akshare
pip install akshare

# 进入投研工具集
cd ~/Documents/学习ing/AI-Agent工程师/02-工具调用与Function-Calling/projects/02-stock-toolkit

# 运行
python main.py
```

**试试这些输入**：
```
你: 茅台现在多少钱？
你: 今天板块涨跌怎么样？
你: quit
```

---

## 常见问题排错

### Q: `ModuleNotFoundError: No module named 'anthropic'`
```bash
# 没有激活虚拟环境，或者没装依赖
source ~/Documents/学习ing/AI-Agent工程师/.venv/bin/activate
pip install anthropic
```

### Q: `AuthenticationError: Invalid API Key`
```bash
# 检查 .env 文件
cat .env
# 确认 Key 没有多余空格或引号
# ANTHROPIC_API_KEY=sk-ant-xxxxx  ← 正确
# ANTHROPIC_API_KEY="sk-ant-xxxxx"  ← 也行
# ANTHROPIC_API_KEY = sk-ant-xxxxx  ← 错误（多了空格）
```

### Q: `RateLimitError: Too many requests`
```bash
# API 调用太频繁，等几秒重试
# 或者用 DeepSeek（限制更宽松）
```

### Q: `ConnectionError` 或 `Timeout`
```bash
# 网络问题，可能需要代理
# 检查代理设置
echo $HTTP_PROXY
echo $HTTPS_PROXY

# 如果需要代理
export HTTPS_PROXY=http://127.0.0.1:7890
```

### Q: `akshare` 获取数据失败
```bash
# akshare 有时接口会变，更新到最新版
pip install akshare --upgrade

# 如果仍然失败，可能是非交易时间（周末/晚上），部分数据不可用
```

---

## 下一步

跑通以上所有内容后，你已经：
- ✅ 配置好了开发环境
- ✅ 调通了 LLM API
- ✅ 运行了第一个 Agent
- ✅ 用 Agent 调用了投研工具

现在开始正式学习：

👉 **[阶段 1：LLM 基础与 Prompt 工程](../01-LLM基础与Prompt工程/README.md)**
