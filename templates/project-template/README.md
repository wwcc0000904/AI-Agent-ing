# 项目模板

> 每个项目使用这个结构。复制 `project-template/` 目录，重命名后开始。

## 项目结构

```
项目名/
├── README.md           # 项目说明、目标、运行方法
├── requirements.txt    # Python 依赖
├── main.py             # 入口文件
├── config.py           # 配置（API Key 等）
├── .env.example        # 环境变量模板
├── src/                # 源代码
│   ├── __init__.py
│   └── ...
├── tests/              # 测试
│   └── test_main.py
└── docs/               # 设计文档、笔记
    └── design.md
```

## README.md 模板

```markdown
# 项目名

## 目标
这个项目要实现什么？

## 学到什么
- 概念 1
- 概念 2

## 运行方法
1. 安装依赖：`pip install -r requirements.txt`
2. 配置环境变量：`cp .env.example .env`，填入 API Key
3. 运行：`python main.py`

## 预期输出
运行后应该看到什么？

## 挑战与扩展
- [ ] 基础功能
- [ ] 扩展功能 1
- [ ] 扩展功能 2
```

## config.py 模板

```python
"""项目配置"""
import os
from dotenv import load_dotenv

load_dotenv()

# API Keys
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")

# 模型配置
DEFAULT_MODEL = os.getenv("DEFAULT_MODEL", "claude-sonnet-4-20250514")
MAX_TOKENS = int(os.getenv("MAX_TOKENS", "4096"))
TEMPERATURE = float(os.getenv("TEMPERATURE", "0.7"))
```

## .env.example 模板

```bash
# 复制此文件为 .env，填入你的真实 API Key
ANTHROPIC_API_KEY=sk-ant-xxxxx
OPENAI_API_KEY=sk-xxxxx
DEEPSEEK_API_KEY=sk-xxxxx

# 模型配置
DEFAULT_MODEL=claude-sonnet-4-20250514
MAX_TOKENS=4096
TEMPERATURE=0.7
```

## requirements.txt 模板

```
anthropic>=0.40.0
openai>=1.50.0
python-dotenv>=1.0.0
rich>=13.0.0
```
