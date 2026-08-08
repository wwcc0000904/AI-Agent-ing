# Python 速查手册 —— AI Agent 开发专用

> 面向 AI Agent 工程师的 Python 核心语法与常用技巧速查表。
> 每个小节包含简要说明 + 2-3 个实用示例。

---

## 目录

1. [数据类型](#1-数据类型)
2. [字符串操作](#2-字符串操作)
3. [列表、字典、集合推导式](#3-列表字典集合推导式)
4. [函数](#4-函数)
5. [类与面向对象](#5-类与面向对象)
6. [异步编程 async/await](#6-异步编程-asyncawait)
7. [类型提示](#7-类型提示)
8. [错误处理](#8-错误处理)
9. [上下文管理器](#9-上下文管理器)
10. [生成器与迭代器](#10-生成器与迭代器)
11. [常用标准库](#11-常用标准库)
12. [pip 与虚拟环境](#12-pip-与虚拟环境)
13. [实用技巧与模式](#13-实用技巧与模式)

---

## 1. 数据类型

### 1.1 字符串 (str)

字符串是不可变的 Unicode 字符序列。

```python
# 创建
s = "Hello, Agent!"
s2 = '单引号也可以'
s3 = """多行
字符串"""

# 常用操作
s.upper()           # 'HELLO, AGENT!'
s.lower()           # 'hello, agent!'
s.strip()           # 去除首尾空白
s.split(", ")       # ['Hello', 'Agent!']
", ".join(["a", "b"])  # 'a, b'
s.replace("Agent", "AI")  # 'Hello, AI!'
s.startswith("Hello")     # True
s.find("Agent")     # 7 (未找到返回 -1)
s.count("l")        # 2
len(s)              # 13

# 切片
s[0:5]      # 'Hello'
s[::-1]     # '!tnegA ,olleH' (反转)
s[7:]       # 'Agent!'

# f-string 格式化 (Python 3.6+)
name = "Agent"
version = 3
f"Hello, {name} v{version}"          # 'Hello, Agent v3'
f"{3.14159:.2f}"                      # '3.14'
f"{'left':>20}"                       # '               left' (右对齐)
f"{1000000:,.0f}"                     # '1,000,000'
```

### 1.2 列表 (list)

有序、可变的元素集合。

```python
# 创建
items = [1, 2, 3]
mixed = [1, "hello", True, [4, 5]]

# 增删改查
items.append(4)           # [1, 2, 3, 4]
items.insert(0, 0)        # [0, 1, 2, 3, 4]
items.extend([5, 6])      # [0, 1, 2, 3, 4, 5, 6]
items.remove(3)           # 删除第一个值为 3 的元素
popped = items.pop()      # 弹出最后一个元素
items.pop(0)              # 弹出索引为 0 的元素

# 排序
nums = [3, 1, 4, 1, 5]
sorted(nums)              # [1, 1, 3, 4, 5] (返回新列表)
nums.sort()               # 原地排序
nums.sort(reverse=True)   # 降序

# 切片
items[1:3]                # 子列表
items[-1]                 # 最后一个元素
items[::2]                # 步长为 2

# 其他
len(items)
3 in items                # True
items.index(3)            # 查找索引
items.count(1)            # 计数
```

### 1.3 字典 (dict)

键值对集合，Python 3.7+ 保持插入顺序。

```python
# 创建
config = {"model": "claude", "temperature": 0.7}
config2 = dict(model="claude", temperature=0.7)

# 增删改查
config["max_tokens"] = 4096          # 新增/修改
value = config["model"]              # 查询 (KeyError 如果不存在)
value = config.get("timeout", 30)    # 安全查询，返回默认值
del config["temperature"]            # 删除
config.pop("model", None)            # 删除并返回值

# 遍历
for key in config:                   # 遍历键
    print(key)
for key, value in config.items():    # 遍历键值对
    print(f"{key}: {value}")
for value in config.values():        # 遍历值
    print(value)

# 合并 (Python 3.9+)
a = {"x": 1}
b = {"y": 2}
merged = a | b                       # {'x': 1, 'y': 2}

# 字典推导式
squared = {x: x**2 for x in range(5)}  # {0: 0, 1: 1, 2: 4, 3: 9, 4: 16}
```

### 1.4 元组 (tuple)

不可变的有序序列，常用于函数返回多个值。

```python
# 创建
point = (3, 4)
single = (1,)              # 单元素元组需要逗号
coords = 3, 4              # 不加括号也是元组

# 解包
x, y = point               # x=3, y=4
first, *rest = [1, 2, 3, 4]  # first=1, rest=[2, 3, 4]

# 命名元组 (常用于 Agent 工具返回值)
from typing import NamedTuple

class ToolResult(NamedTuple):
    success: bool
    data: str
    error: str | None = None

result = ToolResult(True, '{"answer": 42}')
print(result.success)      # True
print(result.data)         # '{"answer": 42}'
```

### 1.5 集合 (set)

无序、不重复的元素集合。

```python
# 创建
tags = {"python", "ai", "agent"}
tags2 = set(["python", "llm"])

# 集合操作
tags.add("rag")                     # 添加
tags.discard("ai")                  # 安全删除 (不存在不报错)
tags.remove("ai")                   # 删除 (不存在抛 KeyError)

# 集合运算
a = {1, 2, 3}
b = {2, 3, 4}
a | b          # 并集 {1, 2, 3, 4}
a & b          # 交集 {2, 3}
a - b          # 差集 {1}
a ^ b          # 对称差集 {1, 4}

# 去重 (保持顺序用 dict.fromkeys)
items = [1, 2, 2, 3, 3, 3]
list(dict.fromkeys(items))          # [1, 2, 3]
```

---

## 2. 字符串操作

### 2.1 f-string 高级用法

```python
# 表达式
f"{2 ** 10}"                          # '1024'
f"{'hello'[::-1]}"                    # 'olleh'

# 调用方法
name = "agent"
f"{name.upper()}"                     # 'AGENT'

# 对齐与填充
f"{'ID':<10} {'Name':>15}"           # 左对齐 + 右对齐
f"{'=' * 40}"                         # 分隔线
f"{'hello':*^20}"                     # '*******hello********'

# 数字格式
f"{0.856:.1%}"                        # '85.6%'
f"{1234567890:,}"                     # '1,234,567,890'
f"{255:#x}"                           # '0xff'
f"{42:05d}"                           # '00042'

# Debug 模式 (Python 3.8+)
x = 42
f"{x=}"                               # 'x=42'
f"{x+1=}"                             # 'x+1=43'
```

### 2.2 字符串模板

```python
from string import Template

# 适合用户提供的模板（更安全）
t = Template("你好，$name！你有 $count 条消息。")
t.substitute(name="Agent", count=5)
# '你好，Agent！你有 5 条消息。'

# safe_substitute 允许缺失变量
t.safe_substitute(name="Agent")
# '你好，Agent！你有 $count 条消息。'
```

### 2.3 多行文本处理

```python
import textwrap

# 去除公共缩进
doc = """
    def hello():
        print("world")
"""
print(textwrap.dedent(doc))

# 自动换行
long_text = "这是一段非常非常长的文本需要被正确地换行处理"
print(textwrap.fill(long_text, width=20))

# inspect.cleandoc 适合 docstring
import inspect
doc = inspect.cleandoc("""
    第一行
        缩进行
    第三行
""")
```

---

## 3. 列表、字典、集合推导式

### 3.1 列表推导式

```python
# 基本形式
squares = [x**2 for x in range(10)]

# 带条件
evens = [x for x in range(20) if x % 2 == 0]

# 嵌套循环
pairs = [(x, y) for x in range(3) for y in range(3)]

# 实用场景: 提取 LLM 响应中的工具调用
messages = [
    {"role": "assistant", "content": "text"},
    {"role": "assistant", "tool_calls": [{"id": "1"}]},
]
tool_messages = [m for m in messages if "tool_calls" in m]

# 扁平化嵌套列表
nested = [[1, 2], [3, 4], [5, 6]]
flat = [item for sublist in nested for item in sublist]
# [1, 2, 3, 4, 5, 6]
```

### 3.2 字典推导式

```python
# 基本形式
word_lengths = {w: len(w) for w in ["hello", "world", "ai"]}

# 带条件过滤
config = {"host": "localhost", "port": 8080, "debug": False, "secret": "abc123"}
public_config = {k: v for k, v in config.items() if k != "secret"}

# 反转字典
original = {"a": 1, "b": 2, "c": 3}
reversed_dict = {v: k for k, v in original.items()}

# 从列表构建索引
tools = [{"name": "search", "id": 1}, {"name": "browse", "id": 2}]
tool_index = {t["name"]: t for t in tools}
```

### 3.3 集合推导式

```python
# 去重并转换
texts = ["Hello", "hello", "WORLD", "world"]
unique_lower = {t.lower() for t in texts}  # {'hello', 'world'}

# 提取所有工具名
all_tools = {tool["name"] for msg in messages for tool in msg.get("tool_calls", [])}
```

### 3.4 生成器表达式

```python
# 用圆括号代替方括号 -> 惰性求值，节省内存
total = sum(x**2 for x in range(1_000_000))  # 不会一次性创建百万个元素

# 过滤大文件中的行
with open("access.log") as f:
    error_lines = list(line for line in f if "ERROR" in line)
```

---

## 4. 函数

### 4.1 默认参数与关键字参数

```python
def call_llm(
    prompt: str,
    model: str = "claude-sonnet-4-20250514",
    temperature: float = 0.7,
    max_tokens: int = 4096,
) -> str:
    """调用 LLM 的简化示例"""
    return f"Calling {model} with temp={temperature}"

# 关键字参数调用
call_llm("Hello")
call_llm("Hello", model="gpt-4o", temperature=0.3)
```

**注意**: 默认参数不要使用可变对象（列表、字典），应使用 `None`：

```python
# 错误示例
def bad_append(item, items=[]):   # items 会在调用间共享!
    items.append(item)
    return items

# 正确示例
def good_append(item, items=None):
    if items is None:
        items = []
    items.append(item)
    return items
```

### 4.2 *args 和 **kwargs

```python
def log(level: str, *args, **kwargs):
    """通用日志函数"""
    prefix = f"[{level}]"
    message = " ".join(str(a) for a in args)
    extra = " ".join(f"{k}={v}" for k, v in kwargs.items())
    print(f"{prefix} {message} {extra}")

log("INFO", "Agent started", version=2, env="prod")
# [INFO] Agent started version=2 env=prod

# 参数转发
def wrapper(*args, **kwargs):
    print("Before call")
    result = some_function(*args, **kwargs)  # 解包传递
    print("After call")
    return result
```

### 4.3 Lambda 表达式

```python
# 简短的匿名函数
square = lambda x: x**2
add = lambda x, y: x + y

# 常见用法: 排序键
tools = [{"name": "search", "priority": 2}, {"name": "browse", "priority": 1}]
sorted_tools = sorted(tools, key=lambda t: t["priority"])

# map/filter
numbers = [1, 2, 3, 4, 5]
squared = list(map(lambda x: x**2, numbers))
evens = list(filter(lambda x: x % 2 == 0, numbers))

# 条件表达式
classify = lambda x: "positive" if x > 0 else "non-positive"
```

### 4.4 装饰器

```python
import functools
import time

# 基本装饰器
def timer(func):
    @functools.wraps(func)  # 保留原函数的元信息
    def wrapper(*args, **kwargs):
        start = time.time()
        result = func(*args, **kwargs)
        elapsed = time.time() - start
        print(f"{func.__name__} took {elapsed:.2f}s")
        return result
    return wrapper

@timer
def slow_function():
    time.sleep(1)
    return "done"

# 带参数的装饰器
def retry(max_attempts=3, delay=1):
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            for attempt in range(max_attempts):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    if attempt == max_attempts - 1:
                        raise
                    print(f"Attempt {attempt + 1} failed: {e}, retrying...")
                    time.sleep(delay)
        return wrapper
    return decorator

@retry(max_attempts=3, delay=2)
def call_api():
    """可能失败的 API 调用"""
    pass

# 异步装饰器
import asyncio

def async_retry(max_attempts=3):
    def decorator(func):
        @functools.wraps(func)
        async def wrapper(*args, **kwargs):
            for attempt in range(max_attempts):
                try:
                    return await func(*args, **kwargs)
                except Exception as e:
                    if attempt == max_attempts - 1:
                        raise
                    await asyncio.sleep(1)
        return wrapper
    return decorator
```

### 4.5 闭包

```python
def make_counter(start=0):
    count = start
    def counter():
        nonlocal count  # 修改外部变量需要 nonlocal
        count += 1
        return count
    return counter

c = make_counter()
c()  # 1
c()  # 2
c()  # 3

# Agent 中的实用场景: 创建带配置的工具函数
def make_tool_executor(base_url: str, api_key: str):
    def execute(tool_name: str, params: dict) -> dict:
        # 使用闭包捕获的配置
        return {"url": f"{base_url}/{tool_name}", "params": params}
    return execute

executor = make_tool_executor("https://api.example.com", "sk-xxx")
result = executor("search", {"q": "python"})
```

---

## 5. 类与面向对象

### 5.1 基本类与 __init__

```python
class Agent:
    """一个简单的 Agent 类"""

    # 类变量 (所有实例共享)
    version = "1.0"

    def __init__(self, name: str, model: str = "claude-sonnet-4-20250514"):
        # 实例变量
        self.name = name
        self.model = model
        self.messages: list[dict] = []
        self._internal_state = {}  # 约定: 单下划线表示"内部使用"

    def chat(self, user_input: str) -> str:
        self.messages.append({"role": "user", "content": user_input})
        response = f"[{self.name}] 收到: {user_input}"
        self.messages.append({"role": "assistant", "content": response})
        return response

    def __repr__(self) -> str:
        return f"Agent(name={self.name!r}, model={self.model!r})"

    def __str__(self) -> str:
        return f"Agent '{self.name}' using {self.model}"

agent = Agent("my-agent")
print(agent)  # Agent 'my-agent' using claude-sonnet-4-20250514
```

### 5.2 继承

```python
class BaseAgent:
    def __init__(self, name: str):
        self.name = name

    def run(self, task: str) -> str:
        raise NotImplementedError

    def __call__(self, task: str) -> str:
        """使 Agent 可调用"""
        return self.run(task)


class CodingAgent(BaseAgent):
    def __init__(self, name: str, language: str = "python"):
        super().__init__(name)
        self.language = language

    def run(self, task: str) -> str:
        return f"[{self.language}] 正在执行: {task}"

    def write_code(self, spec: str) -> str:
        return f"# Generated code for: {spec}\nprint('hello')"


class ResearchAgent(BaseAgent):
    def __init__(self, name: str, sources: list[str] = None):
        super().__init__(name)
        self.sources = sources or []

    def run(self, task: str) -> str:
        return f"Researching '{task}' using {len(self.sources)} sources"
```

### 5.3 @property

```python
class LLMConfig:
    def __init__(self, model: str, temperature: float = 0.7):
        self._model = model
        self._temperature = temperature

    @property
    def model(self) -> str:
        """模型名称（只读属性）"""
        return self._model

    @property
    def temperature(self) -> float:
        return self._temperature

    @temperature.setter
    def temperature(self, value: float):
        if not 0.0 <= value <= 2.0:
            raise ValueError(f"Temperature must be 0-2, got {value}")
        self._temperature = value

    @property
    def is_deterministic(self) -> bool:
        """计算属性"""
        return self._temperature == 0.0

config = LLMConfig("claude-sonnet-4-20250514", 0.7)
config.temperature = 1.5       # OK
config.temperature = 3.0       # ValueError
print(config.is_deterministic) # False
```

### 5.4 dataclasses

```python
from dataclasses import dataclass, field
from typing import Any

@dataclass
class Message:
    role: str
    content: str
    tool_calls: list[dict] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def is_tool_call(self) -> bool:
        return self.tool_calls is not None and len(self.tool_calls) > 0

# 使用
msg = Message(role="user", content="Hello")
msg2 = Message(role="assistant", content="", tool_calls=[{"name": "search"}])
print(msg2.is_tool_call())  # True

# frozen=True 使实例不可变 (适合配置)
@dataclass(frozen=True)
class ModelConfig:
    model: str
    max_tokens: int = 4096
    temperature: float = 0.7

config = ModelConfig("claude-sonnet-4-20250514")
# config.model = "other"  # 报错: FrozenInstanceError

# 继承
@dataclass
class AgentConfig(ModelConfig):
    system_prompt: str = ""
    tools: list[str] = field(default_factory=list)
```

### 5.5 魔术方法

```python
class ToolRegistry:
    def __init__(self):
        self._tools: dict[str, callable] = {}

    def __setitem__(self, name: str, func: callable):
        self._tools[name] = func

    def __getitem__(self, name: str) -> callable:
        return self._tools[name]

    def __contains__(self, name: str) -> bool:
        return name in self._tools

    def __len__(self) -> int:
        return len(self._tools)

    def __iter__(self):
        return iter(self._tools)

    def __repr__(self) -> str:
        return f"ToolRegistry({list(self._tools.keys())})"

registry = ToolRegistry()
registry["search"] = lambda q: f"Searching: {q}"
print("search" in registry)  # True
print(len(registry))          # 1
```

### 5.6 抽象基类

```python
from abc import ABC, abstractmethod

class BaseProvider(ABC):
    """LLM Provider 抽象基类"""

    @abstractmethod
    def chat(self, messages: list[dict], **kwargs) -> str:
        """发送消息并返回响应"""
        ...

    @abstractmethod
    def stream(self, messages: list[dict], **kwargs):
        """流式返回响应"""
        ...

    @property
    @abstractmethod
    def model_name(self) -> str:
        ...

    def validate_messages(self, messages: list[dict]) -> bool:
        """非抽象方法: 提供默认实现"""
        return all("role" in m and "content" in m for m in messages)
```

---

## 6. 异步编程 async/await

### 6.1 基础语法

```python
import asyncio

# 定义协程
async def fetch_response(prompt: str) -> str:
    await asyncio.sleep(1)  # 模拟 I/O 操作
    return f"Response to: {prompt}"

# 运行
async def main():
    result = await fetch_response("Hello")
    print(result)

asyncio.run(main())
```

### 6.2 并发执行

```python
import asyncio

async def call_llm(prompt: str) -> str:
    await asyncio.sleep(1)
    return f"Response: {prompt}"

async def main():
    # 并发执行多个任务
    prompts = ["Hello", "What's AI?", "Explain agents"]
    tasks = [call_llm(p) for p in prompts]
    results = await asyncio.gather(*tasks)
    # 3 个请求并发完成，总耗时约 1 秒

    # 带错误处理的并发
    results = await asyncio.gather(
        call_llm("task1"),
        call_llm("task2"),
        return_exceptions=True  # 异常作为结果返回，不会中断
    )
    for r in results:
        if isinstance(r, Exception):
            print(f"Error: {r}")
        else:
            print(f"Success: {r}")

asyncio.run(main())
```

### 6.3 任务与超时

```python
import asyncio

async def slow_api_call():
    await asyncio.sleep(100)
    return "done"

async def main():
    # 超时控制
    try:
        result = await asyncio.wait_for(slow_api_call(), timeout=5.0)
    except asyncio.TimeoutError:
        print("API call timed out!")

    # 创建可取消的任务
    task = asyncio.create_task(slow_api_call())
    await asyncio.sleep(1)
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        print("Task was cancelled")

asyncio.run(main())
```

### 6.4 异步上下文管理器

```python
import asyncio

class AsyncLLMClient:
    async def __aenter__(self):
        self.session = "opened"
        print("Connection opened")
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        self.session = "closed"
        print("Connection closed")
        return False

    async def chat(self, prompt: str) -> str:
        await asyncio.sleep(0.1)
        return f"Response: {prompt}"

async def main():
    async with AsyncLLMClient() as client:
        result = await client.chat("Hello")
        print(result)
    # 离开 with 块时自动关闭连接

asyncio.run(main())
```

### 6.5 异步迭代器

```python
import asyncio

class AsyncStreamIterator:
    def __init__(self, chunks: list[str]):
        self.chunks = chunks
        self.index = 0

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self.index >= len(self.chunks):
            raise StopAsyncIteration
        await asyncio.sleep(0.1)
        chunk = self.chunks[self.index]
        self.index += 1
        return chunk

async def main():
    stream = AsyncStreamIterator(["Hello", " ", "World", "!"])
    async for chunk in stream:
        print(chunk, end="")
    # Hello World!

asyncio.run(main())
```

---

## 7. 类型提示

### 7.1 基本类型提示

```python
# 基本类型
name: str = "Agent"
count: int = 0
score: float = 0.95
active: bool = True
data: bytes = b"hello"

# 集合类型 (Python 3.9+ 使用内置类型)
items: list[str] = ["a", "b"]
config: dict[str, any] = {"key": "value"}
unique_ids: set[int] = {1, 2, 3}
coordinates: tuple[int, int] = (3, 4)
```

### 7.2 typing 模块

```python
from typing import (
    Optional, Union, Any,
    List, Dict, Tuple, Set,  # Python 3.9 前需要
    Callable, Iterator, Generator,
    TypeVar, Generic,
    TypedDict, Literal, Annotated,
    overload,
)

# Optional: 可能为 None
def find_agent(name: str) -> Optional[str]:
    return None  # 或返回 str

# Union: 多种类型之一 (Python 3.10+ 可用 |)
def process(input: Union[str, list[str]]) -> str:
    if isinstance(input, list):
        return ", ".join(input)
    return input

# 等价写法 (3.10+)
def process(input: str | list[str]) -> str: ...

# Callable: 函数类型
Handler = Callable[[str, dict], str]

def register_handler(name: str, handler: Handler) -> None:
    pass

# Generic: 泛型
T = TypeVar("T")

class Stack(Generic[T]):
    def __init__(self) -> None:
        self._items: list[T] = []

    def push(self, item: T) -> None:
        self._items.append(item)

    def pop(self) -> T:
        return self._items.pop()

stack: Stack[int] = Stack()
stack.push(1)
```

### 7.3 TypedDict

```python
from typing import TypedDict, Required, NotRequired

class LLMMessage(TypedDict):
    role: Literal["system", "user", "assistant", "tool"]
    content: str

class ToolCall(TypedDict):
    id: str
    type: str
    function: dict[str, str]

class LLMResponse(TypedDict, total=False):
    id: Required[str]
    choices: Required[list[dict]]
    usage: dict[str, int]
    model: str

# 使用
msg: LLMMessage = {"role": "user", "content": "Hello"}
```

### 7.4 Annotated 与 Pydantic

```python
from typing import Annotated
from pydantic import BaseModel, Field

# Pydantic 模型 (Agent 开发最常用)
class AgentConfig(BaseModel):
    name: str = Field(description="Agent 名称")
    model: str = Field(default="claude-sonnet-4-20250514", description="模型 ID")
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int = Field(default=4096, gt=0)
    tools: list[str] = Field(default_factory=list)

# 自动验证
config = AgentConfig(name="my-agent", temperature=0.3)
# config2 = AgentConfig(name="bad", temperature=5.0)  # ValidationError

# 序列化
config.model_dump()           # dict
config.model_dump_json()      # JSON string
```

---

## 8. 错误处理

### 8.1 try/except/finally

```python
try:
    response = call_llm(prompt)
except ConnectionError as e:
    print(f"连接失败: {e}")
    response = fallback_response()
except (TimeoutError, RateLimitError) as e:
    print(f"请求异常: {e}")
    raise
except Exception as e:
    print(f"未知错误: {e}")
    raise
else:
    print("成功（没有异常时执行）")
finally:
    print("总是执行（清理资源）")
```

### 8.2 自定义异常

```python
class AgentError(Exception):
    """Agent 基础异常"""
    pass

class ToolExecutionError(AgentError):
    """工具执行失败"""
    def __init__(self, tool_name: str, message: str, details: dict = None):
        self.tool_name = tool_name
        self.details = details or {}
        super().__init__(f"Tool '{tool_name}' failed: {message}")

class ContextLimitError(AgentError):
    """上下文长度超限"""
    def __init__(self, current_tokens: int, max_tokens: int):
        self.current_tokens = current_tokens
        self.max_tokens = max_tokens
        super().__init__(
            f"Context length {current_tokens} exceeds limit {max_tokens}"
        )

# 使用
try:
    execute_tool("search", {"q": "test"})
except ToolExecutionError as e:
    print(f"工具 {e.tool_name} 失败: {e}")
    print(f"详情: {e.details}")
except ContextLimitError as e:
    print(f"需要截断上下文: {e.current_tokens}/{e.max_tokens}")
```

### 8.3 异常链

```python
def parse_response(raw: str) -> dict:
    try:
        return json.loads(raw)
    except json.JSONDecodeError as e:
        # raise ... from e 保留原始异常
        raise AgentError(f"Failed to parse LLM response") from e
```

### 8.4 调试技巧

```python
import traceback
import logging

# 完整堆栈跟踪
try:
    risky_operation()
except Exception:
    traceback.print_exc()  # 打印完整堆栈
    # 或者
    logging.exception("Operation failed")  # 自动包含堆栈

# 自定义 traceback 格式
def handle_error(e: Exception) -> str:
    return "".join(traceback.format_exception(type(e), e, e.__traceback__))
```

---

## 9. 上下文管理器

### 9.1 with 语句

```python
# 文件操作
with open("data.json", "r") as f:
    data = json.load(f)

# 多个上下文管理器
with open("input.txt") as fin, open("output.txt", "w") as fout:
    fout.write(fin.read())
```

### 9.2 自定义上下文管理器

```python
from contextlib import contextmanager

# 方式一: 类实现
class Timer:
    def __enter__(self):
        self.start = time.time()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.elapsed = time.time() - self.start
        print(f"Elapsed: {self.elapsed:.2f}s")
        return False  # 不吞掉异常

with Timer() as t:
    time.sleep(1)
print(f"Took {t.elapsed}s")

# 方式二: contextmanager 装饰器
@contextmanager
def llm_session(model: str):
    """LLM 会话上下文"""
    print(f"Opening session with {model}")
    session = {"model": model, "messages": []}
    try:
        yield session
    except Exception as e:
        print(f"Session error: {e}")
        raise
    finally:
        print(f"Closing session ({len(session['messages'])} messages)")

with llm_session("claude-sonnet-4-20250514") as session:
    session["messages"].append({"role": "user", "content": "Hi"})
```

### 9.3 suppress 与 redirect

```python
from contextlib import suppress, redirect_stdout, redirect_stderr
import io

# 抑制特定异常
with suppress(FileNotFoundError):
    os.remove("maybe_exists.tmp")  # 文件不存在也不报错

# 重定向输出
buffer = io.StringIO()
with redirect_stdout(buffer):
    print("This goes to buffer")
output = buffer.getvalue()
```

---

## 10. 生成器与迭代器

### 10.1 生成器函数

```python
def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 100):
    """将文本分块 (RAG 中的常用操作)"""
    start = 0
    while start < len(text):
        end = start + chunk_size
        yield text[start:end]
        start = end - overlap

# 使用
for chunk in chunk_text("很长的文档...", chunk_size=500):
    process(chunk)

# 惰性加载
def read_large_file(path: str):
    with open(path) as f:
        for line in f:
            yield line.strip()
```

### 10.2 生成器表达式

```python
# 语法: (expr for item in iterable if condition)
# 圆括号 => 惰性求值

# 统计 token 数 (不加载全部到内存)
total_tokens = sum(
    count_tokens(line)
    for line in read_large_file("corpus.txt")
)

# 带管道的数据处理
def extract_messages(log_lines):
    return (json.loads(line) for line in log_lines if line.startswith("{"))

messages = extract_messages(read_large_file("agent.log"))
first_100 = list(itertools.islice(messages, 100))
```

### 10.3 itertools 实用工具

```python
import itertools

# chain: 连接多个迭代器
all_messages = itertools.chain(system_msgs, user_msgs, tool_msgs)

# islice: 惰性切片
first_10 = list(itertools.islice(generator, 10))

# batched (Python 3.12+)
from itertools import batched
for batch in batched(range(100), 10):
    process_batch(batch)

# tee: 复制迭代器
gen1, gen2 = itertools.tee(my_generator, 2)

# groupby: 分组 (需先排序)
data = sorted(messages, key=lambda m: m["role"])
for role, group in itertools.groupby(data, key=lambda m: m["role"]):
    print(f"{role}: {list(group)}")
```

---

## 11. 常用标准库

### 11.1 json

```python
import json

# 序列化
data = {"model": "claude", "messages": [{"role": "user", "content": "Hi"}]}
json_str = json.dumps(data, ensure_ascii=False, indent=2)

# 反序列化
parsed = json.loads(json_str)

# 文件读写
with open("config.json", "w") as f:
    json.dump(data, f, ensure_ascii=False, indent=2)

with open("config.json") as f:
    config = json.load(f)

# 自定义序列化
class MessageEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, datetime):
            return obj.isoformat()
        if hasattr(obj, "__dict__"):
            return obj.__dict__
        return super().default(obj)

json.dumps(message, cls=MessageEncoder)
```

### 11.2 os 与 pathlib

```python
import os
from pathlib import Path

# pathlib (推荐)
project = Path("/Users/wangwei/project")
config = project / "config" / "settings.yaml"  # 路径拼接
config.exists()                  # 是否存在
config.is_file()                 # 是否是文件
config.suffix                    # '.yaml'
config.stem                      # 'settings'
config.parent                    # 父目录
config.read_text()               # 读取内容
config.write_text("content")     # 写入内容

# 遍历目录
for py_file in project.rglob("*.py"):
    print(py_file)

# 创建目录
(project / "output").mkdir(parents=True, exist_ok=True)

# 环境变量
api_key = os.environ.get("ANTHROPIC_API_KEY", "")
os.environ["OPENAI_API_KEY"] = "sk-..."
```

### 11.3 datetime

```python
from datetime import datetime, timedelta, timezone

# 当前时间
now = datetime.now()
utc_now = datetime.now(timezone.utc)

# 格式化
now.strftime("%Y-%m-%d %H:%M:%S")
datetime.strptime("2025-01-15", "%Y-%m-%d")

# 时间运算
tomorrow = now + timedelta(days=1)
two_hours_ago = now - timedelta(hours=2)

# ISO 格式
now.isoformat()
datetime.fromisoformat("2025-01-15T10:30:00")
```

### 11.4 re (正则表达式)

```python
import re

# 基本匹配
text = "Agent called tool 'search' at 2025-01-15 10:30:00"
pattern = r"tool '(\w+)' at (\d{4}-\d{2}-\d{2})"
match = re.search(pattern, text)
if match:
    tool_name = match.group(1)   # 'search'
    date = match.group(2)        # '2025-01-15'

# findall
all_tools = re.findall(r"tool '(\w+)'", text)

# sub (替换)
cleaned = re.sub(r"\d{4}-\d{2}-\d{2}", "[DATE]", text)

# compile (多次使用时更高效)
TOOL_PATTERN = re.compile(r"tool '(\w+)'")
matches = TOOL_PATTERN.findall(text)

# 常见 Agent 相关正则
JSON_PATTERN = re.compile(r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}')
CODE_BLOCK = re.compile(r'```(\w*)\n(.*?)```', re.DOTALL)
```

### 11.5 typing (补充)

```python
from typing import overload, TypeGuard, assert_never

# overload: 函数重载
@overload
def parse(input: str) -> dict: ...
@overload
def parse(input: bytes) -> list: ...

def parse(input: str | bytes) -> dict | list:
    if isinstance(input, str):
        return json.loads(input)
    return msgpack.unpackb(input)

# TypeGuard: 类型窄化
def is_string_list(val: list[object]) -> TypeGuard[list[str]]:
    return all(isinstance(x, str) for x in val)

def process(items: list[object]):
    if is_string_list(items):
        # 此处 items 被推断为 list[str]
        print(", ".join(items))
```

### 11.6 functools 补充

```python
import functools

# lru_cache: 缓存函数结果
@functools.lru_cache(maxsize=128)
def count_tokens(text: str) -> int:
    # 昂贵的计算
    return len(text.split())

# partial: 部分应用
from functools import partial
call_claude = partial(call_llm, model="claude-sonnet-4-20250514", temperature=0)
call_claude("Hello")  # 只需传 prompt

# reduce
from functools import reduce
total = reduce(lambda acc, x: acc + x, [1, 2, 3, 4], 0)  # 10
```

---

## 12. pip 与虚拟环境

### 12.1 虚拟环境

```bash
# 创建虚拟环境
python -m venv .venv

# 激活
source .venv/bin/activate        # macOS/Linux
.venv\Scripts\activate           # Windows

# 退出
deactivate

# 查看已安装的包
pip list
pip show anthropic
```

### 12.2 依赖管理

```bash
# 安装
pip install anthropic openai litellm
pip install anthropic==0.42.0        # 指定版本
pip install "anthropic>=0.40,<1.0"   # 版本范围

# 从 requirements.txt 安装
pip install -r requirements.txt

# 导出依赖
pip freeze > requirements.txt

# 升级
pip install --upgrade anthropic

# 卸载
pip uninstall anthropic
```

### 12.3 requirements.txt 示例

```text
# AI Agent 项目常用依赖
anthropic>=0.42.0
openai>=1.60.0
litellm>=1.50.0
pydantic>=2.0
python-dotenv>=1.0
tiktoken>=0.7.0
chromadb>=0.4.0
langchain>=0.3.0
pytest>=8.0
ruff>=0.5.0
mypy>=1.10.0
```

### 12.4 现代工具

```bash
# uv: 极速 Python 包管理器 (推荐)
uv venv                       # 创建虚拟环境
uv pip install anthropic      # 安装包
uv pip compile requirements.in  # 锁定版本

# pipx: 全局安装 CLI 工具
pipx install ruff
pipx install pre-commit
```

---

## 13. 实用技巧与模式

### 13.1 枚举

```python
from enum import Enum

class AgentState(Enum):
    IDLE = "idle"
    THINKING = "thinking"
    EXECUTING = "executing"
    ERROR = "error"

state = AgentState.THINKING
if state == AgentState.THINKING:
    print("Agent is thinking...")

# 用在 match 语句 (Python 3.10+)
match state:
    case AgentState.IDLE:
        print("Waiting...")
    case AgentState.THINKING:
        print("Processing...")
    case AgentState.ERROR:
        print("Something went wrong")
```

### 13.2 dataclass 作为函数返回值

```python
from dataclasses import dataclass

@dataclass
class ParseResult:
    success: bool
    data: dict | None = None
    error: str | None = None

def parse_llm_output(raw: str) -> ParseResult:
    try:
        return ParseResult(True, json.loads(raw))
    except json.JSONDecodeError as e:
        return ParseResult(False, error=str(e))

result = parse_llm_output('{"answer": 42}')
if result.success:
    print(result.data)
```

### 13.3 简易注册表模式

```python
class ToolRegistry:
    _tools: dict[str, callable] = {}

    @classmethod
    def register(cls, name: str):
        def decorator(func):
            cls._tools[name] = func
            return func
        return decorator

    @classmethod
    def get(cls, name: str) -> callable:
        return cls._tools.get(name)

    @classmethod
    def all_tools(cls) -> dict:
        return dict(cls._tools)

@ToolRegistry.register("search")
def search(query: str) -> str:
    return f"Results for: {query}"

@ToolRegistry.register("browse")
def browse(url: str) -> str:
    return f"Content of: {url}"

# 使用
tool = ToolRegistry.get("search")
tool("python agents")
```

### 13.4 配置管理模式

```python
from dataclasses import dataclass, field
from pathlib import Path
import json

@dataclass
class Config:
    model: str = "claude-sonnet-4-20250514"
    temperature: float = 0.7
    max_tokens: int = 4096
    api_key: str = ""
    log_level: str = "INFO"

    @classmethod
    def from_file(cls, path: str | Path) -> "Config":
        data = json.loads(Path(path).read_text())
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})

    @classmethod
    def from_env(cls) -> "Config":
        import os
        return cls(
            model=os.environ.get("LLM_MODEL", cls.model),
            api_key=os.environ.get("ANTHROPIC_API_KEY", ""),
        )

    def to_dict(self) -> dict:
        d = self.__dict__.copy()
        d.pop("api_key", None)  # 不序列化敏感信息
        return d
```

### 13.5 常用 one-liners

```python
# 扁平化嵌套列表
flat = [x for xs in nested for x in xs]

# 字典按值排序
sorted_dict = dict(sorted(d.items(), key=lambda x: x[1]))

# 去重且保持顺序
unique = list(dict.fromkeys(items))

# 合并多个字典
merged = {**dict1, **dict2, **dict3}

# 安全获取嵌套字典
value = nested_dict.get("a", {}).get("b", {}).get("c", default)

# 条件赋值
result = value if condition else default

# 批量赋值
a, b, c = 1, 2, 3

# 交换变量
a, b = b, a

# 用 walrus operator (:=) 减少重复计算
if (n := len(data)) > 10:
    print(f"Got {n} items, which is too many")
```

---

> **提示**: 本速查手册侧重于 AI Agent 开发中最高频使用的 Python 特性。
> 更完整的 Python 参考请查阅 [官方文档](https://docs.python.org/3/)。
