"""
multi-agent — 多 Agent 协作实验

实现 3 种模式：顺序、并行、层级
"""
import asyncio
import anthropic
from dotenv import load_dotenv

load_dotenv()
client = anthropic.Anthropic()

def call_agent(system: str, user_msg: str) -> str:
    resp = client.messages.create(
        model="claude-sonnet-4-20250514", max_tokens=2048,
        system=system, messages=[{"role": "user", "content": user_msg}],
    )
    return resp.content[0].text

# 定义 Agent 角色
AGENTS = {
    "数据采集": "你是数据采集专家。用 akshare 获取股票数据并整理。",
    "技术分析": "你是技术分析专家。基于数据给出技术面判断。",
    "基本面分析": "你是基本面分析专家。基于财务数据给出判断。",
    "综合决策": "你是投资决策专家。综合各方面分析给出最终建议。",
}

def sequential(task: str, names: list[str]) -> str:
    """顺序流水线"""
    result = task
    for name in names:
        print(f"  📋 {name} 处理中...")
        result = call_agent(AGENTS[name], result)
        print(f"  ✅ {name} 完成")
    return result

def hierarchical(task: str, manager: str, workers: list[str]) -> str:
    """层级结构"""
    # Manager 制定计划
    plan = call_agent(AGENTS[manager], f"任务：{task}\n请制定分析计划。")
    print(f"  📋 Manager 计划: {plan[:100]}...")

    # Workers 执行
    results = []
    for w in workers:
        r = call_agent(AGENTS[w], f"任务：{task}\n参考计划：{plan}")
        results.append(f"[{w}] {r}")
        print(f"  ✅ {w} 完成")

    # Manager 汇总
    return call_agent(AGENTS[manager], f"任务：{task}\n各专家结果：\n" + "\n".join(results))

if __name__ == "__main__":
    print("🤖 多 Agent 协作实验")
    task = "分析茅台（600519）的投资价值"
    print(f"任务: {task}\n")

    print("=== 顺序流水线 ===")
    result = sequential(task, ["数据采集", "技术分析", "综合决策"])
    print(f"\n结果: {result[:200]}...\n")

    print("=== 层级结构 ===")
    result = hierarchical(task, "综合决策", ["技术分析", "基本面分析"])
    print(f"\n结果: {result[:200]}...")
