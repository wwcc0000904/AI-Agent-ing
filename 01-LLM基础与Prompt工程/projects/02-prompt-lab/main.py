"""
prompt-lab — Prompt Engineering 实验室

10 个递进式实验，掌握 Prompt Engineering 核心技术。
"""
import anthropic
import json
import time
from dotenv import load_dotenv

load_dotenv()

client = anthropic.Anthropic()
MODEL = "claude-sonnet-4-20250514"


def call(prompt: str, system: str = "", temperature: float = 0.7) -> str:
    """调用 Claude"""
    kwargs = {
        "model": MODEL,
        "max_tokens": 2048,
        "temperature": temperature,
        "messages": [{"role": "user", "content": prompt}],
    }
    if system:
        kwargs["system"] = system
    response = client.messages.create(**kwargs)
    return response.content[0].text


def run_experiment(name: str, fn):
    """运行实验并打印结果"""
    print(f"\n{'='*50}")
    print(f"  实验: {name}")
    print(f"{'='*50}")
    try:
        fn()
    except Exception as e:
        print(f"  ❌ 错误: {e}")


# ============================================================
# 实验 1: Zero-shot vs Few-shot
# ============================================================
def experiment_1():
    """对比 Zero-shot 和 Few-shot 的效果"""
    # Zero-shot
    result_zero = call("将以下文本分类为正面/负面/中性：\n\n文本：这家公司利润大幅增长，前景看好。\n分类：")
    print(f"Zero-shot: {result_zero}")

    # Few-shot
    result_few = call("""将以下文本分类为正面/负面/中性。

文本：公司利润大幅增长，前景看好。
分类：正面

文本：产品召回事件导致股价暴跌。
分类：负面

文本：公司发布了常规季度报告。
分类：中性

文本：这家公司利润大幅增长，前景看好。
分类：""")
    print(f"Few-shot: {result_few}")


# ============================================================
# 实验 2: Chain-of-Thought
# ============================================================
def experiment_2():
    """对比有无 CoT 的推理效果"""
    question = "一个投资者以每股 100 元买入 1000 股，股价涨到 120 元后卖出一半，剩余股票跌到 90 元时全部卖出。总盈亏是多少？"

    # 无 CoT
    result_no_cot = call(question)
    print(f"无 CoT: {result_no_cot}")

    # 有 CoT
    result_cot = call(f"{question}\n\n请一步一步思考：")
    print(f"有 CoT: {result_cot}")


# ============================================================
# 实验 3: 结构化输出
# ============================================================
def experiment_3():
    """练习 JSON 结构化输出"""
    prompt = """分析以下股票，以 JSON 格式输出：

股票：贵州茅台（600519）
当前价格：1850 元
市盈率：30
行业：白酒

输出格式（严格 JSON）：
{
    "stock": "股票名称",
    "price": 当前价格,
    "valuation": "低估/合理/高估",
    "risk": "低/中/高",
    "recommendation": "买入/持有/卖出",
    "reason": "一句话理由"
}"""
    result = call(prompt, temperature=0)
    print(f"原始输出:\n{result}")

    # 尝试解析 JSON
    try:
        data = json.loads(result)
        print(f"\n✅ JSON 解析成功: {json.dumps(data, ensure_ascii=False, indent=2)}")
    except json.JSONDecodeError as e:
        print(f"\n❌ JSON 解析失败: {e}")
        print("提示：试试用 ```json 包裹，或使用工具调用强制 JSON 输出")


# ============================================================
# 实验 4: 角色扮演
# ============================================================
def experiment_4():
    """对比不同角色的回答风格"""
    question = "茅台值得投资吗？"

    # 普通模式
    result_normal = call(question)
    print(f"普通模式:\n{result_normal[:200]}...\n")

    # 角色扮演
    result_role = call(
        question,
        system="你是一位有 20 年经验的 A 股投资分析师。你的风格是严谨、数据驱动，从不给出没有依据的建议。回答控制在 200 字以内。"
    )
    print(f"角色扮演:\n{result_role[:200]}...")


# ============================================================
# 实验 5: 温度参数影响
# ============================================================
def experiment_5():
    """对比不同温度的效果"""
    prompt = "写一个关于股票的比喻，10 个字以内。"

    for temp in [0, 0.3, 0.7, 1.0]:
        results = [call(prompt, temperature=temp) for _ in range(3)]
        print(f"温度 {temp}: {results}")


# ============================================================
# 实验 6-10: 更多实验（骨架）
# ============================================================
def experiment_6():
    """Prompt 长度 vs 质量"""
    print("TODO: 对比简短 prompt 和详细 prompt 的效果差异")

def experiment_7():
    """中文 vs 英文 Prompt"""
    result_cn = call("用一句话解释市盈率。")
    result_en = call("Explain P/E ratio in one sentence.")
    print(f"中文: {result_cn}")
    print(f"英文: {result_en}")

def experiment_8():
    """系统提示设计"""
    prompts = [
        "你是助手。",
        "你是专业的金融分析师，擅长 A 股分析。请用数据说话。",
        "你是初学者友好的金融教育者。用简单的语言解释复杂概念。",
    ]
    for sys in prompts:
        result = call("什么是市盈率？", system=sys)
        print(f"系统提示: {sys[:30]}...")
        print(f"回答: {result[:100]}...\n")

def experiment_9():
    """多轮对话管理"""
    print("TODO: 实现多轮对话，观察上下文如何影响回答")

def experiment_10():
    """错误处理和重试"""
    print("TODO: 模拟 API 错误，实现重试逻辑")


# ============================================================
# 主程序
# ============================================================
if __name__ == "__main__":
    print("🔬 Prompt Engineering 实验室")
    print("共 10 个实验，逐一运行\n")

    experiments = [
        ("Zero-shot vs Few-shot", experiment_1),
        ("Chain-of-Thought", experiment_2),
        ("结构化输出 (JSON)", experiment_3),
        ("角色扮演", experiment_4),
        ("温度参数影响", experiment_5),
        ("Prompt 长度 vs 质量", experiment_6),
        ("中文 vs 英文", experiment_7),
        ("系统提示设计", experiment_8),
        ("多轮对话管理", experiment_9),
        ("错误处理和重试", experiment_10),
    ]

    for name, fn in experiments:
        run_experiment(name, fn)
        input("\n按 Enter 继续下一个实验...")
