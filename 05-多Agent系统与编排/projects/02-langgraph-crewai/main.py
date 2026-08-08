"""
langgraph-crewai — LangGraph 投研分析流水线

用 LangGraph 实现投研分析 DAG：
  数据采集 → [技术分析, 基本面分析, 情绪分析] → 综合报告
"""
from typing import TypedDict, Annotated
from langgraph.graph import StateGraph, END
import operator
import anthropic
from dotenv import load_dotenv

load_dotenv()
client = anthropic.Anthropic()

# ============================================================
# 状态定义
# ============================================================
class ResearchState(TypedDict):
    stock_symbol: str
    market_data: str
    technical_result: str
    fundamental_result: str
    sentiment_result: str
    final_report: str
    messages: Annotated[list, operator.add]


def call_llm(system: str, prompt: str) -> str:
    resp = client.messages.create(
        model="claude-haiku-4-5-20251001",  # 小模型，快速便宜
        max_tokens=1024,
        system=system,
        messages=[{"role": "user", "content": prompt}],
    )
    return resp.content[0].text


# ============================================================
# 节点函数
# ============================================================
def collect_data(state: ResearchState) -> dict:
    """数据采集节点"""
    symbol = state["stock_symbol"]
    # 用 akshare 获取数据
    try:
        import akshare as ak
        import pandas as pd

        # 实时行情
        df = ak.stock_zh_a_spot_em()
        row = df[df["代码"] == symbol]
        quote = f"{row.iloc[0]['名称']}: 价格{row.iloc[0]['最新价']}, 涨跌{row.iloc[0]['涨跌幅']}%" if not row.empty else "无数据"

        # 历史数据
        start = (pd.Timestamp.now() - pd.Timedelta(days=30)).strftime("%Y%m%d")
        hist = ak.stock_zh_a_hist(symbol=symbol, period="daily", start_date=start, adjust="qfq")
        recent = hist.tail(5).to_string() if not hist.empty else "无数据"

        market_data = f"实时行情:\n{quote}\n\n最近5日:\n{recent}"
    except Exception as e:
        market_data = f"数据获取失败: {e}"

    return {"market_data": market_data}


def technical_analysis(state: ResearchState) -> dict:
    """技术分析节点"""
    result = call_llm(
        "你是技术分析专家。基于K线数据，分析趋势和关键价位。控制在200字内。",
        f"分析以下股票数据的技术面：\n{state['market_data']}"
    )
    return {"technical_result": result}


def fundamental_analysis(state: ResearchState) -> dict:
    """基本面分析节点"""
    result = call_llm(
        "你是基本面分析专家。分析公司财务和估值。控制在200字内。",
        f"分析 {state['stock_symbol']} 的基本面。基于：\n{state['market_data']}"
    )
    return {"fundamental_result": result}


def sentiment_analysis(state: ResearchState) -> dict:
    """情绪分析节点"""
    result = call_llm(
        "你是市场情绪分析专家。分析市场情绪和资金面。控制在200字内。",
        f"分析 {state['stock_symbol']} 的市场情绪。基于：\n{state['market_data']}"
    )
    return {"sentiment_result": result}


def generate_report(state: ResearchState) -> dict:
    """综合报告节点"""
    prompt = f"""综合以下三个维度的分析，生成投资研报：

【技术面】
{state['technical_result']}

【基本面】
{state['fundamental_result']}

【情绪面】
{state['sentiment_result']}

要求：
1. 明确的投资建议（买入/持有/卖出）
2. 3个关键理由
3. 主要风险提示
4. 控制在300字内"""

    result = call_llm("你是资深投资顾问。综合多维度分析给出投资建议。", prompt)
    return {"final_report": result}


# ============================================================
# 构建 LangGraph
# ============================================================
def build_research_graph():
    """构建投研分析 DAG"""
    graph = StateGraph(ResearchState)

    # 添加节点
    graph.add_node("collect_data", collect_data)
    graph.add_node("technical", technical_analysis)
    graph.add_node("fundamental", fundamental_analysis)
    graph.add_node("sentiment", sentiment_analysis)
    graph.add_node("report", generate_report)

    # 定义边（数据采集后并行分析）
    graph.set_entry_point("collect_data")
    graph.add_edge("collect_data", "technical")
    graph.add_edge("collect_data", "fundamental")
    graph.add_edge("collect_data", "sentiment")
    graph.add_edge("technical", "report")
    graph.add_edge("fundamental", "report")
    graph.add_edge("sentiment", "report")
    graph.add_edge("report", END)

    return graph.compile()


# ============================================================
# 运行
# ============================================================
if __name__ == "__main__":
    print("📊 LangGraph 投研分析流水线")
    print("=" * 50)

    app = build_research_graph()

    symbol = input("输入股票代码（如 600519）: ").strip()
    if not symbol:
        symbol = "600519"

    print(f"\n分析 {symbol} 中...\n")
    result = app.invoke({
        "stock_symbol": symbol,
        "market_data": "",
        "technical_result": "",
        "fundamental_result": "",
        "sentiment_result": "",
        "final_report": "",
        "messages": [],
    })

    print("=" * 50)
    print("📊 投资研报")
    print("=" * 50)
    print(result["final_report"])
