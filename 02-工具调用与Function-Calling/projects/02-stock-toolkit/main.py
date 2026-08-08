"""
stock-toolkit — 投研工具集（akshare 封装）

6 个投研工具：
1. get_realtime_quote — 实时行情
2. get_history_data — 历史K线
3. get_financial_data — 财务指标
4. get_money_flow — 资金流向
5. get_sector_data — 板块涨跌
6. get_stock_news — 公司新闻/公告
"""
import json
from datetime import datetime
import pandas as pd
import anthropic
from dotenv import load_dotenv

load_dotenv()
client = anthropic.Anthropic()


# ============================================================
# 工具定义
# ============================================================
TOOLS = [
    {
        "name": "get_realtime_quote",
        "description": "获取A股股票实时行情，包括最新价、涨跌幅、成交量、成交额。输入6位股票代码。",
        "input_schema": {
            "type": "object",
            "properties": {
                "symbol": {"type": "string", "description": "6位股票代码，如 600519（茅台）、000001（平安银行）"}
            },
            "required": ["symbol"]
        }
    },
    {
        "name": "get_history_data",
        "description": "获取股票历史K线数据（日线），包含开高低收、成交量、成交额、涨跌幅。支持指定天数。",
        "input_schema": {
            "type": "object",
            "properties": {
                "symbol": {"type": "string", "description": "6位股票代码"},
                "days": {"type": "integer", "description": "查询最近N天数据，默认30", "default": 30}
            },
            "required": ["symbol"]
        }
    },
    {
        "name": "get_financial_data",
        "description": "获取上市公司主要财务指标，包括每股收益、净资产收益率、资产负债率等。",
        "input_schema": {
            "type": "object",
            "properties": {
                "symbol": {"type": "string", "description": "6位股票代码"}
            },
            "required": ["symbol"]
        }
    },
    {
        "name": "get_money_flow",
        "description": "获取个股资金流向数据，包括主力、超大单、大单、中单、小单的净流入金额。",
        "input_schema": {
            "type": "object",
            "properties": {
                "symbol": {"type": "string", "description": "6位股票代码"}
            },
            "required": ["symbol"]
        }
    },
    {
        "name": "get_sector_data",
        "description": "获取今日A股行业板块涨跌排名，显示涨幅前10和跌幅前10的板块。",
        "input_schema": {
            "type": "object",
            "properties": {},
            "required": []
        }
    },
    {
        "name": "get_stock_news",
        "description": "获取指定股票的最新新闻和公告标题。",
        "input_schema": {
            "type": "object",
            "properties": {
                "symbol": {"type": "string", "description": "6位股票代码"}
            },
            "required": ["symbol"]
        }
    },
]


# ============================================================
# 工具实现
# ============================================================
def get_realtime_quote(symbol: str) -> str:
    """获取实时行情"""
    try:
        import akshare as ak
        df = ak.stock_zh_a_spot_em()
        row = df[df["代码"] == symbol]
        if row.empty:
            return f"未找到股票 {symbol}，请检查代码是否正确"
        r = row.iloc[0]
        return (
            f"📊 {r['名称']}({symbol})\n"
            f"  最新价: {r['最新价']} 元\n"
            f"  涨跌幅: {r['涨跌幅']}%\n"
            f"  涨跌额: {r['涨跌额']}\n"
            f"  成交量: {r['成交量']}\n"
            f"  成交额: {r['成交额']}\n"
            f"  换手率: {r.get('换手率', 'N/A')}%\n"
            f"  市盈率: {r.get('市盈率-动态', 'N/A')}"
        )
    except Exception as e:
        return f"获取行情失败: {e}"

def get_history_data(symbol: str, days: int = 30) -> str:
    """获取历史K线"""
    try:
        import akshare as ak
        start = (pd.Timestamp.now() - pd.Timedelta(days=days)).strftime("%Y%m%d")
        end = pd.Timestamp.now().strftime("%Y%m%d")
        df = ak.stock_zh_a_hist(symbol=symbol, period="daily", start_date=start, end_date=end, adjust="qfq")
        if df.empty:
            return f"未找到 {symbol} 的历史数据"
        # 统计信息
        latest = df.iloc[-1]
        highest = df["最高"].max()
        lowest = df["最低"].min()
        avg_vol = df["成交量"].mean()
        result = (
            f"📈 {symbol} 最近 {len(df)} 个交易日:\n"
            f"  最新: {latest['日期']} 收盘 {latest['收盘']}\n"
            f"  最高: {highest} | 最低: {lowest}\n"
            f"  平均成交量: {avg_vol:.0f}\n\n"
            f"最近5日:\n"
        )
        for _, r in df.tail(5).iterrows():
            result += f"  {r['日期']}: 开{r['开盘']} 高{r['最高']} 低{r['最低']} 收{r['收盘']} 涨跌{r['涨跌幅']}%\n"
        return result
    except Exception as e:
        return f"获取历史数据失败: {e}"

def get_financial_data(symbol: str) -> str:
    """获取财务指标"""
    try:
        import akshare as ak
        df = ak.stock_financial_analysis_indicator(symbol=symbol)
        if df.empty:
            return f"未找到 {symbol} 的财务数据"
        latest = df.iloc[0]
        period = latest.get("日期", "N/A")
        return (
            f"💰 {symbol} 财务指标 ({period}):\n"
            f"  每股收益: {latest.get('摊薄每股收益(元)', 'N/A')} 元\n"
            f"  每股净资产: {latest.get('每股净资产_调整后(元)', 'N/A')} 元\n"
            f"  净资产收益率: {latest.get('净资产收益率_摊薄(%)', 'N/A')}%\n"
            f"  资产负债率: {latest.get('资产负债率(%)', 'N/A')}%\n"
            f"  流动比率: {latest.get('流动比率', 'N/A')}\n"
            f"  速动比率: {latest.get('速动比率', 'N/A')}"
        )
    except Exception as e:
        return f"获取财务数据失败: {e}"

def get_money_flow(symbol: str) -> str:
    """获取资金流向"""
    try:
        import akshare as ak
        df = ak.stock_individual_fund_flow(stock=symbol, market="sh")
        if df.empty:
            # 尝试深圳
            df = ak.stock_individual_fund_flow(stock=symbol, market="sz")
        if df.empty:
            return f"未找到 {symbol} 的资金流向"
        latest = df.iloc[-1]
        return (
            f"💰 {symbol} 资金流向 ({latest.get('日期', 'N/A')}):\n"
            f"  主力净流入: {latest.get('主力净流入-净额', 'N/A')}\n"
            f"  超大单净流入: {latest.get('超大单净流入-净额', 'N/A')}\n"
            f"  大单净流入: {latest.get('大单净流入-净额', 'N/A')}\n"
            f"  中单净流入: {latest.get('中单净流入-净额', 'N/A')}\n"
            f"  小单净流入: {latest.get('小单净流入-净额', 'N/A')}"
        )
    except Exception as e:
        return f"获取资金流向失败: {e}"

def get_sector_data() -> str:
    """获取板块涨跌"""
    try:
        import akshare as ak
        df = ak.stock_board_industry_name_em()
        if df.empty:
            return "未获取到板块数据"
        top = df.head(10)
        bottom = df.tail(10).iloc[::-1]
        result = "📈 涨幅前10板块:\n"
        for _, r in top.iterrows():
            result += f"  {r['板块名称']}: {r.get('涨跌幅', 'N/A')}%\n"
        result += "\n📉 跌幅前10板块:\n"
        for _, r in bottom.iterrows():
            result += f"  {r['板块名称']}: {r.get('涨跌幅', 'N/A')}%\n"
        return result
    except Exception as e:
        return f"获取板块数据失败: {e}"

def get_stock_news(symbol: str) -> str:
    """获取股票新闻"""
    try:
        import akshare as ak
        df = ak.stock_news_em(symbol=symbol)
        if df.empty:
            return f"未找到 {symbol} 的新闻"
        result = f"📰 {symbol} 最新新闻:\n"
        for _, r in df.head(8).iterrows():
            title = r.get("新闻标题", "N/A")
            date = r.get("发布时间", "N/A")
            result += f"  [{date}] {title}\n"
        return result
    except Exception as e:
        return f"获取新闻失败: {e}"


# ============================================================
# 工具注册表
# ============================================================
REGISTRY = {
    "get_realtime_quote": lambda **kw: get_realtime_quote(kw["symbol"]),
    "get_history_data": lambda **kw: get_history_data(kw["symbol"], kw.get("days", 30)),
    "get_financial_data": lambda **kw: get_financial_data(kw["symbol"]),
    "get_money_flow": lambda **kw: get_money_flow(kw["symbol"]),
    "get_sector_data": lambda **kw: get_sector_data(),
    "get_stock_news": lambda **kw: get_stock_news(kw["symbol"]),
}


# ============================================================
# Agent Loop
# ============================================================
def agent_loop(user_message: str, max_iterations: int = 5) -> str:
    """投研 Agent Loop"""
    system = """你是天玑投研助手，专业分析 A 股市场。
你可以使用 6 个工具获取数据：实时行情、历史K线、财务指标、资金流向、板块涨跌、公司新闻。
请根据用户问题，选择合适的工具获取数据，然后给出专业的分析和建议。
重要提示：所有分析仅供参考，不构成投资建议。"""

    messages = [{"role": "user", "content": user_message}]

    for iteration in range(max_iterations):
        response = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=4096,
            system=system,
            tools=TOOLS,
            messages=messages,
        )
        messages.append({"role": "assistant", "content": response.content})

        tool_calls = [b for b in response.content if b.type == "tool_use"]
        if not tool_calls:
            return "\n".join(b.text for b in response.content if b.type == "text")

        tool_results = []
        for tc in tool_calls:
            fn = REGISTRY.get(tc.name)
            if fn:
                try:
                    result = fn(**tc.input)
                except Exception as e:
                    result = f"工具异常: {e}"
            else:
                result = f"未知工具: {tc.name}"

            print(f"  🔧 [{iteration+1}] {tc.name}({json.dumps(tc.input, ensure_ascii=False)})")
            print(f"     → {result[:120]}{'...' if len(result) > 120 else ''}")
            print()

            tool_results.append({
                "type": "tool_result",
                "tool_use_id": tc.id,
                "content": result,
            })

        messages.append({"role": "user", "content": tool_results})

    return "达到最大迭代次数。"


# ============================================================
# 主程序
# ============================================================
if __name__ == "__main__":
    print("=" * 50)
    print("  📈 天玑投研工具集 — 6 个投研工具")
    print("=" * 50)
    print("\n可用工具: 实时行情 / 历史K线 / 财务指标 / 资金流向 / 板块涨跌 / 公司新闻")
    print("\n示例问题:")
    print("  • 茅台现在多少钱？")
    print("  • 分析一下比亚迪最近的走势")
    print("  • 今天板块涨跌怎么样？")
    print("  • 对比茅台和五粮液的财务数据")
    print("\n输入 'quit' 退出\n")

    while True:
        user_input = input("你: ").strip()
        if not user_input:
            continue
        if user_input.lower() == "quit":
            break

        response = agent_loop(user_input)
        print(f"\n🤖 天玑: {response}\n")
