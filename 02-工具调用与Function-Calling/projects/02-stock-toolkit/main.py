"""
stock-toolkit — 投研工具集（akshare 封装）

6 个投研工具，能被 LLM 正确调用。
"""
import akshare as ak
import pandas as pd
import anthropic
import json
from dotenv import load_dotenv

load_dotenv()
client = anthropic.Anthropic()

# 工具定义
TOOLS = [
    {
        "name": "get_realtime_quote",
        "description": "获取股票实时行情（价格、涨跌幅、成交量）。输入股票代码如 600519。",
        "input_schema": {
            "type": "object",
            "properties": {"symbol": {"type": "string", "description": "股票代码"}},
            "required": ["symbol"]
        }
    },
    {
        "name": "get_history_data",
        "description": "获取历史K线数据。输入股票代码和天数。",
        "input_schema": {
            "type": "object",
            "properties": {
                "symbol": {"type": "string", "description": "股票代码"},
                "days": {"type": "integer", "description": "天数", "default": 30}
            },
            "required": ["symbol"]
        }
    },
    {
        "name": "get_sector_data",
        "description": "获取今日行业板块涨跌排名。",
        "input_schema": {"type": "object", "properties": {}}
    },
]

# 工具实现
def get_realtime_quote(symbol: str) -> str:
    try:
        df = ak.stock_zh_a_spot_em()
        row = df[df["代码"] == symbol]
        if row.empty: return f"未找到 {symbol}"
        r = row.iloc[0]
        return f"{r['名称']}({symbol}): 价格{r['最新价']}, 涨跌{r['涨跌幅']}%, 量{r['成交量']}"
    except Exception as e:
        return f"失败: {e}"

def get_history_data(symbol: str, days: int = 30) -> str:
    try:
        start = (pd.Timestamp.now() - pd.Timedelta(days=days)).strftime("%Y%m%d")
        df = ak.stock_zh_a_hist(symbol=symbol, period="daily", start_date=start, adjust="qfq")
        if df.empty: return f"未找到 {symbol}"
        recent = df.tail(5)
        return "\n".join(f"{r['日期']}: 收{r['收盘']} 量{r['成交量']}" for _, r in recent.iterrows())
    except Exception as e:
        return f"失败: {e}"

def get_sector_data() -> str:
    try:
        df = ak.stock_board_industry_name_em()
        top = df.head(10)
        return "\n".join(f"{r['板块名称']}: {r.get('涨跌幅','N/A')}%" for _, r in top.iterrows())
    except Exception as e:
        return f"失败: {e}"

REGISTRY = {
    "get_realtime_quote": lambda **kw: get_realtime_quote(kw["symbol"]),
    "get_history_data": lambda **kw: get_history_data(kw["symbol"], kw.get("days", 30)),
    "get_sector_data": lambda **kw: get_sector_data(),
}

def agent_loop(msg: str) -> str:
    messages = [{"role": "user", "content": msg}]
    for _ in range(5):
        resp = client.messages.create(model="claude-sonnet-4-20250514", max_tokens=2048, tools=TOOLS, messages=messages)
        messages.append({"role": "assistant", "content": resp.content})
        calls = [b for b in resp.content if b.type == "tool_use"]
        if not calls:
            return "\n".join(b.text for b in resp.content if b.type == "text")
        results = []
        for tc in calls:
            fn = REGISTRY.get(tc.name)
            r = fn(**tc.input) if fn else f"未知工具: {tc.name}"
            print(f"  🔧 {tc.name} → {r[:80]}")
            results.append({"type": "tool_result", "tool_use_id": tc.id, "content": r})
        messages.append({"role": "user", "content": results})
    return "达到最大迭代次数"

if __name__ == "__main__":
    print("📈 投研工具集")
    print("示例: 茅台现在多少钱？ / 最近板块涨跌怎么样？")
    while True:
        user = input("\n你: ")
        if user.lower() == "quit": break
        print(f"\n🤖: {agent_loop(user)}")
