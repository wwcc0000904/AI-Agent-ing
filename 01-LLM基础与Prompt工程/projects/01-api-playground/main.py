"""
api-playground — 多 Provider LLM API 统一调用实验

功能：
1. Claude / OpenAI / DeepSeek 基础调用
2. 流式输出
3. 多轮对话
4. Token 计数和成本计算
"""
import os
import time
from dotenv import load_dotenv

load_dotenv()

# ============================================================
# Provider 1: Claude (Anthropic)
# ============================================================
def call_claude(prompt: str, system: str = "", stream: bool = False) -> str:
    """调用 Claude API"""
    import anthropic

    client = anthropic.Anthropic()
    messages = [{"role": "user", "content": prompt}]
    kwargs = {
        "model": "claude-sonnet-4-20250514",
        "max_tokens": 2048,
        "messages": messages,
    }
    if system:
        kwargs["system"] = system

    if stream:
        print("🤖 Claude (streaming): ", end="", flush=True)
        full_text = ""
        with client.messages.stream(**kwargs) as s:
            for text in s.text_stream:
                print(text, end="", flush=True)
                full_text += text
        print()
        return full_text
    else:
        response = client.messages.create(**kwargs)
        return response.content[0].text


# ============================================================
# Provider 2: OpenAI
# ============================================================
def call_openai(prompt: str, system: str = "", stream: bool = False) -> str:
    """调用 OpenAI API"""
    from openai import OpenAI

    client = OpenAI()
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    kwargs = {
        "model": "gpt-4o",
        "messages": messages,
        "max_tokens": 2048,
    }

    if stream:
        print("🤖 OpenAI (streaming): ", end="", flush=True)
        full_text = ""
        response = client.chat.completions.create(**kwargs, stream=True)
        for chunk in response:
            if chunk.choices[0].delta.content:
                text = chunk.choices[0].delta.content
                print(text, end="", flush=True)
                full_text += text
        print()
        return full_text
    else:
        response = client.chat.completions.create(**kwargs)
        return response.choices[0].message.content


# ============================================================
# Provider 3: DeepSeek
# ============================================================
def call_deepseek(prompt: str, system: str = "", stream: bool = False) -> str:
    """调用 DeepSeek API（兼容 OpenAI 格式）"""
    from openai import OpenAI

    client = OpenAI(
        api_key=os.getenv("DEEPSEEK_API_KEY"),
        base_url="https://api.deepseek.com/v1",
    )
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    kwargs = {
        "model": "deepseek-chat",
        "messages": messages,
        "max_tokens": 2048,
    }

    if stream:
        print("🤖 DeepSeek (streaming): ", end="", flush=True)
        full_text = ""
        response = client.chat.completions.create(**kwargs, stream=True)
        for chunk in response:
            if chunk.choices[0].delta.content:
                text = chunk.choices[0].delta.content
                print(text, end="", flush=True)
                full_text += text
        print()
        return full_text
    else:
        response = client.chat.completions.create(**kwargs)
        return response.choices[0].message.content


# ============================================================
# 统一调用
# ============================================================
def call_llm(
    prompt: str,
    provider: str = "claude",
    system: str = "",
    stream: bool = False,
) -> str:
    """统一调用接口"""
    providers = {
        "claude": call_claude,
        "openai": call_openai,
        "deepseek": call_deepseek,
    }
    fn = providers.get(provider)
    if not fn:
        raise ValueError(f"未知 provider: {provider}. 可选: {list(providers.keys())}")
    return fn(prompt, system, stream)


# ============================================================
# Token 计数
# ============================================================
def count_tokens(text: str) -> int:
    """计算 token 数"""
    try:
        import tiktoken
        enc = tiktoken.get_encoding("cl100k_base")
        return len(enc.encode(text))
    except ImportError:
        return len(text) // 2  # 粗略估算


# ============================================================
# 主程序
# ============================================================
def main():
    print("=" * 50)
    print("  API Playground — 多 Provider LLM 实验")
    print("=" * 50)

    prompt = "什么是市盈率？用一句话解释。"
    system = "你是一个投资分析助手。请简洁回答。"

    # 测试三个 Provider
    for provider in ["claude", "openai", "deepseek"]:
        print(f"\n--- {provider.upper()} ---")
        try:
            start = time.time()
            result = call_llm(prompt, provider=provider, system=system, stream=True)
            elapsed = time.time() - start
            tokens = count_tokens(result)
            print(f"  Token 数: {tokens}")
            print(f"  耗时: {elapsed:.2f}s")
        except Exception as e:
            print(f"  ❌ 错误: {e}")

    # 多轮对话 demo
    print("\n\n--- 多轮对话 demo (Claude) ---")
    try:
        import anthropic
        client = anthropic.Anthropic()
        messages = []

        for user_msg in ["你好", "什么是股票？", "推荐一只股票"]:
            messages.append({"role": "user", "content": user_msg})
            response = client.messages.create(
                model="claude-sonnet-4-20250514",
                max_tokens=1024,
                system="你是投资分析助手。",
                messages=messages,
            )
            reply = response.content[0].text
            messages.append({"role": "assistant", "content": reply})
            print(f"  用户: {user_msg}")
            print(f"  Claude: {reply[:100]}...")
    except Exception as e:
        print(f"  ❌ 错误: {e}")


if __name__ == "__main__":
    main()
