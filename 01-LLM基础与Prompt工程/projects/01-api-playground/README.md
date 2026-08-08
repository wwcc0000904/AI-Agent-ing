# 01-api-playground

多 Provider LLM API 统一调用实验。

## 目标
- 调通 Claude / OpenAI / DeepSeek 三个 API
- 统一封装，一个函数调所有
- 流式输出
- Token 计数和成本计算

## 运行
```bash
pip install -r requirements.txt
cp .env.example .env  # 填入 API Key
python main.py
```
