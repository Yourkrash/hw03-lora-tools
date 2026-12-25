"""Общее для обучения и предсказания: промпт, разбор ответа, загрузка модели."""
import json
import random

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen3.5-0.8B"

SYSTEM = """You select function calls for a user request.

Available functions:
{tools}

Reply with a JSON list only, without explanations:
[{{"name": "function_name", "arguments": {{"arg": "value"}}}}]
Use as many calls as the request needs. Argument types must follow the parameter descriptions.
If none of the functions fits the request, reply with []."""


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def device_name():
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def dump(obj):
    return json.dumps(obj, ensure_ascii=False)


def drop_gold_tools(row):
    """Убирает из списка нужные инструменты, эталоном становится пустой список."""
    gold = {c["name"] for c in row["answers"]}
    rest = [t for t in row["tools"] if t["name"] not in gold]
    return {**row, "tools": rest, "answers": []} if rest else None


def build_train(path, limit, no_tool_share, seed):
    """Первые limit примеров перемешанного train; у доли no_tool_share убран нужный инструмент."""
    rows = read_jsonl(path)
    random.Random(seed).shuffle(rows)
    rows = rows[:limit]
    need, out = round(limit * no_tool_share), []
    for row in rows:
        neg = drop_gold_tools(row) if need > 0 else None
        need -= neg is not None
        out.append(neg or row)
    random.Random(seed + 1).shuffle(out)
    return out


def build_prompt(tok, row, shots=()):
    """Системное сообщение с инструментами и запрос. Примеры few-shot идут внутри запроса,
    потому что у каждого из них свой список инструментов."""
    user = row["query"]
    if shots:
        demo = "\n\n".join(
            f"Functions: {dump(s['tools'])}\nRequest: {s['query']}\nReply: {dump(s['answers'])}" for s in shots)
        user = f"Examples with other functions:\n\n{demo}\n\nNow the real request: {row['query']}"
    messages = [{"role": "system", "content": SYSTEM.format(tools=dump(row["tools"]))},
                {"role": "user", "content": user}]
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def parse_calls(text):
    """Текст модели -> список вызовов или None, если это не список вызовов в JSON."""
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[-1].rsplit("```", 1)[0]
    try:
        calls = json.loads(text)
    except (json.JSONDecodeError, RecursionError):
        return None
    if isinstance(calls, dict):
        calls = [calls]
    if not isinstance(calls, list):
        return None
    for c in calls:
        if not (isinstance(c, dict) and isinstance(c.get("name"), str) and isinstance(c.get("arguments", {}), dict)):
            return None
    return [{"name": c["name"], "arguments": c.get("arguments", {})} for c in calls]


def load_tokenizer():
    return AutoTokenizer.from_pretrained(MODEL_ID)


def load_model(quant_config=None):
    dev = device_name()
    kwargs = {"quantization_config": quant_config, "device_map": {"": dev}} if quant_config else {}
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32, **kwargs)
    return model if quant_config else model.to(dev)
