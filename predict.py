"""Ответы модели на файл с запросами, жадная генерация.

    python predict.py --adapter adapter --input data/test_inputs.jsonl --output test_answers.jsonl
    python predict.py --adapter none --input data/test_inputs.jsonl --output test_answers_base.jsonl
"""
import argparse
import time

import torch
from peft import PeftModel

import common


def pick_shots(path):
    """Три примера из train: один вызов, два вызова и случай без подходящего инструмента."""
    rows = [r for r in common.read_jsonl(path) if len(r["tools"]) == 2]
    one = next(r for r in rows if len(r["answers"]) == 1)
    two = next(r for r in rows if len(r["answers"]) == 2)
    none = next(n for n in map(common.drop_gold_tools, rows[100:]) if n)
    return [one, two, none]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True, help="путь, id на Hugging Face или none")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--few-shot", action="store_true", help="три примера в промпте")
    ap.add_argument("--train", default="data/train.jsonl", help="откуда брать примеры для --few-shot")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max-new-tokens", type=int, default=400)
    a = ap.parse_args()

    tok = common.load_tokenizer()
    tok.padding_side = "left"
    model = common.load_model()
    if a.adapter != "none":
        model = PeftModel.from_pretrained(model, a.adapter).merge_and_unload()
    model.eval()

    rows = common.read_jsonl(a.input)
    shots = pick_shots(a.train) if a.few_shot else ()
    prompts = [common.build_prompt(tok, r, shots) for r in rows]
    order = sorted(range(len(rows)), key=lambda i: len(prompts[i]))    # меньше паддинга в батче
    calls, start = [None] * len(rows), time.time()
    for k in range(0, len(order), a.batch):
        idx = order[k:k + a.batch]
        enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False)
        enc = enc.to(model.device)
        with torch.inference_mode():
            gen = model.generate(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"],
                                 max_new_tokens=a.max_new_tokens, do_sample=False,
                                 temperature=None, top_p=None, top_k=None,
                                 eos_token_id=tok.convert_tokens_to_ids("<|im_end|>"), pad_token_id=tok.pad_token_id)
        for i, seq in zip(idx, gen[:, enc["input_ids"].shape[1]:]):
            calls[i] = common.parse_calls(tok.decode(seq, skip_special_tokens=True))
    with open(a.output, "w", encoding="utf-8") as f:
        for r, c in zip(rows, calls):
            f.write(common.dump({"id": r["id"], "calls": c}) + "\n")
    print(f"{len(rows)} ответов за {time.time() - start:.0f} с, не разобрано: {sum(c is None for c in calls)}")


if __name__ == "__main__":
    main()
