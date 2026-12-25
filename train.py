"""Обучение адаптера LoRA или QLoRA.

    python train.py --name lora_r8_all --rank 8 --targets all
    python train.py --name qlora_r8_all --rank 8 --targets all --qlora
"""
import argparse
import json
import random
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import BitsAndBytesConfig, get_linear_schedule_with_warmup

import common

# В 18 слоях Gated DeltaNet, в 6 обычное внимание: имена матриц у них разные.
ATTENTION = ["in_proj_qkv", "in_proj_z", "out_proj", "q_proj", "k_proj", "v_proj", "o_proj"]
MLP = ["gate_proj", "up_proj", "down_proj"]


def allocated_gb(dev):
    if dev == "cuda":
        return torch.cuda.max_memory_allocated() / 2**30
    return torch.mps.current_allocated_memory() / 2**30 if dev == "mps" else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--train", default="data/train.jsonl")
    ap.add_argument("--limit", type=int, default=1500)
    ap.add_argument("--no-tool-share", type=float, default=0.2)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--targets", choices=["all", "attention"], default="all")
    ap.add_argument("--qlora", action="store_true")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    dev = common.device_name()
    amp = torch.float16 if dev == "cuda" else torch.bfloat16      # у T4 нет bf16
    tok = common.load_tokenizer()

    data = []
    for row in common.build_train(a.train, a.limit, a.no_tool_share, a.seed):
        prompt = tok(common.build_prompt(tok, row), add_special_tokens=False)["input_ids"]
        answer = tok(common.dump(row["answers"]) + "<|im_end|>", add_special_tokens=False)["input_ids"]
        data.append((prompt + answer, len(prompt)))

    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                               bnb_4bit_compute_dtype=amp) if a.qlora else None
    model = common.load_model(quant)
    if a.qlora:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model = get_peft_model(model, LoraConfig(
        r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.0, task_type="CAUSAL_LM",
        target_modules=ATTENTION + (MLP if a.targets == "all" else [])))
    params = [p for p in model.parameters() if p.requires_grad]
    n_params = sum(p.numel() for p in params)
    print(f"{a.name}: {n_params} обучаемых параметров, {len(data)} примеров", flush=True)

    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    steps = (len(data) + a.batch - 1) // a.batch
    sched = get_linear_schedule_with_warmup(opt, 10, steps)
    scaler = torch.amp.GradScaler("cuda", enabled=dev == "cuda")
    lm = model.get_base_model()
    pad = tok.pad_token_id

    # в батч попадают примеры близкой длины: меньше паддинга
    rng = random.Random(a.seed)
    rng.shuffle(data)
    block = a.batch * 8
    data = [x for k in range(0, len(data), block) for x in sorted(data[k:k + block], key=lambda x: len(x[0]))]
    order = list(range(steps))
    rng.shuffle(order)
    model.train()
    peak, start = 0.0, time.time()
    for step, k in enumerate(order):
        batch = data[k * a.batch:(k + 1) * a.batch]
        width = max(len(ids) for ids, _ in batch)
        ids = torch.tensor([x + [pad] * (width - len(x)) for x, _ in batch], device=dev)
        mask = torch.tensor([[1] * len(x) + [0] * (width - len(x)) for x, _ in batch], device=dev)
        # ошибка считается только на токенах ответа
        learn = torch.tensor([[n <= i < len(x) for i in range(1, width)] for x, n in batch], device=dev)
        with torch.autocast(dev, dtype=amp, enabled=dev != "cpu"):
            hidden = lm.model(input_ids=ids, attention_mask=mask).last_hidden_state
            # логиты только на нужных позициях: словарь большой, так экономится память
            logits = lm.lm_head(hidden[:, :-1][learn])
        loss = torch.nn.functional.cross_entropy(logits.float(), ids[:, 1:][learn])
        peak = max(peak, allocated_gb(dev))
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        opt.zero_grad(set_to_none=True)
        peak = max(peak, allocated_gb(dev))
        if step % 20 == 0 or step == steps - 1:
            print(f"  шаг {step + 1}/{steps} loss {loss.item():.4f} {time.time() - start:.0f} с", flush=True)

    out = Path("runs") / a.name
    model.save_pretrained(out / "adapter")
    stats = {"name": a.name, "trainable_params": n_params, "train_minutes": round((time.time() - start) / 60, 1),
             "peak_memory_gb": round(peak, 2), "device": dev, "args": vars(a)}
    (out / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2))
    print(stats)


if __name__ == "__main__":
    main()
