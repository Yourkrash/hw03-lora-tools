#!/bin/bash
# Все замеры из отчёта: базовая модель, три варианта адаптера, сводная таблица.
set -e
mkdir -p runs
PY=${PYTHON:-python}
JOBS=${JOBS:-1}      # сколько предсказаний запускать одновременно; на T4 оставьте 1

# Обучения идут строго по одному, иначе время в таблице нельзя сравнивать.
$PY train.py --name lora_r8_all --rank 8 --targets all
$PY train.py --name lora_r8_attn --rank 8 --targets attention
$PY train.py --name qlora_r8_all --rank 8 --targets all --qlora

printf '%s\n' \
  "--adapter runs/lora_r8_all/adapter --input data/dev.jsonl --output runs/dev_lora_r8_all.jsonl" \
  "--adapter runs/lora_r8_attn/adapter --input data/dev.jsonl --output runs/dev_lora_r8_attn.jsonl" \
  "--adapter runs/qlora_r8_all/adapter --input data/dev.jsonl --output runs/dev_qlora_r8_all.jsonl" \
  "--adapter none --input data/dev.jsonl --output runs/dev_base_zero_shot.jsonl" \
  "--adapter none --few-shot --input data/dev.jsonl --output runs/dev_base_3_shot.jsonl" \
  "--adapter none --input data/test_inputs.jsonl --output test_answers_base.jsonl" \
  | xargs -P "$JOBS" -L 1 $PY predict.py

for n in base_zero_shot base_3_shot lora_r8_all lora_r8_attn qlora_r8_all; do
  echo "== $n"
  $PY score.py --pred "runs/dev_$n.jsonl" --ref data/dev.jsonl --errors "runs/errors_$n.jsonl" | tee "runs/score_$n.txt"
done

$PY - <<'PYEOF'
import csv, json, pathlib
import common, score
ref = common.read_jsonl("data/dev.jsonl")
with open("experiments.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["name", "trainable_params", "train_minutes", "peak_memory_gb", "dev_accuracy"])
    for n in ["base_zero_shot", "base_3_shot", "lora_r8_all", "lora_r8_attn", "qlora_r8_all"]:
        p = pathlib.Path(f"runs/{n}/stats.json")
        s = json.loads(p.read_text()) if p.exists() else {}
        acc = score.score(common.read_jsonl(f"runs/dev_{n}.jsonl"), ref)["accuracy"]
        w.writerow([n, s.get("trainable_params", 0), s.get("train_minutes", 0), s.get("peak_memory_gb", ""), round(acc, 4)])
PYEOF
cat experiments.csv
