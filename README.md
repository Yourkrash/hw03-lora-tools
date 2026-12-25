# ДЗ 3. LoRA для вызова инструментов, Qwen3.5-0.8B

**Вамбриков Никита Сергеевич, группа М05-602Б**

- Адаптер: [adapter.zip](https://github.com/Yourkrash/hw03-lora-tools/releases/download/v1.0/adapter.zip) (QLoRA, r=8, все линейные слои), копия в папке [adapter/](adapter)
- Отчёт: [report.md](report.md)
- Таблица вариантов: [experiments.csv](experiments.csv)

Точность на dev: 79,0%, у базовой модели zero-shot 26,0%.

## Установка

Python 3.11. Положите `train.jsonl`, `dev.jsonl` и `test_inputs.jsonl` из материалов задания в папку `data/`.

```bash
pip install -r requirements.txt
```

## Обучение итогового адаптера

```bash
python train.py --name qlora_r8_all --rank 8 --targets all --qlora
```

Адаптер появится в `runs/qlora_r8_all/adapter`, время и память в `runs/qlora_r8_all/stats.json`.

## Ответы модели

```bash
python predict.py --adapter adapter --input data/test_inputs.jsonl --output test_answers.jsonl
python predict.py --adapter none --input data/test_inputs.jsonl --output test_answers_base.jsonl
```

## Все замеры из отчёта

```bash
./run_all.sh
```

Скрипт обучает три варианта, считает точность на dev и собирает `experiments.csv`. На машине с большой памятью предсказания можно запустить параллельно: `JOBS=6 ./run_all.sh`.
