# Experiment log (validation set, 659 questions)

Model: Qwen2.5-Coder-1.5B-Instruct, 4-bit, greedy decoding
Versions: torch 2.11.0+cu130, transformers 5.20.2, bitsandbytes 0.51.0

| Run | Change | Accuracy | Valid SQL |
|---|---|---|---|
| 1 | zero-shot, schema only | 58.12 | 79.51 |
| 2 | + 3 example rows per table | 61.91 | 81.49 |
| 3 | run 2 + 3 few-shot examples (batch size 2) | 53.11 | 73.90 |
| 4 | run 2 + QLoRA, epoch 1 (checkpoint-460) | 67.37 | 89.68 |
| 5 | run 2 + QLoRA, epoch 2 (checkpoint-920), chosen | 70.11 | 89.83 |


## Final test (Spider dev, 1034 questions, run once)

| Setup | Accuracy | Valid SQL |
|---|---|---|
| schema only | 59.57 | 81.62 |
| + 3 example rows | 64.12 | 85.20 |
| + QLoRA | 71.08 | 93.33 |