# Experiment log (validation set, 659 questions)

Model: Qwen2.5-Coder-1.5B-Instruct, 4-bit, greedy decoding
Versions: torch 2.11.0+cu130, transformers 5.20.2, bitsandbytes 0.51.0

| Run | Change | Accuracy | Valid SQL |
|---|---|---|---|
| 1 | zero-shot, schema only | 58.12 | 79.51 |
| 2 | + 3 example rows per table | 61.91 | 81.49 |
| 3 | run 2 + 3 few-shot examples (batch size 2) | 53.11 | 73.90 |