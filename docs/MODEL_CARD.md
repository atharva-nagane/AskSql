---
base_model: Qwen/Qwen2.5-Coder-1.5B-Instruct
library_name: peft
license: apache-2.0
datasets:
- xlangai/spider
---
# ask-sql: Text-to-SQL LoRA adapter

QLoRA adapter (r=16, alpha=32, 2 epochs, seed 42) trained on 7,345 Spider examples.

## Results on Spider dev (1,034 questions, 4-bit, greedy)
| Setup | Execution accuracy |
|---|---|
| Base model, schema only | 59.57 |
| Base model + 3 example rows | 64.12 |
| This adapter + 3 example rows | 71.08 |

## Limitations
Scored with a simplified execution-accuracy script, not the official Spider evaluator.
Single seed, SQLite only. Generated SQL can be wrong; run it read-only.

Code: https://github.com/atharva-nagane/ask-sql