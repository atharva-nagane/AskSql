# AskSql

Text-to-SQL with a QLoRA fine-tuned Qwen2.5-Coder-1.5B, evaluated on Spider.
Model: https://huggingface.co/atharvanagane/AskSql-lora

## Results (Spider dev, 1,034 questions)
| Setup | Execution accuracy | Valid SQL |
|---|---|---|
| Base model, schema only | 59.57 | 81.62 |
| + 3 example rows per table | 64.12 | 85.20 |
| + QLoRA fine-tuning | **71.08** | **93.33** |

## Method
- Validation set of 659 questions, split from training **by database**.
- Prompt and checkpoint chosen on validation; dev used only for the final runs.
- QLoRA: r=16, alpha=32, dropout 0.05, lr 2e-4, 2 epochs, seed 42, 7,345 examples.
- Every validation run is in `results/EXPERIMENT_LOG.md`.

## What I learned
- 3 few-shot examples lowered validation accuracy (61.91 to 53.11), so I dropped them.
- Epoch 2 had higher validation loss than epoch 1 but better accuracy (70.11 vs 67.37).

## Demo
![Count query](docs/images/demo_count.png)
![Join query](docs/images/demo_join.png)
![Blocked DELETE](docs/images/demo_unsafe.png)

Generated SQL runs only if it parses as a single query, on a read-only connection with a timeout and row limit.

## Reproduce (GPU needed, e.g. Kaggle T4)
```bash
pip install -r requirements.txt
mkdir -p data
gdown 1403EGqzIDoHMdQF4c9Bkyl7dZLZ5Wt6J -O data/spider.zip
unzip -q data/spider.zip -d data && mv data/spider_data data/spider
export CUDA_VISIBLE_DEVICES=0
python src/train.py
python src/baseline.py --split dev --sample-rows 3 --adapter atharvanagane/AskSql-lora
python src/app.py
```

## Limitations
- Simplified execution-accuracy scorer, not the official Spider evaluator.
- One benchmark, one small model, one seed, SQLite only.
- No comparison with a hosted frontier model, and no latency or cost analysis.
- The scorer requires the same column order as the reference query.