import json
import re
import argparse
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from evaluate import evaluate
from schema import get_schema
from splits import train_val_split

MODEL = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
SYSTEM = "You are a SQLite expert. Reply with one SQL query only."


def build_messages(row, sample_rows):
    user = f"{get_schema(row['db_id'], sample_rows)}\n\nQuestion: {row['question']}"
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": user}]


def clean(text):
    block = re.search(r"```(?:sql)?\s*(.*?)```", text, re.S)
    if block:
        text = block.group(1)
    return text.strip().split(";")[0]


def main(limit, sample_rows, batch_size=8):
    rows = train_val_split()[1][:limit]
    tok = AutoTokenizer.from_pretrained(MODEL)
    tok.padding_side = "left"
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_compute_dtype=torch.float16)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, quantization_config=quant, device_map={"": 0})

    preds = []
    for i in range(0, len(rows), batch_size):
        texts = [tok.apply_chat_template(build_messages(r, sample_rows), tokenize=False,
                                         add_generation_prompt=True)
                 for r in rows[i:i + batch_size]]
        enc = tok(texts, return_tensors="pt", padding=True,
                  add_special_tokens=False).to(model.device)
        out = model.generate(**enc, max_new_tokens=256, do_sample=False,
                             repetition_penalty=1.0,
                             pad_token_id=tok.pad_token_id)
        new = out[:, enc["input_ids"].shape[1]:]
        preds += [clean(t) for t in tok.batch_decode(new, skip_special_tokens=True)]
        print(f"{len(preds)}/{len(rows)}", flush=True)

    scores = evaluate(rows, preds)
    print(scores)
    Path("results").mkdir(exist_ok=True)
    name = f"val_rows{sample_rows}.json" if limit is None else "smoke.json"
    Path("results", name).write_text(
        json.dumps({"model": MODEL, "scores": scores, "preds": preds}, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--limit", type=int)
    p.add_argument("--sample-rows", type=int, default=0)
    args = p.parse_args()
    main(args.limit, args.sample_rows)