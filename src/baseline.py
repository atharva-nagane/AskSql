import argparse
import json
import random
import re
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from evaluate import evaluate
from schema import get_schema
from splits import load, train_val_split

MODEL = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
SYSTEM = "You are a SQLite expert. Reply with one SQL query only."


def pick_shots(k):
    """k solved examples from k different training databases."""
    train = train_val_split()[0]
    shots, seen = [], set()
    for r in random.Random(42).sample(train, len(train)):
        if len(shots) >= k:
            break
        if r["db_id"] not in seen:
            shots.append(r)
            seen.add(r["db_id"])
    return shots


def user_text(row, sample_rows):
    return f"{get_schema(row['db_id'], sample_rows)}\n\nQuestion: {row['question']}"


def build_messages(row, sample_rows, shots):
    messages = [{"role": "system", "content": SYSTEM}]
    for s in shots:
        messages.append({"role": "user", "content": user_text(s, 0)})
        messages.append({"role": "assistant", "content": s["query"]})
    messages.append({"role": "user", "content": user_text(row, sample_rows)})
    return messages


def clean(text):
    block = re.search(r"```(?:sql)?\s*(.*?)```", text, re.S)
    if block:
        text = block.group(1)
    return text.strip().split(";")[0]


def main(limit, sample_rows, k, batch_size=8, adapter=None, split="val"):
    rows = (load("dev") if split == "dev" else train_val_split()[1])[:limit]
    shots = pick_shots(k)
    tok = AutoTokenizer.from_pretrained(MODEL)
    tok.padding_side = "left"
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_compute_dtype=torch.float16)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, quantization_config=quant, device_map={"": 0})
    if adapter:
        model = PeftModel.from_pretrained(model, adapter)

    preds = []
    for i in range(0, len(rows), batch_size):
        texts = [tok.apply_chat_template(build_messages(r, sample_rows, shots),
                                         tokenize=False, add_generation_prompt=True)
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
    tag = "_ft" if adapter else ""
    name = f"{split}_rows{sample_rows}_shots{k}{tag}.json" if limit is None else "smoke.json"
    Path("results", name).write_text(
        json.dumps({"model": MODEL, "scores": scores, "preds": preds}, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--limit", type=int)
    p.add_argument("--sample-rows", type=int, default=0)
    p.add_argument("--shots", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--adapter")
    p.add_argument("--split", choices=["val", "dev"], default="val")
    args = p.parse_args()
    main(args.limit, args.sample_rows, args.shots, args.batch_size, args.adapter, args.split)