import argparse
import json
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed
from trl import SFTConfig, SFTTrainer

from baseline import MODEL, build_messages
from splits import train_val_split


def to_dataset(rows, tok, max_tokens=2048):
    data = []
    for r in rows:
        prompt = tok.apply_chat_template(build_messages(r, 3, []), tokenize=False,
                                         add_generation_prompt=True)
        completion = r["query"] + tok.eos_token
        if len(tok(prompt + completion)["input_ids"]) <= max_tokens:
            data.append({"prompt": prompt, "completion": completion})
    print("kept", len(data), "of", len(rows))
    return Dataset.from_list(data)


def main(limit):
    set_seed(42)
    train, val = train_val_split()
    tok = AutoTokenizer.from_pretrained(MODEL)
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_compute_dtype=torch.float16)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, quantization_config=quant, dtype=torch.float16, device_map={"": 0})
    model = prepare_model_for_kbit_training(model)

    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                      target_modules="all-linear", task_type="CAUSAL_LM")
    args = SFTConfig(
        output_dir="outputs/run", num_train_epochs=2, learning_rate=2e-4,
        per_device_train_batch_size=4, gradient_accumulation_steps=4,
        per_device_eval_batch_size=4, gradient_checkpointing=True,
        fp16=True, bf16=False, max_length=None, logging_steps=10,
        eval_strategy="epoch", save_strategy="epoch", report_to="none", seed=42)

    trainer = SFTTrainer(
        model=model, args=args, processing_class=tok, peft_config=lora,
        train_dataset=to_dataset(train[:limit], tok),
        eval_dataset=to_dataset(val[:limit], tok))
    trainer.train()
    trainer.save_model("outputs/adapter")
    Path("outputs/train_log.json").write_text(
        json.dumps(trainer.state.log_history, indent=2))
    print("peak GPU GB:", round(torch.cuda.max_memory_allocated() / 1e9, 2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--limit", type=int)
    main(p.parse_args().limit)