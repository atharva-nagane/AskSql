import sqlite3

import gradio as gr
import pandas as pd
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from baseline import MODEL, build_messages, clean
from schema import DB_ROOT
from splits import load
from sql_guard import safe_execute

ADAPTER = "atharvanagane/ask-sql-lora"

tok = AutoTokenizer.from_pretrained(MODEL)
quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                           bnb_4bit_compute_dtype=torch.float16)
model = AutoModelForCausalLM.from_pretrained(
    MODEL, quantization_config=quant, device_map={"": 0})
model = PeftModel.from_pretrained(model, ADAPTER).eval()


def ask(db_id, question):
    row = {"db_id": db_id, "question": question}
    text = tok.apply_chat_template(build_messages(row, 3, []), tokenize=False,
                                   add_generation_prompt=True)
    enc = tok(text, return_tensors="pt", add_special_tokens=False).to(model.device)
    out = model.generate(**enc, max_new_tokens=256, do_sample=False,
                         repetition_penalty=1.0, pad_token_id=tok.pad_token_id)
    sql = clean(tok.decode(out[0, enc["input_ids"].shape[1]:],
                           skip_special_tokens=True))
    try:
        columns, rows = safe_execute(DB_ROOT / db_id / f"{db_id}.sqlite", sql)
    except (ValueError, sqlite3.Error) as e:
        return sql, pd.DataFrame({"error": [str(e)]})
    return sql, pd.DataFrame(rows, columns=columns)


dbs = sorted({r["db_id"] for r in load("dev")})
gr.Interface(
    fn=ask,
    inputs=[gr.Dropdown(dbs, value="concert_singer", label="Database"),
            gr.Textbox(label="Question", value="How many singers do we have?")],
    outputs=[gr.Textbox(label="Generated SQL"), gr.Dataframe(label="Result")],
    title="ask-sql",
).launch(share=True)