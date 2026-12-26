"""Scratch: let the model choose a function name, constrained."""

import json

import numpy as np
from llm_sdk import Small_LLM_Model

model = Small_LLM_Model()

with open(model.get_path_to_vocab_file(), encoding="utf-8") as f:
    raw = json.load(f)
id_to_str = {
    tid: tok.replace("Ġ", " ").replace("Ċ", "\n")
    for tok, tid in raw.items()
}

names = ["fn_add_numbers", "fn_greet", "fn_reverse_string"]
user_prompt = "What's the sum of 43.8 and -89?"

prompt = (
    "Functions:\n"
    "fn_add_numbers: Add two numbers together.\n"
    "fn_greet: Generate a greeting for a person by name.\n"
    "fn_reverse_string: Reverse a string.\n\n"
    f"Request: {user_prompt}\n"
    "Function to call:\n"
)

input_ids = model.encode(prompt)[0].tolist()
generated = ""

while generated not in names:
    # 1. the model's scores for the next token
    logits = np.array(model.get_logits_from_input_ids(input_ids))

    # 2. which tokens keep `generated` a prefix of a real name?
    allowed = [
        tid for tid, text in id_to_str.items()
        if text and any(n.startswith(generated + text) for n in names)
    ]

    # 3. mask everything else to -inf
    mask = np.full_like(logits, -np.inf)
    mask[allowed] = logits[allowed]

    # 4. pick the best remaining token
    next_id = int(np.argmax(mask))
    input_ids.append(next_id)
    generated += id_to_str[next_id]
    print("so far:", repr(generated))

print("chosen:", generated)
