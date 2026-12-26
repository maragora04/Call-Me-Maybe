"""Scratch: generate one constrained number."""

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

# Tokens made only of digits, "-" and "." can be part of a number.
NUM_CHARS = set("0123456789-.")
number_tokens = {
    tid: text for tid, text in id_to_str.items()
    if text and set(text) <= NUM_CHARS
}


def is_valid_prefix(s: str) -> bool:
    """True if s could still grow into a valid JSON number."""
    if s.count("-") > 1 or s.count(".") > 1:
        return False
    if "-" in s and not s.startswith("-"):
        return False
    return True


user_prompt = "What is the sum of 265 and 345?"
prompt = (
    f"Request: {user_prompt}\n"
    'Function: fn_add_numbers\n'
    'Arguments: {"a": '
)  # the fixed part is written by YOU, not generated

input_ids = model.encode(prompt)[0].tolist()
generated = ""

for _ in range(20):  # safety limit
    logits = np.array(model.get_logits_from_input_ids(input_ids))

    allowed = [
        tid for tid, text in number_tokens.items()
        if is_valid_prefix(generated + text)
    ]
    # Also allow tokens that would END the number (like "," ),
    # but only once we have at least one digit.
    if any(c.isdigit() for c in generated):
        allowed += [
            tid for tid, text in id_to_str.items()
            if text.startswith(",")
        ]

    mask = np.full_like(logits, -np.inf)
    mask[allowed] = logits[allowed]
    next_id = int(np.argmax(mask))
    text = id_to_str[next_id]

    if text.startswith(","):   # the model says "number is finished"
        break
    input_ids.append(next_id)
    generated += text
    print("so far:", repr(generated))

print("value:", float(generated))