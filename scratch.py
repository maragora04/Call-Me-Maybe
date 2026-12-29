"""Scratch: generate text by hand, one token at a time."""

import numpy as np
from llm_sdk import Small_LLM_Model

model = Small_LLM_Model()

prompt = "The capital of France is"

# 1. Text -> token IDs (encode returns a Tensor, so convert to a plain list)
ids = model.encode(prompt)
print("raw encode output:", ids)
input_ids = ids[0].tolist() if ids.dim() == 2 else ids.tolist()
print("input_ids:", input_ids)

# 2. The loop: logits -> pick a token -> append -> repeat
for step in range(10):
    logits = model.get_logits_from_input_ids(input_ids)

    if step == 0:
        print("number of logits (= vocab size):", len(logits))

    next_id = int(np.argmax(logits))   # greedy: highest score wins
    input_ids.append(next_id)
    print(f"step {step}: token id {next_id} -> {model.decode([next_id])!r}")

print("\nfull text:", model.decode(input_ids))

# test 2
