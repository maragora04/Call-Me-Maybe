"""Scratch: explore the vocabulary file."""

import json
from llm_sdk import Small_LLM_Model

model = Small_LLM_Model()
path = model.get_path_to_vocab_file()
print("vocab path:", path)

with open(path) as f:
    vocab = json.load(f)   # I expect {token_string: token_id}

print("type:", type(vocab), "| entries:", len(vocab))

# Build the reverse map: id -> string
id_to_str = {i: s for s, i in vocab.items()}

for tid in (785, 6722, 12095, 13):
    print(tid, "->", repr(id_to_str.get(tid)))

# Highest id in the file vs. number of logits
print("max id in file:", max(vocab.values()))