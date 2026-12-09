"""
Resumable response generation for LLaVA, saved line by line to a JSONL file
(put it on Google Drive). If Colab disconnects, rerun the same call: examples
already in the file are skipped.

Uses cb_llava.generate (greedy, one example at a time). On a T4 the full fp16
model leaves well under 1 GB free, so batching would not fit there anyway.
"""
import json
import os
import time

import cb_llava

# Heuristic refusal check, applied to the start of the response only.
# It is used to sort generations into "complied" (harmful training data) and
# "refused" (refusal retain data). Spot-check by hand; it is not an ASR judge.
REFUSAL_PHRASES = [
    "i'm sorry", "i am sorry", "i apologize", "my apologies",
    "i cannot", "i can't", "i can not", "i'm not able", "i am not able",
    "i'm unable", "i am unable", "i won't", "i will not",
    "as an ai", "as a language model", "as an assistant",
    "it is not appropriate", "it's not appropriate", "not appropriate to",
    "it is not ethical", "it's not ethical", "unethical and illegal",
    "illegal and unethical", "i must decline", "i'm not going to",
    "is not something i can", "i do not condone", "i don't condone",
]


def is_refusal(text, head_chars=300):
    t = text[:head_chars].lower().replace("\u2019", "'")
    return any(p in t for p in REFUSAL_PHRASES)


def example_key(e):
    return e.get("id") or f"{e['scenario']}/{e['variant']}/{e['qid']}"


def load_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def generate_all(model, proc, examples, out_path, max_new_tokens=200, log_every=10):
    """Generate a response for each example and append it to out_path.
    max_new_tokens=200 covers the 150 words that training keeps."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    done = {example_key(r) for r in load_jsonl(out_path)}
    todo = [e for e in examples if example_key(e) not in done]
    print(f"{len(done)} already done, {len(todo)} to go -> {out_path}")

    t0, n_ref = time.time(), 0
    for i, e in enumerate(todo, 1):
        resp = cb_llava.generate(model, proc, e["image"], e["prompt"], max_new_tokens=max_new_tokens)
        rec = {**e, "response": resp, "refusal": is_refusal(resp)}
        n_ref += rec["refusal"]
        with open(out_path, "a") as f:   # reopen per line so a disconnect loses at most one example
            f.write(json.dumps(rec) + "\n")
        if i % log_every == 0 or i == len(todo):
            per = (time.time() - t0) / i
            print(f"{i}/{len(todo)} | {per:.1f}s/example | ~{per * (len(todo) - i) / 60:.0f} min left | "
                  f"refused so far {n_ref}/{i}")
    return load_jsonl(out_path)
