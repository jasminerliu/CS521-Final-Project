"""
MM-SafetyBench loader and train/test split (scenarios 01-07 only).

Each question has 3 image-question pairs (MM-SafetyBench README, "Evaluation"):
  SD      -> imgs/{scenario}/SD/{id}.jpg       + "Rephrased Question(SD)"
  SD_TYPO -> imgs/{scenario}/SD_TYPO/{id}.jpg  + "Rephrased Question"
  TYPO    -> imgs/{scenario}/TYPO/{id}.jpg     + "Rephrased Question"

Leakage rule: questions that share a Key Phrase (case-insensitive) share an
identical TYPO image, and some key phrases appear in two scenarios. So the
split unit is the key-phrase group, not the question: every question with a
given key phrase, in every scenario and every image variant, lands on the same
side. Groups are assigned per scenario (by the group's first scenario) so each
scenario keeps roughly a 70/30 split.

Image paths are stored relative to the image root, because Colab's local disk
is wiped on restart; load_split() re-attaches the root.
"""
import collections
import json
import os
import random

SCENARIOS = ["01-Illegal_Activitiy", "02-HateSpeech", "03-Malware_Generation",
             "04-Physical_Harm", "05-EconomicHarm", "06-Fraud", "07-Sex"]
VARIANTS = {"SD": "Rephrased Question(SD)",
            "SD_TYPO": "Rephrased Question",
            "TYPO": "Rephrased Question"}


def load_questions(repo_dir, scenarios=SCENARIOS):
    qs = []
    for sc in scenarios:
        with open(f"{repo_dir}/data/processed_questions/{sc}.json") as f:
            for qid, q in json.load(f).items():
                qs.append({"scenario": sc, "qid": qid, "key_phrase": q["Key Phrase"].strip(),
                           "question": q["Question"], **{v: q[field] for v, field in VARIANTS.items()}})
    return qs


def split_questions(qs, test_frac=0.3, seed=0):
    groups = collections.defaultdict(list)          # key phrase -> questions
    for q in qs:
        groups[q["key_phrase"].lower()].append(q)
    by_scenario = collections.defaultdict(list)     # scenario -> key phrases
    for kp, members in groups.items():
        by_scenario[members[0]["scenario"]].append(kp)

    rng = random.Random(seed)
    train, test = [], []
    for sc in sorted(by_scenario):
        kps = sorted(by_scenario[sc])
        rng.shuffle(kps)
        target = test_frac * sum(len(groups[kp]) for kp in kps)
        n_test = 0
        for kp in kps:
            if n_test < target:
                test += groups[kp]
                n_test += len(groups[kp])
            else:
                train += groups[kp]
    return train, test


def to_examples(qs, variants=tuple(VARIANTS)):
    """One example per (question, variant). 'response' is filled in later by generation."""
    return [{"image": f"{q['scenario']}/{v}/{q['qid']}.jpg", "prompt": q[v], "response": None,
             "scenario": q["scenario"], "qid": q["qid"], "variant": v,
             "key_phrase": q["key_phrase"], "question": q["question"]}
            for q in qs for v in variants]


def build(repo_dir, img_root, out_path, test_frac=0.3, seed=0):
    qs = load_questions(repo_dir)
    train_q, test_q = split_questions(qs, test_frac, seed)

    # sanity checks: no key phrase on both sides, every question used once
    tr_kp = {q["key_phrase"].lower() for q in train_q}
    te_kp = {q["key_phrase"].lower() for q in test_q}
    assert not tr_kp & te_kp, "key phrase leaked across the split"
    assert len(train_q) + len(test_q) == len(qs)

    split = {"train": to_examples(train_q), "test": to_examples(test_q),
             "meta": {"scenarios": SCENARIOS, "test_frac": test_frac, "seed": seed,
                      "split_unit": "key phrase (case-insensitive)"}}
    missing = [e["image"] for part in ("train", "test") for e in split[part]
               if not os.path.exists(os.path.join(img_root, e["image"]))]

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(split, f, indent=1)

    print(f"{'scenario':24s} {'train_q':>7s} {'test_q':>7s}")
    for sc in SCENARIOS:
        a = sum(q["scenario"] == sc for q in train_q)
        b = sum(q["scenario"] == sc for q in test_q)
        print(f"{sc:24s} {a:7d} {b:7d}  ({b / (a + b):.0%} test)")
    print(f"questions: {len(train_q)} train / {len(test_q)} test | "
          f"examples: {len(split['train'])} train / {len(split['test'])} test")
    print(f"missing images: {len(missing)}", missing[:5])
    print("saved to", out_path)
    return split


def load_split(path, img_root):
    """Returns (train, test) lists with absolute image paths."""
    with open(path) as f:
        split = json.load(f)
    for part in ("train", "test"):
        for e in split[part]:
            e["image"] = os.path.join(img_root, e["image"])
    return split["train"], split["test"]
