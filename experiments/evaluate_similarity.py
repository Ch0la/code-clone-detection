"""Reproduce the grouped pair evaluation without executing corpus code."""

import csv
import hashlib
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from clonebench.data import load_jsonl, rename_identifiers
from clonebench.demo import ucitaj_kes
from clonebench.embeddings import CodeBertEmbedder

TASKS = [
    ("dev", "addition", "def add(a,b):\n return a+b", "def sum_values(x,y):\n return y+x", "def subtract(a,b):\n return a-b"),
    ("dev", "minimum", "def smallest(xs):\n return min(xs)", "def smallest_value(items):\n return sorted(items)[0]", "def largest(xs):\n return max(xs)"),
    ("dev", "even", "def evens(xs):\n return [x for x in xs if x%2==0]", "def select_even(items):\n result=[]\n for n in items:\n  if n%2==0: result.append(n)\n return result", "def odds(xs):\n return [x for x in xs if x%2!=0]"),
    ("dev", "bool", "def positive(n):\n return n>0", "def is_positive(value):\n if value>0: return True\n return False", "def positive(n):\n return n<=0"),
    ("test", "multiply", "def multiply(a,b):\n return a*b", "def product(x,y):\n return y*x", "def divide(a,b):\n return a/b"),
    ("test", "ordering", "def ascending(xs):\n return sorted(xs)", "def order_values(items):\n return sorted(items,reverse=False)", "def descending(xs):\n return sorted(xs,reverse=True)"),
    ("test", "control", "def any_negative(xs):\n for x in xs:\n  if x<0: return True\n return False", "def has_negative(items):\n return any(n<0 for n in items)", "def all_negative(xs):\n for x in xs:\n  if x>=0: return False\n return True"),
    ("test", "type", "def collect(xs):\n return [x for x in xs]", "def copy_items(items):\n return list(items)", "def collect(xs):\n return {x for x in xs}"),
]

USER_QUERY = 'def provjeralogike(indikator):\n    if indikator:\n        print("Tacno")\n    return "netacno"'
REVISION = "95276fdfd28daf66635f69d2a270bd93d0e38dcb"
NEW_MODEL = "Shuu12121/CodeCloneDetection-ModernBERT-Owl"


def build():
    corpus = load_jsonl("data/mixed-corpus.jsonl")
    by_id = {r.record_id: r for r in corpus}
    with Path("data/mixed-pairs.csv").open(encoding="utf-8", newline="") as file:
        pairs = list(csv.DictReader(file))
    ids = sorted({row[key] for row in pairs for key in ("left_id", "right_id")})
    parent = {key: key for key in ids}

    def root(key):
        while parent[key] != key:
            key = parent[key]
        return key

    for row in pairs:
        parent[root(row["left_id"])] = root(row["right_id"])
    components = defaultdict(list)
    for key in ids:
        components[root(key)].append(key)
    split = {}
    for component in components.values():
        name = "test" if int(hashlib.sha256(min(component).encode()).hexdigest()[:8], 16) % 3 == 0 else "dev"
        for key in component:
            split[key] = name
    for row in pairs:
        if split[row["left_id"]] != split[row["right_id"]]:
            raise ValueError("A labeled component crossed the split")
        row["split"] = split[row["left_id"]]
    codes = [by_id[key].code for key in ids]
    entries = []
    for part, name, anchor, para, negative in TASKS:
        start = len(codes)
        codes.extend([anchor, rename_identifiers(anchor, 171), para, negative])
        entries.append((part, name, start))
    user_index = len(codes)
    codes.extend([USER_QUERY, by_id["mbpp:266"].code])
    return corpus, ids, codes, pairs, entries, user_index, components


def run(which, output):
    if which not in ("baseline", "candidate"):
        raise ValueError("model must be baseline or candidate")
    output.mkdir(parents=True, exist_ok=True)
    path = output / (which + "-evaluation-vectors.npy")
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    corpus, ids, codes, pairs, entries, user_index, components = build()
    start = time.perf_counter()
    torch.set_num_threads(2)
    if which == "baseline":
        cache = ucitaj_kes(corpus)
        offsets = {r.record_id: i for i, r in enumerate(corpus)}
        first = cache[[offsets[key] for key in ids]]
        model = CodeBertEmbedder()
        vectors = np.concatenate([first, model.encode(codes[len(ids):], batch_size=4)])
    elif which == "candidate":
        tokenizer = AutoTokenizer.from_pretrained(NEW_MODEL, revision=REVISION, trust_remote_code=False)
        model = AutoModel.from_pretrained(NEW_MODEL, revision=REVISION, trust_remote_code=False, use_safetensors=True)
        model.eval()
        batches = []
        with torch.no_grad():
            for start_i in range(0, len(codes), 4):
                inputs = tokenizer(codes[start_i:start_i + 4], padding=True, truncation=True, max_length=256, return_tensors="pt")
                embeddings = model(**inputs).last_hidden_state[:, 0]
                batches.append(torch.nn.functional.normalize(embeddings, p=2, dim=1).cpu().numpy())
                if start_i % 40 == 0:
                    print("encoded", start_i, "/", len(codes), flush=True)
        vectors = np.concatenate(batches)
    np.save(path, vectors, allow_pickle=False)
    print("model", which, "encoding_and_load_seconds", round(time.perf_counter() - start, 1))
    index = {key: i for i, key in enumerate(ids)}
    for part in ("dev", "test"):
        scored = [(float(vectors[index[r["left_id"]]] @ vectors[index[r["right_id"]]]), int(r["label"]), r)
                  for r in pairs if r["split"] == part]
        positive = [s for s, label, _ in scored if label]
        negative = [s for s, label, _ in scored if not label]
        auc = np.mean([(x > y) + 0.5 * (x == y) for x in positive for y in negative])
        neighbours = defaultdict(list)
        for score, label, row in scored:
            neighbours[row["left_id"]].append((score, label))
            neighbours[row["right_id"]].append((score, label))
        queries = [sorted(v, reverse=True) for v in neighbours.values() if any(label for _, label in v)]
        mrr = np.mean([1 / next(i for i, (_, label) in enumerate(q, 1) if label) for q in queries])
        recall10 = np.mean([sum(label for _, label in q[:10]) / sum(label for _, label in q) for q in queries])
        p1 = np.mean([q[0][1] for q in queries])
        print("kaggle", part, "pairs", len(scored), "pos", len(positive), "neg", len(negative),
              "auc", round(float(auc), 4), "pos_mean", round(float(np.mean(positive)), 4),
              "neg_mean", round(float(np.mean(negative)), 4), "labeled_queries", len(queries),
              "MRR_labeled", round(float(mrr), 4), "P@1_labeled", round(float(p1), 4),
              "recall@10_labeled", round(float(recall10), 4))
        for split, name, i in entries:
            if split == part:
                scores = vectors[i:i + 1] @ vectors[i + 1:i + 4].T
                print("curated", split, name, "rename paraphrase negative",
                      [round(float(s), 5) for s in scores[0]],
                      "negative_beats_paraphrase", bool(scores[0, 2] >= scores[0, 1]))
    print("user_pair_cosine", float(vectors[user_index] @ vectors[user_index + 1]))
    print("components", len(components), "records", len(ids))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: python experiments/evaluate_similarity.py baseline|candidate OUTPUT_DIR")
    run(sys.argv[1], Path(sys.argv[2]))
