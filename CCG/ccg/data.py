"""Datasets, environment views and batching."""
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

ROOT = Path("data/processed")


def load_split(ds, split):
    return [json.loads(l) for l in open(ROOT / ds / f"{split}.jsonl")]


def load_meta(ds):
    return json.loads((ROOT / ds / "meta.json").read_text())


def multi_hot(rows, L):
    Y = np.zeros((len(rows), L), np.float32)
    for n, r in enumerate(rows):
        Y[n, r["labels"]] = 1.0
    return Y


class TextDataset(Dataset):
    """Yields the original text, its label vector and (for CCG training) the M environment views.

    env names: "syn" = fresh WordNet synonym replacement each epoch; "bt_<pivot>" = pre-computed
    back-translation (see backtranslate.py). Views are only produced while `use_views` is set.
    """

    def __init__(self, ds, split, L, envs=(), synonym=None, seed=0):
        self.rows = load_split(ds, split)
        self.Y = multi_hot(self.rows, L)
        self.envs = list(envs)
        self.synonym = synonym
        self.seed = seed
        self.epoch = 0
        self.use_views = True
        self.bt = {}
        for e in self.envs:
            if e.startswith("bt_"):
                bt = {}
                for l in open(ROOT / ds / f"{e}.jsonl"):
                    r = json.loads(l)
                    bt[r["id"]] = r["text"]
                self.bt[e] = [bt[r["id"]] for r in self.rows]

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        text = self.rows[i]["text"]
        views = []
        for m, e in enumerate(self.envs if self.use_views else ()):
            if e == "syn":
                rng = random.Random((self.seed * 1_000_003 + self.epoch) * 10_000_019 + i * 31 + m)
                views.append(self.synonym(text, rng))
            else:
                views.append(self.bt[e][i])
        return text, self.Y[i], views


class Collator:
    def __init__(self, tokenizer, max_len):
        self.tok = tokenizer
        self.max_len = max_len

    def encode(self, texts):
        return self.tok(texts, padding=True, truncation=True, max_length=self.max_len, return_tensors="pt")

    def __call__(self, batch):
        texts, ys, views = zip(*batch)
        out = {"x": self.encode(list(texts)), "y": torch.from_numpy(np.stack(ys))}
        M = len(views[0])
        if M:
            # environment-major order: [env_0 for all docs, env_1 for all docs, ...]
            out["views"] = self.encode([v[m] for m in range(M) for v in views])
        return out
