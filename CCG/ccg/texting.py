"""TextING baseline (Zhang et al., ACL 2020), PyTorch port of the original TensorFlow implementation.

Faithful to the original defaults: clean_str + stop-word removal + words with corpus frequency < 5 removed;
one graph per document (unique words as nodes, unweighted co-occurrence edges in a sliding window of 3,
symmetric normalisation without self-loops); frozen GloVe-6B-300d node features (OOV ~ U(-0.01, 0.01));
gated GNN (input dropout 0.5 -> dense+tanh -> 2 GRU propagation steps with dropout on the adjacency);
soft-attention readout (mean + max); Adam lr 5e-3, batch 4096, hidden 96, 200 epochs, model selected on the
validation set (we use validation mAP, like for the other methods).
Multi-label datasets use sigmoid/BCE instead of softmax/CE; outputs are evaluated with the same metrics.
Graphs are processed as one disjoint union per batch (sparse message passing) instead of dense padded tensors.
"""
import argparse
import json
import re
import shutil
import urllib.request
import zipfile
from pathlib import Path

import nltk
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import load_meta, load_split, multi_hot
from .metrics import evaluate

nltk.data.path.insert(0, "data/raw/nltk_data")


def clean_str(s):
    s = re.sub(r"[^A-Za-z0-9(),!?\'\`]", " ", s)
    for a, b in ((r"\'s", " 's"), (r"\'ve", " 've"), (r"n\'t", " n't"), (r"\'re", " 're"), (r"\'d", " 'd"),
                 (r"\'ll", " 'll"), (r",", " , "), (r"!", " ! "), (r"\(", " ( "), (r"\)", " ) "), (r"\?", " ? ")):
        s = re.sub(a, b, s)
    return re.sub(r"\s{2,}", " ", s).strip().lower()


def build_graphs(docs, vocab, window=3):
    """Per document: node word-ids, and symmetric-normalised edge list (src, dst, weight)."""
    graphs = []
    for words in docs:
        nodes = sorted(set(words))
        if not nodes:  # documents emptied by the filtering keep a single padding node
            graphs.append((np.array([0]), np.zeros((2, 0), np.int64), np.zeros(0, np.float32)))
            continue
        local = {w: i for i, w in enumerate(nodes)}
        wins = [words] if len(words) <= window else [words[j:j + window] for j in range(len(words) - window + 1)]
        edges = set()
        for win in wins:
            for p in range(1, len(win)):
                for q in range(p):
                    a, b = local[win[p]], local[win[q]]
                    if a != b:
                        edges.add((a, b))
                        edges.add((b, a))
        e = np.array(sorted(edges), np.int64).T.reshape(2, -1)
        deg = np.bincount(e[0], minlength=len(nodes)).astype(np.float32)
        dinv = np.where(deg > 0, deg ** -0.5, 0.0)
        w = (dinv[e[0]] * dinv[e[1]]).astype(np.float32)
        graphs.append((np.array([vocab[x] for x in nodes]), e, w))
    return graphs


def collate(graphs, idx, dev):
    ids, src, dst, w, seg = [], [], [], [], []
    off = 0
    for b, i in enumerate(idx):
        n_ids, e, ew = graphs[i]
        ids.append(n_ids)
        src.append(e[0] + off)
        dst.append(e[1] + off)
        w.append(ew)
        seg.append(np.full(len(n_ids), b))
        off += len(n_ids)
    t = lambda a, dt: torch.as_tensor(np.concatenate(a), dtype=dt, device=dev)
    return t(ids, torch.long), t(src, torch.long), t(dst, torch.long), t(w, torch.float32), t(seg, torch.long)


class TextING(nn.Module):
    def __init__(self, emb, hidden, n_out, steps=2, dropout=0.5):
        super().__init__()
        self.emb = nn.Embedding.from_pretrained(torch.as_tensor(emb, dtype=torch.float32), freeze=True)
        self.encode = nn.Linear(emb.shape[1], hidden)
        self.za, self.zx = nn.Linear(hidden, hidden), nn.Linear(hidden, hidden)
        self.ra, self.rx = nn.Linear(hidden, hidden), nn.Linear(hidden, hidden)
        self.ha, self.hx = nn.Linear(hidden, hidden), nn.Linear(hidden, hidden)
        self.att, self.emb_out = nn.Linear(hidden, 1), nn.Linear(hidden, hidden)
        self.out = nn.Linear(hidden, n_out)
        self.steps, self.p = steps, dropout
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, ids, src, dst, w, seg, n_graphs):
        x = torch.tanh(self.encode(F.dropout(self.emb(ids), self.p, self.training)))
        for _ in range(self.steps):
            ew = F.dropout(w, self.p, self.training)
            a = torch.zeros_like(x).index_add_(0, dst, x[src] * ew[:, None])
            z = torch.sigmoid(self.za(a) + self.zx(x))
            r = torch.sigmoid(self.ra(a) + self.rx(x))
            h = torch.tanh(self.ha(a) + self.hx(r * x))
            x = h * z + x * (1 - z)
        g = torch.sigmoid(self.att(x)) * torch.tanh(self.emb_out(x))
        cnt = torch.bincount(seg, minlength=n_graphs).clamp(min=1).float()[:, None]
        mean = torch.zeros(n_graphs, g.shape[1], device=g.device).index_add_(0, seg, g) / cnt
        mx = torch.full((n_graphs, g.shape[1]), -1e9, device=g.device).scatter_reduce(
            0, seg[:, None].expand_as(g), g, reduce="amax", include_self=True)
        return self.out(F.dropout(mean + mx, self.p, self.training))


GLOVE_URL = "https://nlp.stanford.edu/data/glove.6B.zip"


def download_glove(dest: Path):
    """Fetch the GloVe-6B-300d vectors from the Stanford NLP site (the only file needed)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    zip_path = dest.parent / "glove.6B.zip"
    if not zip_path.exists():
        urllib.request.urlretrieve(GLOVE_URL, zip_path)
        with zipfile.ZipFile(zip_path) as z:
            with z.open("glove.6B.300d.txt") as src, open(dest, "wb") as out:
                shutil.copyfileobj(src, out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--bs", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=5e-3)
    ap.add_argument("--hidden", type=int, default=96)
    ap.add_argument("--window", type=int, default=3)
    ap.add_argument("--min_freq", type=int, default=5)
    ap.add_argument("--glove", default="data/raw/glove.6B.300d.txt")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    rng = np.random.RandomState(args.seed)
    dev = torch.device("cuda")
    meta = load_meta(args.dataset)
    L, single = len(meta["labels"]), meta["single_label"]
    splits = {s: load_split(args.dataset, s) for s in ("train", "val", "test")}
    Y = {s: multi_hot(r, L) for s, r in splits.items()}
    from nltk.corpus import stopwords
    try:
        stop = set(stopwords.words("english"))
    except LookupError:
        nltk.download("stopwords", download_dir="data/raw/nltk_data", quiet=True)
        stop = set(stopwords.words("english"))
    toks = {s: [clean_str(r["text"]).split() for r in rows] for s, rows in splits.items()}
    freq = {}
    for s in toks:  # as remove_words.py: frequencies over the whole corpus (no labels involved)
        for d in toks[s]:
            for w in d:
                freq[w] = freq.get(w, 0) + 1
    toks = {s: [[w for w in d if w not in stop and freq[w] >= args.min_freq] for d in ds] for s, ds in toks.items()}
    words = sorted({w for ds in toks.values() for d in ds for w in d})
    vocab = {w: i + 1 for i, w in enumerate(words)}  # 0 = padding node of empty documents
    emb = rng.uniform(-0.01, 0.01, (len(vocab) + 1, 300)).astype(np.float32)
    emb[0] = 0.0
    hit = 0
    glove = Path(args.glove)
    if not glove.exists():
        download_glove(glove)
    with open(args.glove, encoding="utf8") as f:
        for line in f:
            w, rest = line.split(" ", 1)
            if w in vocab:
                emb[vocab[w]] = np.asarray(rest.split(), np.float32)
                hit += 1
    graphs = {s: build_graphs(ds, vocab, args.window) for s, ds in toks.items()}
    out = Path(args.out or f"runs/{args.dataset}/texting_s{args.seed}")
    out.mkdir(parents=True, exist_ok=True)
    log_f = open(out / "log.jsonl", "w")

    def log(rec):
        print(json.dumps(rec), flush=True)
        log_f.write(json.dumps(rec) + "\n")
        log_f.flush()

    log({"event": "setup", "dataset": args.dataset, "method": "texting", "vocab": len(vocab), "glove_hits": hit,
         "avg_nodes": float(np.mean([len(g[0]) for g in graphs["train"]]))})
    model = TextING(emb, args.hidden, L).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    train_freq = Y["train"].mean(0)

    @torch.no_grad()
    def predict(s):
        model.eval()
        probs = []
        for st in range(0, len(graphs[s]), args.bs):
            idx = range(st, min(st + args.bs, len(graphs[s])))
            logits = model(*collate(graphs[s], idx, dev), len(idx))
            probs.append((torch.softmax(logits, 1) if single else torch.sigmoid(logits)).cpu())
        model.train()
        return torch.cat(probs).numpy()

    yt = torch.as_tensor(Y["train"], device=dev)
    best, best_state, best_epoch = -1.0, None, 0
    for epoch in range(1, args.epochs + 1):
        perm = rng.permutation(len(graphs["train"]))
        tot = 0.0
        for st in range(0, len(perm), args.bs):
            idx = perm[st:st + args.bs]
            logits = model(*collate(graphs["train"], idx, dev), len(idx))
            y = yt[torch.as_tensor(idx, device=dev)]
            if single:
                loss = F.cross_entropy(logits, y.argmax(1))
            else:  # summed over labels (the multi-label analogue of the per-sample softmax CE)
                loss = F.binary_cross_entropy_with_logits(logits, y, reduction="none").sum(1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        val = evaluate(predict("val"), Y["val"], train_freq, single)
        if val["mAP"] > best:
            best, best_epoch = val["mAP"], epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if epoch % 10 == 0 or epoch == 1:
            log({"event": "epoch", "epoch": epoch, "train_loss": tot / len(perm), "val_mAP": val["mAP"],
                 "val_rare_f1@30": val["rare_f1@30"]})
    model.load_state_dict(best_state)
    probs = predict("test")
    np.save(out / "test_probs.npy", probs)
    test = evaluate(probs, Y["test"], train_freq, single)
    (out / "results.json").write_text(json.dumps(
        {"dataset": args.dataset, "method": "texting", "seed": args.seed, "best_epoch": best_epoch, "val_mAP": best,
         "test": test, "label_names": meta["labels"], "train_freq": train_freq.tolist()}, indent=1))
    log({"event": "test", "best_epoch": best_epoch, **{k: v for k, v in test.items() if not k.startswith("per_label")}})


if __name__ == "__main__":
    main()
