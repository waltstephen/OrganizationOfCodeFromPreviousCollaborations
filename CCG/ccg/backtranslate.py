"""Sentence-level back-translation (EN -> pivot -> EN) of the training split with MarianMT.

Used to build the augmented environments E_m of the Causal Invariance Loss: sentence-level
paraphrasing via back-translation through an intermediate pivot language (EN -> pivot -> EN).
Only the prefix the encoder can see is translated (first --max_words words, the encoder truncates at
256 sub-word tokens anyway). Output: data/processed/<ds>/bt_<pivot>.jsonl with {"id", "text"}.
"""
import argparse
import json
import re
import time
from pathlib import Path

import nltk
import torch
import transformers
from transformers import MarianMTModel, MarianTokenizer

nltk.data.path.insert(0, "data/raw/nltk_data")
for _pkg in ("punkt", "punkt_tab"):
    try:
        nltk.data.find(f"tokenizers/{_pkg}")
    except LookupError:
        nltk.download(_pkg, download_dir="data/raw/nltk_data", quiet=True)
transformers.logging.set_verbosity_error()
MAX_SEG_WORDS = 60


def segment(text, max_words):
    """Split the first `max_words` words of a document into sentences (<= 60-word chunks).
    Hard line breaks are reflowed first: the corpora wrap sentences across lines."""
    sents = nltk.sent_tokenize(" ".join(text.split()[:max_words]))
    pieces = []
    for s in sents:
        sw = s.split()
        pieces += [" ".join(sw[i:i + MAX_SEG_WORDS]) for i in range(0, len(sw), MAX_SEG_WORDS)]
    return pieces


def keep_translation(src, bt):
    """Reject degenerate MT outputs (hallucinated/repetitive or truncated) -- keep the source sentence."""
    n_src, n_bt = len(src.split()), len(bt.split())
    return 0.5 * n_src <= n_bt <= 2 * n_src + 3


@torch.no_grad()
def translate(segs, name, device, max_batch_tokens=12000):
    tok = MarianTokenizer.from_pretrained(name)
    model = MarianMTModel.from_pretrained(name).to(device).half().eval()
    lens = [len(s) for s in segs]
    order = sorted(range(len(segs)), key=lambda i: -lens[i])
    out = [None] * len(segs)
    i, t0 = 0, time.time()
    while i < len(order):
        # length-bucketed batches (characters ~ 4x tokens)
        bs = max(8, min(256, max_batch_tokens // max(16, lens[order[i]] // 4)))
        idx = order[i:i + bs]
        enc = tok([segs[j] for j in idx], return_tensors="pt", padding=True, truncation=True, max_length=256).to(device)
        gen = model.generate(**enc, num_beams=1, do_sample=False, no_repeat_ngram_size=3,
                             max_new_tokens=int(enc.input_ids.shape[1] * 1.5) + 10)
        for j, t in zip(idx, tok.batch_decode(gen, skip_special_tokens=True)):
            out[j] = t
        i += bs
    print(f"  {name}: {len(segs)} segments in {time.time() - t0:.0f}s", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--pivot", default="de")
    ap.add_argument("--max_words", type=int, default=300)
    args = ap.parse_args()
    d = Path("data/processed") / args.dataset
    rows = [json.loads(l) for l in open(d / "train.jsonl")]
    out = d / f"bt_{args.pivot}.jsonl"
    if out.exists() and sum(1 for _ in open(out)) == len(rows):
        print(f"[{args.dataset}] {out} already complete, skipping", flush=True)
        return
    docs = [segment(r["text"], args.max_words) for r in rows]
    uniq = sorted({s for doc in docs for s in doc if re.search(r"[A-Za-z]", s)})
    print(f"[{args.dataset}] {len(rows)} docs, {len(uniq)} unique segments", flush=True)
    dev = "cuda"
    mid = translate(uniq, f"Helsinki-NLP/opus-mt-en-{args.pivot}", dev)
    back = translate(mid, f"Helsinki-NLP/opus-mt-{args.pivot}-en", dev)
    table = {s: b for s, b in zip(uniq, back) if keep_translation(s, b)}
    print(f"  kept {len(table)}/{len(uniq)} back-translated segments (length filter)", flush=True)
    tmp = out.with_suffix(".jsonl.tmp")  # written then renamed, so a killed run never leaves a truncated file
    with open(tmp, "w") as f:
        for r, doc in zip(rows, docs):
            f.write(json.dumps({"id": r["id"], "text": " ".join(table.get(s, s) for s in doc)}) + "\n")
    tmp.rename(out)


if __name__ == "__main__":
    main()
