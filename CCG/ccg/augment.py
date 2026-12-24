"""Text-level environment augmentation and token-level counterfactual interventions.

* SynonymReplacer: WordNet synonym replacement of up to 15% of eligible words, never touching
  words that occur in the label descriptions (the identifiable "causally important keywords").
* make_counterfactual: x_cf -- perturbs 10-15% of the tokens, choosing among the half of
  the tokens with the lowest gradient-x-input saliency, half replaced by <mask>, half by random
  vocabulary tokens.
"""
import random
import re

import nltk
import torch

nltk.data.path.insert(0, "data/raw/nltk_data")

_WORD = re.compile(r"[A-Za-z][A-Za-z\-']+")


class SynonymReplacer:
    def __init__(self, protected_words, rate=0.15):
        from nltk.corpus import stopwords, wordnet
        for pkg in ("stopwords", "wordnet", "omw-1.4"):
            try:
                nltk.data.find(f"corpora/{pkg}")
            except LookupError:
                nltk.download(pkg, download_dir="data/raw/nltk_data", quiet=True)
        stop = set(stopwords.words("english"))
        self.wn = wordnet
        self.rate = rate
        self.skip = stop | {w.lower() for w in protected_words}
        self.cache = {}

    def synonyms(self, word):
        key = word.lower()
        if key not in self.cache:
            syn = set()
            for s in self.wn.synsets(key):
                for lem in s.lemma_names():
                    lem = lem.replace("_", " ")
                    if lem.lower() != key and lem.isascii():
                        syn.add(lem)
            self.cache[key] = sorted(syn)
        return self.cache[key]

    def __call__(self, text, rng: random.Random):
        parts = _WORD.split(text)
        words = _WORD.findall(text)
        eligible = [i for i, w in enumerate(words) if len(w) > 2 and w.lower() not in self.skip and self.synonyms(w)]
        n = int(self.rate * len(eligible))
        for i in rng.sample(eligible, n):
            s = rng.choice(self.synonyms(words[i]))
            words[i] = s.capitalize() if words[i][0].isupper() else s
        out = [parts[0]]
        for w, p in zip(words, parts[1:]):
            out += [w, p]
        return "".join(out)


@torch.no_grad()
def make_counterfactual(input_ids, attention_mask, saliency, special_ids, mask_id, vocab_size,
                        rate_range=(0.10, 0.15), generator=None):
    """Return x_cf input ids. saliency: (B, T) non-negative token saliency of the original input."""
    B, T = input_ids.shape
    dev = input_ids.device
    special = torch.zeros_like(input_ids, dtype=torch.bool)
    for s in special_ids:
        special |= input_ids == s
    valid = attention_mask.bool() & ~special
    n_valid = valid.sum(1)
    # rank tokens by saliency (invalid positions last); low-saliency half = candidate positions
    sal = saliency.float().masked_fill(~valid, float("inf"))
    sal_rank = sal.argsort(1).argsort(1)
    low = valid & (sal_rank < (n_valid[:, None] + 1) // 2)
    rate = torch.empty(B, device=dev).uniform_(*rate_range, generator=generator)
    k = torch.clamp((rate * n_valid).round().long(), min=1)
    keys = torch.rand(B, T, device=dev, generator=generator).masked_fill(~low, float("inf"))
    pick = (keys.argsort(1).argsort(1) < k[:, None]) & low
    use_mask = torch.rand(B, T, device=dev, generator=generator) < 0.5
    rand_tok = torch.randint(0, vocab_size, (B, T), device=dev, generator=generator)
    for s in special_ids:  # never insert special tokens
        rand_tok = torch.where(rand_tok == s, torch.full_like(rand_tok, mask_id), rand_tok)
    new = torch.where(use_mask, torch.full_like(input_ids, mask_id), rand_tok)
    return torch.where(pick, new, input_ids)
