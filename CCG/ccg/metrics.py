"""Evaluation metrics: mAP and Rare-Label F1 @ p%."""
import numpy as np
from sklearn.metrics import average_precision_score, f1_score

RARE_FRACS = (0.2, 0.3, 0.4, 0.5)


def decode(probs, single_label):
    """Single-label datasets (cardinality 1): top-1 label. Multi-label: sigmoid >= 0.5."""
    if single_label:
        pred = np.zeros_like(probs, dtype=np.int64)
        pred[np.arange(len(probs)), probs.argmax(1)] = 1
        return pred
    return (probs >= 0.5).astype(np.int64)


def rare_subset(train_freq, frac):
    """Labels whose training frequency is in the bottom `frac` (ceil(frac * L) labels)."""
    k = int(np.ceil(frac * len(train_freq)))
    return np.argsort(train_freq, kind="stable")[:k]


def evaluate(probs, Y, train_freq, single_label):
    Y = Y.astype(np.int64)
    pred = decode(probs, single_label)
    has_pos = Y.sum(0) > 0
    ap = np.full(Y.shape[1], np.nan)
    for l in np.where(has_pos)[0]:
        ap[l] = average_precision_score(Y[:, l], probs[:, l])
    f1_per = f1_score(Y, pred, average=None, zero_division=0)
    res = {
        "mAP": float(np.nanmean(ap)) * 100,
        "micro_f1": float(f1_score(Y, pred, average="micro", zero_division=0)) * 100,
        "macro_f1": float(f1_per.mean()) * 100,
    }
    for frac in RARE_FRACS:
        idx = rare_subset(train_freq, frac)
        res[f"rare_f1@{int(frac * 100)}"] = float(f1_per[idx].mean()) * 100
        res[f"rare_microf1@{int(frac * 100)}"] = float(
            f1_score(Y[:, idx], pred[:, idx], average="micro", zero_division=0)) * 100
    res["per_label_f1"] = [float(v) for v in f1_per]
    res["per_label_ap"] = [None if np.isnan(v) else float(v) for v in ap]
    return res
