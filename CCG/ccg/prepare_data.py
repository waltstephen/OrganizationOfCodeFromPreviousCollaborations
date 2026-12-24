"""Download and convert the four benchmarks into a common JSONL format.

Output layout (per dataset) under data/processed/<name>/:
  train.jsonl / val.jsonl / test.jsonl  -- {"id": str, "text": str, "labels": [int, ...]}
  meta.json                             -- label names, natural-language label descriptions
                                           (used for f_semantic), single_label flag.

Datasets
  20ng     : 20 Newsgroups "bydate" split (sklearn), 20 labels, single-label.
  reuters  : Reuters-21578 ModApte split (NLTK copy), 90 labels, multi-label.
  ohsumed  : OHSUMED first-20000-docs (Joachims, 1998), 23 MeSH disease categories, multi-label.
  dbpedia  : DBpedia-14 (Zhang et al., 2015), long-tailed subsample (see README).
Validation sets are 10% of the official training split (15% profile-matched sample for DBpedia-LT).
"""
import argparse
import json
import random
import tarfile
import urllib.request
from pathlib import Path

import numpy as np

RAW = Path("data/raw")
OUT = Path("data/processed")
SEED = 42

NG20_DESC = {
    "alt.atheism": "atheism",
    "comp.graphics": "computer graphics",
    "comp.os.ms-windows.misc": "Microsoft Windows operating system",
    "comp.sys.ibm.pc.hardware": "IBM PC computer hardware",
    "comp.sys.mac.hardware": "Apple Macintosh computer hardware",
    "comp.windows.x": "X Window System software",
    "misc.forsale": "items for sale",
    "rec.autos": "automobiles and cars",
    "rec.motorcycles": "motorcycles",
    "rec.sport.baseball": "baseball sport",
    "rec.sport.hockey": "ice hockey sport",
    "sci.crypt": "cryptography and encryption",
    "sci.electronics": "electronics",
    "sci.med": "medicine and health",
    "sci.space": "space and astronomy",
    "soc.religion.christian": "Christian religion",
    "talk.politics.guns": "politics of guns and firearms",
    "talk.politics.mideast": "Middle East politics",
    "talk.politics.misc": "miscellaneous politics",
    "talk.religion.misc": "miscellaneous religion",
}

REUTERS_DESC = {
    "acq": "corporate acquisitions and mergers", "alum": "aluminium", "barley": "barley",
    "bop": "balance of payments", "carcass": "animal carcass meat", "castor-oil": "castor oil",
    "cocoa": "cocoa", "coconut": "coconut", "coconut-oil": "coconut oil", "coffee": "coffee",
    "copper": "copper", "copra-cake": "copra cake", "corn": "corn", "cotton": "cotton",
    "cotton-oil": "cottonseed oil", "cpi": "consumer price index inflation",
    "cpu": "industrial capacity utilization", "crude": "crude oil", "dfl": "Dutch guilder currency",
    "dlr": "US dollar currency", "dmk": "German mark currency", "earn": "corporate earnings and profits",
    "fuel": "fuel oil", "gas": "gasoline", "gnp": "gross national product economic growth",
    "gold": "gold", "grain": "grain", "groundnut": "groundnuts peanuts", "groundnut-oil": "groundnut oil",
    "heat": "heating oil", "hog": "hogs and pigs", "housing": "housing starts",
    "income": "personal income", "instal-debt": "instalment consumer debt", "interest": "interest rates",
    "ipi": "industrial production index", "iron-steel": "iron and steel", "jet": "jet fuel",
    "jobs": "employment and unemployment", "l-cattle": "live cattle", "lead": "lead metal",
    "lei": "leading economic indicators", "lin-oil": "linseed oil", "livestock": "livestock",
    "lumber": "lumber and timber", "meal-feed": "animal feed meal", "money-fx": "foreign exchange money markets",
    "money-supply": "money supply", "naphtha": "naphtha", "nat-gas": "natural gas", "nickel": "nickel",
    "nkr": "Norwegian krone currency", "nzdlr": "New Zealand dollar currency", "oat": "oats",
    "oilseed": "oilseeds", "orange": "oranges and orange juice", "palladium": "palladium",
    "palm-oil": "palm oil", "palmkernel": "palm kernel", "pet-chem": "petrochemicals",
    "platinum": "platinum", "potato": "potatoes", "propane": "propane",
    "rand": "South African rand currency", "rape-oil": "rapeseed oil", "rapeseed": "rapeseed",
    "reserves": "foreign exchange reserves", "retail": "retail sales", "rice": "rice", "rubber": "rubber",
    "rye": "rye", "ship": "shipping", "silver": "silver", "sorghum": "sorghum", "soy-meal": "soybean meal",
    "soy-oil": "soybean oil", "soybean": "soybeans", "strategic-metal": "strategic metals",
    "sugar": "sugar", "sun-meal": "sunflower seed meal", "sun-oil": "sunflower oil",
    "sunseed": "sunflower seed", "tea": "tea", "tin": "tin", "trade": "international trade",
    "veg-oil": "vegetable oil", "wheat": "wheat", "wpi": "wholesale price index",
    "yen": "Japanese yen currency", "zinc": "zinc",
}

OHSUMED_DESC = {
    "C01": "Bacterial Infections and Mycoses", "C02": "Virus Diseases", "C03": "Parasitic Diseases",
    "C04": "Neoplasms", "C05": "Musculoskeletal Diseases", "C06": "Digestive System Diseases",
    "C07": "Stomatognathic Diseases", "C08": "Respiratory Tract Diseases",
    "C09": "Otorhinolaryngologic Diseases", "C10": "Nervous System Diseases", "C11": "Eye Diseases",
    "C12": "Urologic and Male Genital Diseases", "C13": "Female Genital Diseases and Pregnancy Complications",
    "C14": "Cardiovascular Diseases", "C15": "Hemic and Lymphatic Diseases",
    "C16": "Neonatal Diseases and Abnormalities", "C17": "Skin and Connective Tissue Diseases",
    "C18": "Nutritional and Metabolic Diseases", "C19": "Endocrine Diseases", "C20": "Immunologic Diseases",
    "C21": "Disorders of Environmental Origin", "C22": "Animal Diseases",
    "C23": "Pathological Conditions, Signs and Symptoms",
}

DBPEDIA_NAMES = ["Company", "EducationalInstitution", "Artist", "Athlete", "OfficeHolder",
                 "MeanOfTransportation", "Building", "NaturalPlace", "Village", "Animal", "Plant",
                 "Album", "Film", "WrittenWork"]
DBPEDIA_DESC = ["company", "educational institution", "artist", "athlete", "office holder politician",
                "means of transportation", "building", "natural place", "village", "animal", "plant",
                "music album", "film", "written work"]


def write_dataset(name, names, descs, single_label, train, val, test, extra=None):
    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)
    for split, rows in (("train", train), ("val", val), ("test", test)):
        with open(out / f"{split}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    meta = {"name": name, "labels": names, "descriptions": descs, "single_label": single_label,
            "sizes": {"train": len(train), "val": len(val), "test": len(test)}}
    if extra:
        meta.update(extra)
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    card = np.mean([len(r["labels"]) for r in train])
    print(f"[{name}] L={len(names)} train={len(train)} val={len(val)} test={len(test)} cardinality={card:.3f}")


def split_val(rows, num_labels, frac=0.1, seed=SEED):
    """Random 10% validation split; afterwards move back any val doc whose label would vanish from train."""
    rng = random.Random(seed)
    idx = list(range(len(rows)))
    rng.shuffle(idx)
    n_val = int(round(frac * len(rows)))
    val_idx, tr_idx = set(idx[:n_val]), idx[n_val:]
    counts = np.zeros(num_labels, int)
    for i in tr_idx:
        for l in rows[i]["labels"]:
            counts[l] += 1
    for i in sorted(val_idx):
        if any(counts[l] == 0 for l in rows[i]["labels"]):
            val_idx.discard(i)
            for l in rows[i]["labels"]:
                counts[l] += 1
    train = [rows[i] for i in range(len(rows)) if i not in val_idx]
    val = [rows[i] for i in sorted(val_idx)]
    return train, val


def prep_20ng():
    from sklearn.datasets import fetch_20newsgroups
    tr = fetch_20newsgroups(subset="train", data_home=str(RAW / "sklearn"))
    te = fetch_20newsgroups(subset="test", data_home=str(RAW / "sklearn"))
    names = list(tr.target_names)
    rows_tr = [{"id": f"tr{i}", "text": t, "labels": [int(y)]} for i, (t, y) in enumerate(zip(tr.data, tr.target))]
    rows_te = [{"id": f"te{i}", "text": t, "labels": [int(y)]} for i, (t, y) in enumerate(zip(te.data, te.target))]
    train, val = split_val(rows_tr, len(names))
    write_dataset("20ng", names, [NG20_DESC[n] for n in names], True, train, val, rows_te)


def prep_reuters():
    import nltk
    nltk.data.path.insert(0, str(RAW / "nltk_data"))
    nltk.download("reuters", download_dir=str(RAW / "nltk_data"), quiet=True)
    from nltk.corpus import reuters
    names = sorted(reuters.categories())
    lid = {n: i for i, n in enumerate(names)}
    rows_tr, rows_te = [], []
    for fid in reuters.fileids():
        r = {"id": fid, "text": reuters.raw(fid), "labels": sorted(lid[c] for c in reuters.categories(fid))}
        (rows_tr if fid.startswith("training/") else rows_te).append(r)
    train, val = split_val(rows_tr, len(names))
    write_dataset("reuters", names, [REUTERS_DESC[n] for n in names], False, train, val, rows_te)


OHSUMED_URL = "https://disi.unitn.it/moschitti/corpora/ohsumed-first-20000-docs.tar.gz"


def prep_ohsumed():
    root = RAW / "ohsumed-first-20000-docs"
    if not root.exists():
        import ssl
        tgz = RAW / "ohsumed-first-20000-docs.tar.gz"
        if not tgz.exists():
            # the host's TLS chain is incomplete; the archive is public and unauthenticated
            ctx = ssl.create_default_context()
            ctx.check_hostname = False
            ctx.verify_mode = ssl.CERT_NONE
            with urllib.request.urlopen(OHSUMED_URL, context=ctx) as r, open(tgz, "wb") as f:
                f.write(r.read())
        with tarfile.open(tgz) as t:
            t.extractall(RAW)
    names = sorted(p.name for p in (root / "training").iterdir())
    lid = {n: i for i, n in enumerate(names)}

    def load(split):
        docs = {}
        for cat in names:
            for p in sorted((root / split / cat).iterdir()):
                d = docs.setdefault(p.name, {"id": p.name, "text": " ".join(p.read_text(errors="ignore").split()),
                                             "labels": []})
                d["labels"].append(lid[cat])
        rows = [docs[k] for k in sorted(docs)]
        for r in rows:
            r["labels"] = sorted(set(r["labels"]))
        return rows

    train, val = split_val(load("training"), len(names))
    write_dataset("ohsumed", names, [OHSUMED_DESC[n] for n in names], False, train, val, load("test"))


def prep_dbpedia(scale=0.1, n_max_full=40000, train_total_full=240942, val_frac=0.15):
    """Long-tailed DBpedia-14 (exponential profile, Cui et al. 2019).

    The downloaded training split is class-balanced (40,000 docs per class), so the long tail is
    synthetic: the largest class keeps all 40,000 of its documents and each rank decays by rho, with
    rho solved so that the full-scale profile sums to 240,942 training docs. The training subsample
    keeps that shape at `scale` (=1/10) of the size for compute.
    """
    import pandas as pd
    from scipy.optimize import brentq
    C = len(DBPEDIA_NAMES)
    rho = brentq(lambda r: sum(n_max_full * r ** (-k / (C - 1)) for k in range(C)) - train_total_full, 1.01, 1e4)
    n_max = int(round(n_max_full * scale))
    rng = np.random.RandomState(SEED)
    order = rng.permutation(C)  # order[k] = class with the k-th largest training count
    counts = {int(order[k]): int(round(n_max * rho ** (-k / (C - 1)))) for k in range(C)}
    tr = pd.read_parquet(RAW / "dbpedia_train.parquet")
    te = pd.read_parquet(RAW / "dbpedia_test.parquet")
    train, val = [], []
    for c in range(C):
        idx = rng.permutation(np.where(tr.label.values == c)[0])
        n_tr, n_va = counts[c], int(round(val_frac * counts[c]))
        for split, sel in ((train, idx[:n_tr]), (val, idx[n_tr:n_tr + n_va])):
            for i in sel:
                split.append({"id": f"tr{i}", "text": f"{tr.title.iloc[i]}. {tr.content.iloc[i].strip()}",
                              "labels": [c]})
    rng.shuffle(train)
    rng.shuffle(val)
    test = [{"id": f"te{i}", "text": f"{t}. {c.strip()}", "labels": [int(y)]}
            for i, (t, c, y) in enumerate(zip(te.title, te.content, te.label))]
    write_dataset("dbpedia", DBPEDIA_NAMES, DBPEDIA_DESC, True, train, val, test,
                  extra={"imbalance_factor": rho, "train_counts": {DBPEDIA_NAMES[c]: counts[c] for c in range(C)}})


def download_dbpedia():
    base = "https://huggingface.co/datasets/fancyzhx/dbpedia_14/resolve/main/dbpedia_14/"
    for split in ("train", "test"):
        p = RAW / f"dbpedia_{split}.parquet"
        if not p.exists():
            urllib.request.urlretrieve(base + f"{split}-00000-of-00001.parquet", p)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["20ng", "reuters", "ohsumed", "dbpedia"])
    args = ap.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    for ds in args.datasets:
        if ds == "dbpedia":
            download_dbpedia()
        {"20ng": prep_20ng, "reuters": prep_reuters, "ohsumed": prep_ohsumed, "dbpedia": prep_dbpedia}[ds]()
