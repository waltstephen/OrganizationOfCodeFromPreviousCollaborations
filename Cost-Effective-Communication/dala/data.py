"""Benchmark loading, information distribution and answer checking.

Benchmarks (all real HuggingFace datasets):
  gsm8k       openai/gsm8k (main)          train -> optimisation set, test -> evaluation
  mmlu        cais/mmlu (all)              validation -> optimisation set, test (stratified) -> evaluation
  multiarith  ChilleD/MultiArith           train / test
  svamp       ChilleD/SVAMP                train / test
  aqua        deepmind/aqua_rat (raw)      train / test
  math500     HuggingFaceH4/MATH-500       2% optimisation / 98% evaluation (standard protocol, no train set)
  humaneval   openai/openai_humaneval      2% optimisation / 98% evaluation; pass@1 by executing the unit tests
"""
from __future__ import annotations

import random
import re
import subprocess
import sys
import tempfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from datasets import load_dataset

LETTERS = "ABCDE"


@dataclass
class Problem:
    pid: str
    benchmark: str
    kind: str  # "number" | "choice" | "math" | "code"
    stem: str  # question text (word problems: full statement; code: function signature + docstring)
    answer: str  # gold answer (normalised string / letter / latex; empty for code, which is unit-tested)
    options: list[str] = field(default_factory=list)
    subject: str = ""
    meta: dict = field(default_factory=dict)  # code: unit tests and entry point

    def full_text(self) -> str:
        if self.kind == "code":
            return f"Complete the following Python function.\n```python\n{self.stem}```"
        if not self.options:
            return self.stem
        opts = "\n".join(f"{LETTERS[k]}) {o}" for k, o in enumerate(self.options))
        return f"{self.stem}\n{opts}"


# ----------------------------------------------------------------------------- loading

def _gsm8k_gold(ans: str) -> str:
    return ans.split("####")[-1].strip().replace(",", "")


def _strip_num(x) -> str:
    s = str(x).strip().replace(",", "")
    f = float(s)
    return str(int(f)) if f == int(f) else str(f)


def _aqua_options(opts: list[str]) -> list[str]:
    return [re.sub(r"^[A-E]\)\s*", "", o).strip() for o in opts]


def load_split(benchmark: str, split: str, limit: int | None = None, seed: int = 0) -> list[Problem]:
    """split in {"train", "eval"}; train = optimisation set for the DALA policy."""
    rng = random.Random(seed)
    probs: list[Problem]
    if benchmark == "gsm8k":
        ds = load_dataset("openai/gsm8k", "main")["train" if split == "train" else "test"]
        probs = [Problem(f"gsm8k-{split}-{i}", "gsm8k", "number", r["question"].strip(), _gsm8k_gold(r["answer"]))
                 for i, r in enumerate(ds)]
    elif benchmark == "mmlu":
        ds = load_dataset("cais/mmlu", "all")["validation" if split == "train" else "test"]
        probs = [Problem(f"mmlu-{split}-{i}", "mmlu", "choice", r["question"].strip(), LETTERS[r["answer"]],
                         [str(c) for c in r["choices"]], r["subject"]) for i, r in enumerate(ds)]
        if split == "eval" and limit is not None:
            # stratified: equal number of questions per subject (57 subjects)
            by_subj: dict[str, list[Problem]] = {}
            for p in probs:
                by_subj.setdefault(p.subject, []).append(p)
            per = max(1, limit // len(by_subj))
            probs = []
            for s in sorted(by_subj):
                probs.extend(rng.sample(by_subj[s], min(per, len(by_subj[s]))))
            return probs
    elif benchmark == "multiarith":
        ds = load_dataset("ChilleD/MultiArith")["train" if split == "train" else "test"]
        probs = [Problem(f"multiarith-{split}-{i}", "multiarith", "number", r["question"].strip(), _strip_num(r["final_ans"]))
                 for i, r in enumerate(ds)]
    elif benchmark == "svamp":
        ds = load_dataset("ChilleD/SVAMP")["train" if split == "train" else "test"]
        probs = [Problem(f"svamp-{split}-{i}", "svamp", "number", r["question_concat"].strip(), _strip_num(r["Answer"]))
                 for i, r in enumerate(ds)]
    elif benchmark == "aqua":
        ds = load_dataset("deepmind/aqua_rat", "raw")["train" if split == "train" else "test"]
        probs = [Problem(f"aqua-{split}-{i}", "aqua", "choice", r["question"].strip(), r["correct"].strip(),
                         _aqua_options(r["options"])) for i, r in enumerate(ds)]
    elif benchmark in ("math500", "humaneval"):
        if benchmark == "math500":
            ds = load_dataset("HuggingFaceH4/MATH-500")["test"]
            allp = [Problem(r["unique_id"], "math500", "math", r["problem"].strip(), r["answer"].strip(),
                            subject=r["subject"]) for r in ds]
        else:
            ds = load_dataset("openai/openai_humaneval")["test"]
            allp = [Problem(r["task_id"], "humaneval", "code", r["prompt"], "",
                            meta={"test": r["test"], "entry_point": r["entry_point"]}) for r in ds]
        idx = list(range(len(allp)))
        random.Random(1234).shuffle(idx)
        n_opt = round(0.02 * len(allp))
        chosen = idx[:n_opt] if split == "train" else sorted(idx[n_opt:])
        probs = [allp[i] for i in chosen]
    else:
        raise ValueError(f"unknown benchmark {benchmark}")
    if limit is not None and limit < len(probs):
        probs = rng.sample(probs, limit)
    return probs


# ----------------------------------------------------------------------------- information distribution

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9$\"'(])")


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT_SPLIT.split(text.strip()) if s.strip()]


def agent_view(p: Problem, agent: int, n_agents: int, info: str) -> str:
    """Text of the problem visible to `agent`.

    info == "full": every agent sees the whole problem.
    info == "distributed": essential information is split among agents so that
      no single agent can solve the task alone.
      * word problems: the question sentence is shared, the preceding fact sentences are dealt round-robin;
      * multiple choice: the stem is shared, answer options are dealt round-robin.
    """
    if info == "full":
        return p.full_text()
    if info != "distributed":
        raise ValueError(info)
    if p.kind == "choice":
        mine = [k for k in range(len(p.options)) if k % n_agents == agent]
        opts = "\n".join(f"{LETTERS[k]}) {p.options[k]}" for k in mine)
        return (f"{p.stem}\n[You can only see options {', '.join(LETTERS[k] for k in mine)}; the other "
                f"{len(p.options) - len(mine)} options are held by your teammates.]\n{opts}")
    if p.kind == "number":
        sents = split_sentences(p.stem)
        question, facts = sents[-1], sents[:-1]
        mine = [f for k, f in enumerate(facts) if k % n_agents == agent]
        known = " ".join(mine) if mine else "(none)"
        return (f"Facts you know (teammates know the other {len(facts) - len(mine)} fact sentence(s)): {known}\n"
                f"Question: {question}")
    raise ValueError(f"distributed information not defined for kind={p.kind}")


# ----------------------------------------------------------------------------- answer extraction / checking

def last_boxed(text: str) -> str | None:
    i = text.rfind("\\boxed")
    if i < 0:
        return None
    j = text.find("{", i)
    if j < 0:
        return None
    depth = 0
    for k in range(j, len(text)):
        if text[k] == "{":
            depth += 1
        elif text[k] == "}":
            depth -= 1
            if depth == 0:
                return text[j + 1:k].strip()
    return None


_NUM = re.compile(r"-?\d[\d,]*\.?\d*")


def _to_number(s: str) -> str | None:
    s = s.replace("\\$", "").replace("$", "").replace("\\%", "").replace("%", "")
    s = re.sub(r"\\text\{[^}]*\}", "", s)
    s = s.replace("\\!", "").replace("{,}", "")
    m = re.match(r"^\s*\\frac\{(-?\d+)\}\{(\d+)\}\s*$", s)
    if m:
        return _canon(float(m.group(1)) / float(m.group(2)))
    nums = _NUM.findall(s)
    if not nums:
        return None
    try:
        return _canon(float(nums[-1].replace(",", "").rstrip(".")))
    except ValueError:
        return None


def _canon(f: float) -> str:
    return str(int(round(f))) if abs(f - round(f)) < 1e-6 else f"{f:.6g}"


def extract_answer(kind: str, text: str) -> str | None:
    box = last_boxed(text)
    if kind == "number":
        if box is not None:
            n = _to_number(box)
            if n is not None:
                return n
        m = re.findall(r"answer is[:\s]*\$?\s*(-?[\d,]*\.?\d+)", text, flags=re.I)
        if m:
            return _to_number(m[-1])
        return _to_number(text[-200:]) if text else None
    if kind == "choice":
        if box is not None:
            m = re.search(r"[A-E]", box.replace("\\text", ""))
            if m:
                return m.group(0)
        m = re.findall(r"answer is[:\s]*\(?([A-E])\b", text, flags=re.I)
        return m[-1].upper() if m else None
    if kind == "math":
        return box
    if kind == "code":  # last code block that defines a function (skips trailing usage-example blocks)
        blocks = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)```", text, flags=re.S)
        defs = [b for b in blocks if re.search(r"^\s*def ", b, flags=re.M)]
        return (defs or blocks)[-1].strip() if blocks else None
    raise ValueError(kind)


def _math_equal(a: str, b: str) -> bool:
    from math_verify import parse, verify
    try:
        return bool(verify(parse(f"$\\boxed{{{b}}}$"), parse(f"$\\boxed{{{a}}}$")))
    except Exception:  # math_verify raises on unparsable latex -> fall back to exact string match
        return a.replace(" ", "") == b.replace(" ", "")


def answers_equal(kind: str, a: str | None, b: str | None) -> bool:
    if a is None or b is None:
        return False
    if kind in ("number", "choice"):
        if kind == "number":
            try:
                return abs(float(a) - float(b)) < 1e-4 * max(1.0, abs(float(b)))
            except ValueError:
                return a == b
        return a == b
    if kind == "code":
        return a.strip() == b.strip()
    return _math_equal(a, b)


def _passes_tests(p: Problem, code: str, timeout: float = 15.0) -> bool:
    """HumanEval pass@1: run the official `check` against the completed function in a fresh interpreter.
    The prompt is prepended so helper functions/imports it defines are available."""
    program = f"{p.stem}\n\n{code}\n\n{p.meta['test']}\n\ncheck({p.meta['entry_point']})\n"
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "prog.py"
        path.write_text(program)
        try:
            r = subprocess.run([sys.executable, str(path)], cwd=d, capture_output=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return False
    return r.returncode == 0


def is_correct(p: Problem, pred: str | None) -> bool:
    if p.kind == "code":
        return pred is not None and _passes_tests(p, pred)
    return answers_equal(p.kind, pred, p.answer)


def majority_vote(kind: str, answers: list[str | None]) -> str | None:
    """Plurality vote over agents' final answers; ties broken by agent order (first agent wins)."""
    valid = [a for a in answers if a is not None]
    if not valid:
        return None
    if kind in ("number", "choice"):
        return Counter(valid).most_common(1)[0][0]
    clusters: list[list[str]] = []
    for a in valid:
        for c in clusters:
            if answers_equal(kind, a, c[0]):
                c.append(a)
                break
        else:
            clusters.append([a])
    return max(clusters, key=len)[0]


ANSWER_FORMAT = {
    "number": "End your response with the final numerical answer in the form \\boxed{answer}.",
    "choice": "End your response with the letter of the correct option in the form \\boxed{X}.",
    "math": "End your response with the final answer in the form \\boxed{answer}.",
    "code": "End your response with the complete Python function (including imports) in one ```python code block.",
}
