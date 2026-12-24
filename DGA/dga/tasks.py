"""Countdown task: data, prompts, training reward and evaluation metric.

Everything here follows the d1 protocol (as in d-TreeRPO and DGA):
  * training prompts / reward: the d1 countdown reward (countdown_reward_func)
  * test prompts / metric:     the d1 countdown accuracy metric (parse_countdown_answers)
"""

import json
import re
from pathlib import Path

from datasets import load_dataset

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

TRAIN_SYSTEM_PROMPT = """
Respond in the following format:
<reasoning>
...
</reasoning>
<answer>
...
</answer>
"""

EVAL_SYSTEM_PROMPT = (
    "Using only the provided numbers, create an arithmetic expression that evaluates to exactly the provided "
    "target number. You may use the operations +, -, *, and / as needed, but each number must be used exactly "
    "once. Think step-by-step. After reasoning, provide only your final expression inside \\boxed"
    + "{}"
    + " tags without including an equals sign or the target number. For example: \\boxed{a + b * c}"
    + """Respond in the following format:
<reasoning>
Your reasoning here
</reasoning>
<answer>
\\boxed{...}
</answer>"""
)


# ----------------------------------------------------------------------------------------------- training
def train_examples(seed=42):
    """Countdown-Tasks-3to4 restricted to 3 numbers, shuffled with `seed`, last 500 held out (as in d1)."""
    data = load_dataset("Jiayi-Pan/Countdown-Tasks-3to4", split="train")
    data = data.filter(lambda x: len(x["nums"]) == 3).shuffle(seed=seed)
    data = data.select(range(0, len(data) - 500))
    return data


def train_prompt(tokenizer, nums, target):
    content = (
        f"{TRAIN_SYSTEM_PROMPT}\nUsing only the numbers {nums}, create an arithmetic expression that evaluates "
        f"to exactly {target}. You must use all numbers from the list, and each number must be used exactly "
        "once. You may use the operations +, -, *, and / as needed. After reasoning, provide only your final "
        "expression inside <answer></answer> tags without including an equals sign or the target number. For "
        "example, if the numbers are [2, 3, 4] and the target is 5, a valid answer is: <answer>\n2*4-3\n</answer>"
    )
    return tokenizer.apply_chat_template([{"role": "user", "content": content}], add_generation_prompt=True, tokenize=False)


def _numbers_ok(equation, numbers):
    try:
        return sorted(int(n) for n in re.findall(r"\d+", equation)) == sorted(numbers)
    except ValueError:
        return False


def _safe_eval(equation):
    if not re.match(r"^[\d+\-*/().\s]+$", equation):
        return None
    try:
        return eval(equation, {"__builtins__": None}, {})
    except Exception:
        return None


def train_reward(completion, numbers, target):
    """d1 countdown_reward_func: 1.0 if correct, 0.1 if an <answer> is present but wrong, 0 otherwise."""
    matches = re.findall(r"<answer>(.*?)</answer>", completion, re.DOTALL)
    if not matches:
        return 0.0
    equation = matches[-1].strip()
    if not _numbers_ok(equation, numbers):
        return 0.1
    result = _safe_eval(equation)
    if result is None:
        return 0.1
    return 1.0 if abs(result - target) < 1e-5 else 0.1


# ----------------------------------------------------------------------------------------------- evaluation
def test_examples():
    """d1 `dataset/countdown_cd3_test.jsonl` (256 problems; d1 evaluates all of them)."""
    rows = [json.loads(l) for l in (DATA_DIR / "countdown_cd3_test.jsonl").read_text().splitlines() if l.strip()]
    return [{"numbers": [int(n) for n in r["input"].split(",")], "target": int(r["output"])} for r in rows]


def eval_prompt(tokenizer, numbers, target):
    question = f"Numbers: {numbers}\nTarget: {target}"
    messages = [{"role": "user", "content": EVAL_SYSTEM_PROMPT + "\n\n" + question}]
    return tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False) + "<reasoning>"


def _last_boxed_only_string(string):
    # d1 eval/parser_helper.py
    idx = string.rfind("\\boxed")
    if "\\boxed " in string:
        return "\\boxed " + string.split("\\boxed ")[-1].split("$")[0]
    if idx < 0:
        idx = string.rfind("\\fbox")
        if idx < 0:
            return string
    depth, right = 0, None
    for i in range(idx, len(string)):
        if string[i] == "{":
            depth += 1
        if string[i] == "}":
            depth -= 1
            if depth == 0:
                right = i
                break
    return None if right is None else string[idx : right + 1]


def _remove_boxed(s):
    # d1 eval/parser_helper.py (raises TypeError on None, which triggers the <answer> fallback)
    if "\\boxed " in s:
        return s[len("\\boxed ") :]
    left = "\\boxed{"
    if s[: len(left)] == left and s[-1:] == "}":
        return s[len(left) : -1]
    return s


def eval_correct(generation, numbers, target):
    """d1 parse_countdown_answers: returns (is_correct, extracted_equation)."""
    try:
        equation = _remove_boxed(_last_boxed_only_string(generation))
    except TypeError:
        m = re.search(r"<answer>(.*?)</answer>", generation, re.DOTALL)
        equation = m.group(1).strip() if m else generation
    equation = equation.replace(r"\div", "/").replace(r"\times", "*").replace(r"\cdot", "*")
    m = re.search(r"([0-9+\-*/() ]+)=[0-9. ]+", equation)
    if m:
        equation = m.group(1).strip()
    if not _numbers_ok(equation, numbers):
        return False, equation
    if not re.match(r"^[\d+\-*/().\s]+$", equation):
        return False, equation
    try:
        result = eval(equation.strip(), {"__builtins__": None}, {})
    except Exception:
        return False, equation
    return abs(result - target) < 1e-5, equation
