"""All prompts. Debate prompts follow Du et al. (2023); DALA prompts implement the annotated-prompt,
tiered-content and budget-warning mechanisms."""
from __future__ import annotations

from .data import ANSWER_FORMAT

DISTRIBUTED_NOTE = ("You only see part of the problem information; your teammates hold the rest. "
                    "In your response, first state the facts you know that teammates may lack, then solve the "
                    "problem using all information available to you.")


# ----------------------------------------------------------------------------- single agent baselines

def vanilla(problem_text: str, kind: str) -> list[dict]:
    """Plain input-output prompting: the problem and the required answer format, no reasoning cue."""
    return [{"role": "user", "content": f"{problem_text}\n\n{ANSWER_FORMAT[kind]}"}]


def cot(problem_text: str, kind: str) -> list[dict]:
    return [{"role": "user", "content": f"{problem_text}\n\nLet's think step by step. {ANSWER_FORMAT[kind]}"}]


def php_followup(problem_text: str, kind: str, hints: list[str]) -> list[dict]:
    """Progressive-Hint Prompting (Zheng et al. 2023): re-ask with previous answers as hints."""
    h = ", ".join(hints)
    return [{"role": "user", "content": f"{problem_text} (Hint: The answer is near to {h}).\n\n"
                                        f"We know the Answer Hints: {h}. With the Answer Hints: {h}, we will answer "
                                        f"the question. Let's think step by step. {ANSWER_FORMAT[kind]}"}]


# ----------------------------------------------------------------------------- LLM-Debate (Du et al. 2023)

def debate_first(view: str, kind: str, distributed: bool) -> str:
    note = f"\n\n{DISTRIBUTED_NOTE}" if distributed else ""
    return f"Can you solve the following problem?\n{view}{note}\n\nExplain your reasoning. {ANSWER_FORMAT[kind]}"


def debate_followup(view: str, kind: str, others: list[str]) -> str:
    s = "These are the solutions to the problem from other agents: "
    for o in others:
        s += f"\n\n One agent solution: ```{o}```"
    return (s + "\n\n Using the solutions from other agents as additional information, can you provide your answer "
                f"to the problem? \n The original problem is:\n{view}\n{ANSWER_FORMAT[kind]}")


# ----------------------------------------------------------------------------- DALA

def dala_system(agent: int, n_agents: int) -> str:
    return (f"You are Agent {agent + 1} in a team of {n_agents} AI agents solving a problem together. The agents "
            "communicate through a shared channel run as an auction: speaking costs tokens from a limited team "
            "budget, and an agent's bid is the predicted value of its message divided by the message length, so "
            "only concise, high-value messages are broadcast to the team.")


def dala_candidate(annotated_view: str, kind: str, distributed: bool, own_prev: str | None,
                   broadcasts: list[str], remaining: int, episode_budget: int, warn: bool) -> str:
    parts = ["Meta-instruction: every word of the problem below is followed by a bracketed importance weight in "
             "[0.1, 1.0]; higher weights mark the words that matter most for solving the problem. Pay most attention "
             "to high-weight words.",
             f"Problem (annotated):\n{annotated_view}"]
    if distributed:
        parts.append(DISTRIBUTED_NOTE)
    if own_prev is not None:
        parts.append(f"Your previous answer:\n{own_prev}")
        parts.append("Messages broadcast to the team so far:\n" + "\n".join(broadcasts) if broadcasts
                     else "No messages have been broadcast to the team yet.")
    budget = f"Team communication budget: {remaining} of {episode_budget} tokens left."
    if warn:
        budget += " BUDGET WARNING: the budget is nearly exhausted; keep your message as short as possible."
    parts.append(budget)
    task = ("Taking the broadcast messages into account, re-examine the problem and give your (possibly updated) "
            "solution step by step." if own_prev is not None else "Solve the problem step by step.")
    parts.append(f"{task} {ANSWER_FORMAT[kind]}")
    return "\n\n".join(parts)


TIER_INSTRUCTIONS = {
    "summary": ("Rewrite the following message as a concise summary of at most three sentences for your teammates. "
                "Keep the essential facts, numbers, key reasoning steps and the final answer in \\boxed{}."),
    "keywords": ("Compress the following message into keywords only: a short semicolon-separated list of the key "
                 "facts, numbers, intermediate results and the final answer in \\boxed{}. Start with 'Keywords:' and "
                 "do not write full sentences."),
}
TIER_MAX_TOKENS = {"summary": 160, "keywords": 80}


def dala_tier(message: str, tier: str) -> list[dict]:
    """Secondary formatting prompt for the Summary / Keywords tiers."""
    return [{"role": "user", "content": f"{TIER_INSTRUCTIONS[tier]}\n\nMessage:\n{message}"}]
