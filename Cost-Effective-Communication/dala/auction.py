"""Budget-constrained combinatorial VCG auction."""
from __future__ import annotations

from dataclasses import dataclass


def solve_wdp(bids: dict[int, float], lengths: dict[int, int], cap: int) -> tuple[list[int], float]:
    """Winner Determination Problem: 0/1 knapsack maximising the sum of bids s.t. sum of lengths <= cap.

    Exact dynamic programme over integer token capacity.
    """
    items = sorted(bids)
    cap = max(0, int(cap))
    best = [0.0] * (cap + 1)
    take = [[False] * (cap + 1) for _ in items]
    for k, a in enumerate(items):
        w, v = lengths[a], bids[a]
        if v <= 0 or w > cap:
            continue
        for c in range(cap, w - 1, -1):
            if best[c - w] + v > best[c] + 1e-15:
                best[c] = best[c - w] + v
                take[k][c] = True
    winners, c = [], cap
    for k in range(len(items) - 1, -1, -1):
        if take[k][c]:
            winners.append(items[k])
            c -= lengths[items[k]]
    return sorted(winners), best[cap]


@dataclass
class AuctionResult:
    winners: list[int]
    payments: dict[int, float]  # VCG payment p_j for every agent (0 for losers)
    cost: int  # C^(t): total tokens of the winning messages
    valid: list[int]


def vcg_auction(bids: dict[int, float], lengths: dict[int, int], cap: int) -> AuctionResult:
    """Run one auction round. `bids`/`lengths` hold only agents that submitted a (non-silent) message."""
    valid = [a for a in bids if lengths[a] <= cap]  # budget filtering
    vb = {a: bids[a] for a in valid}
    vl = {a: lengths[a] for a in valid}
    winners, total = solve_wdp(vb, vl, cap)
    payments = {a: 0.0 for a in bids}
    for j in winners:  # VCG externality imposed on the others
        others_b = {a: b for a, b in vb.items() if a != j}
        _, v_without_j = solve_wdp(others_b, vl, cap)
        payments[j] = max(0.0, v_without_j - (total - vb[j]))
    return AuctionResult(winners, payments, sum(lengths[j] for j in winners), valid)


class Budget:
    """Hierarchical token budget: episode budget -> dynamic round budget -> hard cap."""

    def __init__(self, episode: int, rounds: int, hard: int, dynamic: bool = True):
        self.episode, self.rounds, self.hard, self.dynamic = episode, rounds, hard, dynamic
        self.spent = 0

    @property
    def remaining(self) -> int:
        return max(0, self.episode - self.spent)

    def cap(self, t: int) -> int:
        """B_max^(t) for auction round t (1-indexed)."""
        if self.dynamic:  # B_round^(t) = (B_episode - sum_{k<t} C^(k)) / (T - t + 1)
            round_budget = self.remaining / (self.rounds - t + 1)
        else:  # ablation "w/o Dynamic Budget": fixed per-round share, still bounded by what is left
            round_budget = min(self.episode / self.rounds, self.remaining)
        return int(min(round_budget, self.hard))

    def spend(self, cost: int) -> None:
        self.spent += cost
