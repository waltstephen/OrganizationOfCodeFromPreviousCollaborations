"""MCTS-driven Dynamic Attention Policy (DAP).

State  s : an attention matrix A = softmax(L + b), represented by its additive pre-softmax bias b
           (b = 0 is the root A_initial).
Action a : A' = Normalize(op(A, Delta, M)) — add +Delta or -Delta to the pre-softmax logits inside
           a binary mask M covering 10% of the T x N token-to-point grid, then re-apply the row-wise
           softmax (enhance / suppress attention inside M).  Masks are positional over the
           (text-token position, Uni3D point-token index) grid, so an action applies to any pair,
           including the held-out pairs used by the external reward.
Reward   : R_total = alpha * R_internal + (1 - alpha) * R_external, where R_internal is the
           relative decrease of the bidirectional InfoNCE loss of the current training batch and
           R_external the change of a weighted Recall@K + mAP retrieval score on a held-out
           validation probe (see train.py `make_reward_fn`).
Search   : UCT selection, one-child expansion, random rollout of depth d, incremental-mean
           backpropagation; after the budget the most-visited root action gives A_optimized.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import torch


class ActionLibrary:
    def __init__(self, n_masks: int, t_max: int, n_points: int, coverage: float, delta: float,
                 device: torch.device, seed: int):
        g = torch.Generator().manual_seed(seed)
        self.masks = (torch.rand(n_masks, t_max, n_points, generator=g) < coverage).float().to(device)
        self.delta = delta
        self.n_actions = 2 * n_masks  # (mask, +Delta) and (mask, -Delta)

    def bias(self, actions: tuple[int, ...] | list[int]) -> torch.Tensor:
        b = torch.zeros_like(self.masks[0])
        for a in actions:
            b += (1.0 if a % 2 == 0 else -1.0) * self.delta * self.masks[a // 2]
        return b


@dataclass
class Node:
    actions: tuple[int, ...]
    untried: list[int]
    parent: "Node | None" = None
    children: dict[int, "Node"] = field(default_factory=dict)
    n: int = 0
    q: float = 0.0  # average reward Q(s, a) of the edge leading to this node


class AttentionMCTS:
    def __init__(self, library: ActionLibrary, budget: int = 100, c: float = 1.5, eps: float = 1e-6,
                 rollout_depth: int = 5, max_depth: int = 5, seed: int = 0):
        self.lib, self.budget, self.c, self.eps = library, budget, c, eps
        self.rollout_depth, self.max_depth = rollout_depth, max_depth
        self.rng = np.random.default_rng(seed)

    def _new_node(self, actions, parent):
        return Node(actions=actions, untried=list(self.rng.permutation(self.lib.n_actions)), parent=parent)

    def _uct(self, parent: Node, child: Node, q_min: float, q_max: float) -> float:
        # UCT.  Q is min-max normalised over the rewards seen in this search (MuZero-style) because
        # the raw reward differences are O(1e-3) and would otherwise be swamped by c = 1.5.
        q = (child.q - q_min) / (q_max - q_min) if q_max > q_min else 0.5
        return q + self.c * math.sqrt(2.0 * math.log(parent.n) / (child.n + self.eps))

    def search(self, reward_fn) -> tuple[int, dict]:
        root = self._new_node((), None)
        q_min, q_max = float("inf"), -float("inf")
        for _ in range(self.budget):
            node = root
            # Selection: descend through fully expanded nodes with the UCT score.
            while not node.untried and node.children and len(node.actions) < self.max_depth:
                node = max(node.children.values(), key=lambda ch: self._uct(node, ch, q_min, q_max))
            # Expansion: add one child for an untried action of a visited, non-terminal leaf.
            if node.n > 0 and node.untried and len(node.actions) < self.max_depth:
                a = int(node.untried.pop())
                child = self._new_node(node.actions + (a,), node)
                node.children[a] = child
                node = child
            # Simulation: random rollout policy for a fixed depth, reward of the final state.
            rollout = tuple(int(x) for x in self.rng.integers(0, self.lib.n_actions, self.rollout_depth))
            r = float(reward_fn(self.lib.bias(node.actions + rollout)))
            q_min, q_max = min(q_min, r), max(q_max, r)
            # Backpropagation: incremental mean.
            while node is not None:
                node.n += 1
                node.q += (r - node.q) / node.n
                node = node.parent
        best = max(root.children.values(), key=lambda ch: ch.n)
        return best.actions[0], {"best_visits": best.n, "best_q": best.q, "root_q": root.q,
                                 "n_root_children": len(root.children)}
