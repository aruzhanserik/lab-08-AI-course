"""My three functions from Lab 07: the value-iteration backup and the two halves of Q-learning.

Copied from my Lab 07 notebook (lab07_three_routes.ipynb), unchanged except for type hints.
"""

from __future__ import annotations

import numpy as np


def bellman_backup(p_next: np.ndarray, reward: np.ndarray, mask: np.ndarray,
                   v: np.ndarray, gamma: float) -> np.ndarray:
    """Return q[s, a] = R[s, a] + gamma * sum over s2 of P[a, s, s2] * v[s2]  (shape: states x actions)."""
    # expected profit today + gamma * average value of tomorrow's stock
    q = reward + gamma * (p_next @ v).T
    return q


def epsilon_greedy(q: np.ndarray, state: int, epsilon: float, mask: np.ndarray,
                   rng: np.random.Generator) -> int:
    """With probability epsilon return a uniformly random order that fits, otherwise the best order that fits."""
    legal = np.flatnonzero(mask[state])            # the orders that fit on the shelf
    if rng.random() < epsilon:
        return int(rng.choice(legal))              # explore: a random legal order
    return int(legal[np.argmax(q[state, legal])])  # exploit: the best legal order


def q_update(q: np.ndarray, state: int, action: int, reward: float, next_state: int,
             alpha: float, gamma: float, mask: np.ndarray) -> None:
    """Update q[state, action] in place with one Q-learning step. Return nothing."""
    best_next = np.max(q[next_state, mask[next_state]])   # best Q of tomorrow's stock
    target = reward + gamma * best_next                    # no end state, so always look ahead
    q[state, action] += alpha * (target - q[state, action])
