"""Q-learning that can stop and continue.

``Trainer`` runs exactly the loop of ``lab08_core.run_q_learning`` (same seeds, same step-size
schedule, same reset at the end of a 100-day episode), but keeps everything the loop needs in
its attributes, so it can be written to a checkpoint and restored later. Training A days, saving,
loading and training B more days gives the same table, bit for bit, as training A + B at once.
"""

from __future__ import annotations

from typing import Any

import numpy as np

import lab08_core as core
from shoplearn.learners import epsilon_greedy, q_update

GAMMA = 0.95


def make_params(fee: int) -> core.ShopParams:
    """The shop of the lab with delivery fee ``fee`` (everything else at its default)."""
    return core.ShopParams(order_fixed_cost=fee)


class Trainer:
    """The state of one Q-learning run: the table, the visit counts, the shop and the agent's
    random generator, plus the settings that must stay the same across sessions."""

    def __init__(self, fee: int, seed: int, alpha: float = 0.5, half_life: float = 50.0,
                 epsilon: float = 0.2) -> None:
        """Start a fresh run, set up exactly as ``run_q_learning`` sets it up."""
        self.fee, self.seed = fee, seed
        self.alpha, self.half_life, self.epsilon = alpha, half_life, epsilon
        self.params = make_params(fee)
        self.mask = core.legal_mask(self.params)
        env_seed, agent_seed = np.random.SeedSequence(seed).spawn(2)
        self.agent_rng = np.random.default_rng(agent_seed)
        self.env = core.InventoryEnv(self.params)
        self.q = np.zeros(self.mask.shape)
        self.q[~self.mask] = -np.inf
        self.visits = np.zeros(self.mask.shape)
        self.state, _ = self.env.reset(seed=env_seed)
        self.days_trained = 0

    def train(self, days: int) -> None:
        """Live ``days`` more days in the shop (the body of ``run_q_learning``'s loop)."""
        for _ in range(days):
            action = int(epsilon_greedy(self.q, self.state, self.epsilon, self.mask,
                                        self.agent_rng))
            next_state, reward, terminated, truncated, _ = self.env.step(action)
            step = self.alpha / (1.0 + self.visits[self.state, action] / self.half_life)
            self.visits[self.state, action] += 1
            q_update(self.q, self.state, action, reward, next_state, step, GAMMA, self.mask)
            self.state = next_state
            if terminated or truncated:
                self.state, _ = self.env.reset()  # keeps the demand stream going
            self.days_trained += 1

    def to_dict(self) -> dict[str, Any]:
        """Everything needed to continue, as plain JSON values."""
        return {
            "fee": self.fee,
            "seed": self.seed,
            "alpha": self.alpha,
            "half_life": self.half_life,
            "epsilon": self.epsilon,
            "days_trained": self.days_trained,
            "state": int(self.state),
            "q": self.q.tolist(),
            "visits": self.visits.tolist(),
            "env": self.env.get_state(),
            "agent_rng": self.agent_rng.bit_generator.state,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Trainer:
        """Rebuild a trainer from ``to_dict``; raises ``ValueError`` if the data do not fit."""
        trainer = cls(int(data["fee"]), int(data["seed"]), float(data["alpha"]),
                      float(data["half_life"]), float(data["epsilon"]))
        q = np.array(data["q"], dtype=float)
        visits = np.array(data["visits"], dtype=float)
        if q.shape != trainer.mask.shape or visits.shape != trainer.mask.shape:
            raise ValueError("table has the wrong shape")
        if not np.all(np.isneginf(q[~trainer.mask])) or not np.isfinite(q[trainer.mask]).all():
            raise ValueError("table holds impossible values")
        if (visits < 0).any():
            raise ValueError("visit counts are negative")
        state = int(data["state"])
        if not 0 <= state <= trainer.params.capacity:
            raise ValueError("current stock is out of range")
        days = int(data["days_trained"])
        if days < 0:
            raise ValueError("days_trained is negative")
        trainer.env.set_state(data["env"])
        rng = np.random.default_rng(0)
        rng.bit_generator.state = data["agent_rng"]
        trainer.q, trainer.visits, trainer.state = q, visits, state
        trainer.agent_rng, trainer.days_trained = rng, days
        return trainer


def q_sha256(q: np.ndarray) -> str:
    """The fingerprint of a table that ``evaluate`` prints."""
    import hashlib

    return hashlib.sha256(np.ascontiguousarray(q, dtype="<f8").tobytes()).hexdigest()
