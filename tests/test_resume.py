"""The part that remembers: a resumed run must equal one long run, bit for bit."""

import numpy as np
import pytest

import lab08_core as core
from shoplearn import checkpoint
from shoplearn.learners import epsilon_greedy, q_update
from shoplearn.trainer import GAMMA, Trainer


def reference_q(fee, seed, days, **kwargs):
    """The table ``run_q_learning`` builds (it does not return it, so catch it in ``update``)."""
    seen = {}

    def update(q, *args):
        seen["q"] = q
        q_update(q, *args)

    core.run_q_learning(core.ShopParams(order_fixed_cost=fee), GAMMA, days, seed,
                        epsilon_greedy, update, **kwargs)
    return seen["q"]


@pytest.mark.parametrize("fee,seed,days", [(0, 0, 250), (200, 3, 1234), (500, 11, 1000)])
def test_one_run_matches_run_q_learning(fee, seed, days):
    trainer = Trainer(fee, seed)
    trainer.train(days)
    assert np.array_equal(trainer.q, reference_q(fee, seed, days))


def test_settings_are_passed_through():
    trainer = Trainer(100, 2, alpha=0.3, half_life=float("inf"), epsilon=0.5)
    trainer.train(400)
    expected = reference_q(100, 2, 400, alpha=0.3, alpha_half_life=float("inf"), epsilon=0.5)
    assert np.array_equal(trainer.q, expected)


# Split points include the end of a 100-day episode (100, 200) and the days around it.
@pytest.mark.parametrize("a,b", [(1, 1), (99, 1), (100, 1), (100, 100), (101, 399), (37, 963)])
def test_resume_through_file_equals_one_run(tmp_path, a, b):
    path = tmp_path / "ckpt.json"
    first = Trainer(200, 5)
    first.train(a)
    checkpoint.save(path, first.to_dict())

    resumed = Trainer.from_dict(checkpoint.load(path))
    resumed.train(b)

    once = Trainer(200, 5)
    once.train(a + b)
    assert resumed.days_trained == a + b
    assert np.array_equal(resumed.q, once.q)
    assert np.array_equal(resumed.visits, once.visits)
    assert resumed.state == once.state


def test_three_sessions_equal_one(tmp_path):
    path = tmp_path / "ckpt.json"
    trainer = Trainer(150, 9)
    for days in (70, 230, 500):
        trainer.train(days)
        checkpoint.save(path, trainer.to_dict())
        trainer = Trainer.from_dict(checkpoint.load(path))
    once = Trainer(150, 9)
    once.train(800)
    assert np.array_equal(trainer.q, once.q)


def test_resume_does_not_replay_old_days(tmp_path, monkeypatch):
    path = tmp_path / "ckpt.json"
    first = Trainer(200, 1)
    first.train(500)
    checkpoint.save(path, first.to_dict())

    steps = {"n": 0}
    original = core.InventoryEnv.step

    def counting_step(self, action):
        steps["n"] += 1
        return original(self, action)

    monkeypatch.setattr(core.InventoryEnv, "step", counting_step)
    resumed = Trainer.from_dict(checkpoint.load(path))
    resumed.train(10)
    assert steps["n"] == 10
