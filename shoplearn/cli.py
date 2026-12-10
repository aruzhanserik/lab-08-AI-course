"""The command line: ``python -m shoplearn train | evaluate | compare``.

Every expected failure (bad argument, unusable checkpoint, settings that do not match) ends
with a one-line message on standard error and a non-zero exit code, never a traceback, and
``--out`` is only written after training has finished.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Sequence

import lab08_core as core
from shoplearn import checkpoint
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update
from shoplearn.trainer import GAMMA, Trainer, make_params, q_sha256

DEFAULT_ALPHA = 0.5
DEFAULT_HALF_LIFE = 50.0
DEFAULT_EPSILON = 0.2


class UsageError(Exception):
    """A problem with what the user asked for (exit code 2)."""


# --- argument types: each one rejects values outside the allowed range --------------------

def _int_at_least(low: int):
    def parse(text: str) -> int:
        try:
            value = int(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"{text!r} is not an integer") from None
        if value < low:
            raise argparse.ArgumentTypeError(f"must be an integer >= {low}, got {value}")
        return value
    return parse


def _float(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number") from None
    if math.isnan(value):
        raise argparse.ArgumentTypeError("nan is not allowed")
    return value


def alpha_type(text: str) -> float:
    value = _float(text)
    if not 0.0 < value <= 1.0:
        raise argparse.ArgumentTypeError(f"must be in (0, 1], got {text}")
    return value


def half_life_type(text: str) -> float:
    value = _float(text)
    if not value > 0.0:
        raise argparse.ArgumentTypeError(f"must be > 0 (or inf), got {text}")
    return value


def epsilon_type(text: str) -> float:
    value = _float(text)
    if not 0.0 <= value <= 1.0:
        raise argparse.ArgumentTypeError(f"must be in [0, 1], got {text}")
    return value


class _Parser(argparse.ArgumentParser):
    """argparse, but errors are one short line (no usage block)."""

    def error(self, message: str) -> None:  # type: ignore[override]
        self.exit(2, f"{self.prog}: error: {message}\n")


def build_parser() -> argparse.ArgumentParser:
    parser = _Parser(prog="shoplearn",
                     description="Q-learning shop manager that remembers what it learned.")
    sub = parser.add_subparsers(dest="command", required=True, parser_class=_Parser)

    train = sub.add_parser("train", help="train (or continue training) and save a checkpoint")
    train.add_argument("--fee", type=_int_at_least(0), required=True,
                       help="delivery fee (order_fixed_cost), integer >= 0")
    train.add_argument("--days", type=_int_at_least(1), required=True,
                       help="days to train in this run, integer >= 1")
    train.add_argument("--seed", type=_int_at_least(0), required=True,
                       help="seed of the run, integer >= 0")
    train.add_argument("--out", required=True, help="checkpoint file to write")
    train.add_argument("--resume", help="checkpoint file to continue from")
    train.add_argument("--alpha", type=alpha_type, help="first step size, default 0.5")
    train.add_argument("--half-life", type=half_life_type, dest="half_life",
                       help="step-size half-life in visits, default 50, 'inf' allowed")
    train.add_argument("--epsilon", type=epsilon_type, help="exploration, default 0.2")

    evaluate = sub.add_parser("evaluate", help="score the greedy policy of a checkpoint")
    evaluate.add_argument("file", help="checkpoint file")

    compare = sub.add_parser("compare", help="run the three routes of Lab 07")
    compare.add_argument("--fee", type=_int_at_least(0), required=True)
    compare.add_argument("--days", type=_int_at_least(1), required=True,
                         help="days of experience for Q-learning")
    compare.add_argument("--n-seeds", type=_int_at_least(2), required=True, dest="n_seeds",
                         help="number of seeds 0..K-1, K >= 2")
    return parser


# --- commands --------------------------------------------------------------------------------

def _check_same(name: str, given: float | int | None, saved: float | int) -> None:
    if given is not None and given != saved:
        raise UsageError(f"--{name.replace('_', '-')} {given} does not match the checkpoint "
                         f"({saved})")


def cmd_train(args: argparse.Namespace) -> dict:
    if args.resume is not None:
        data = checkpoint.load(args.resume)
        try:
            trainer = Trainer.from_dict(data)
        except (KeyError, TypeError, ValueError) as exc:
            raise checkpoint.CheckpointError(
                f"checkpoint {args.resume} is damaged ({exc})") from exc
        _check_same("fee", args.fee, trainer.fee)
        _check_same("seed", args.seed, trainer.seed)
        _check_same("alpha", args.alpha, trainer.alpha)
        _check_same("half_life", args.half_life, trainer.half_life)
        _check_same("epsilon", args.epsilon, trainer.epsilon)
    else:
        trainer = Trainer(
            args.fee, args.seed,
            DEFAULT_ALPHA if args.alpha is None else args.alpha,
            DEFAULT_HALF_LIFE if args.half_life is None else args.half_life,
            DEFAULT_EPSILON if args.epsilon is None else args.epsilon)
    trainer.train(args.days)
    checkpoint.save(args.out, trainer.to_dict())
    print(f"trained {args.days} days (total {trainer.days_trained}); saved {args.out}",
          file=sys.stderr)
    return {}


def cmd_evaluate(args: argparse.Namespace) -> dict:
    data = checkpoint.load(args.file)
    try:
        trainer = Trainer.from_dict(data)
    except (KeyError, TypeError, ValueError) as exc:
        raise checkpoint.CheckpointError(f"checkpoint {args.file} is damaged ({exc})") from exc
    policy = core.greedy_policy(trainer.q, trainer.mask)
    score = core.score_policy(trainer.params, policy, GAMMA)
    optimum = core.run_value_iteration(trainer.params, GAMMA, bellman_backup).score
    return {
        "days_trained": trainer.days_trained,
        "fee": trainer.fee,
        "seed": trainer.seed,
        "alpha": trainer.alpha,
        # strict JSON has no Infinity, so a constant step size is written as the string "inf"
        "half_life": trainer.half_life if math.isfinite(trainer.half_life) else "inf",
        "epsilon": trainer.epsilon,
        "score": score,
        "optimum": optimum,
        "regret": optimum - score,
        "policy": [int(a) for a in policy.probs.argmax(axis=1)],
        "rule": core.describe_policy(policy),
        "q_sha256": q_sha256(trainer.q),
    }


def cmd_compare(args: argparse.Namespace) -> dict:
    result = core.compare_strategies(
        make_params(args.fee), GAMMA, backup=bellman_backup, choose_action=epsilon_greedy,
        update=q_update, q_steps=args.days, seeds=tuple(range(args.n_seeds)))
    routes = []
    for row in result.rows():
        row = dict(row)
        row.pop("seconds_per_run")  # wall-clock time would make the output differ run to run
        routes.append(row)
    return {"fee": args.fee, "days": args.days, "n_seeds": args.n_seeds,
            "optimum": result.optimum, "routes": routes}


COMMANDS = {"train": cmd_train, "evaluate": cmd_evaluate, "compare": cmd_compare}


def main(argv: Sequence[str] | None = None) -> int:
    """Run the program; returns the exit code."""
    args = build_parser().parse_args(argv)
    try:
        output = COMMANDS[args.command](args)
    except UsageError as exc:
        print(f"shoplearn: error: {exc}", file=sys.stderr)
        return 2
    except checkpoint.CheckpointError as exc:
        print(f"shoplearn: error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("shoplearn: interrupted, nothing written", file=sys.stderr)
        return 130
    except Exception as exc:  # last line of defence: never show a traceback
        print(f"shoplearn: error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    if output:
        json.dump(output, sys.stdout, allow_nan=False)
        sys.stdout.write("\n")
    return 0
