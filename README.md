# shoplearn — a Q-learning shop manager that remembers

Lab 08, CSS-4007 Artificial Intelligence, Narxoz University. Author: Zhanserik Aruzhan.

A small shop orders stock every morning. `shoplearn` learns a good ordering rule with Q-learning,
saves what it learned to a checkpoint file, and can continue in a later session exactly where it
stopped. Training 1000 days and then 2000 more gives the same table, bit for bit, as training
3000 days at once, and the earlier days are not replayed.

The shop, value iteration and the comparison harness come from `lab08_core.py` (supplied by the
course, not changed). My code is in `shoplearn/`.

## Install (from a fresh clone)

You need **Python 3.12** and git.

```bash
git clone https://github.com/aruzhanserik/lab-08-AI-course.git
cd lab-08-AI-course
python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`requirements.txt` pins exact versions (`numpy==2.3.5`, `pytest==8.4.2` and pytest's dependencies). No install of the
package itself is needed: run every command from the repository root.

## Run the tests

```bash
python -m pytest
```

The same tests run on GitHub Actions on every push (`.github/workflows/tests.yml`).

## Train, continue, evaluate

```bash
mkdir -p runs
# session 1: 1000 days
python -m shoplearn train --fee 200 --days 1000 --seed 0 --out runs/shop.json
# session 2: 2000 more days, continuing from the file
python -m shoplearn train --fee 200 --days 2000 --seed 0 --resume runs/shop.json --out runs/shop.json
# how good is the learned policy?
python -m shoplearn evaluate runs/shop.json
```

`evaluate` prints one JSON object. On my machine the run above printed:

```json
{"days_trained": 3000, "fee": 200, "seed": 0, "alpha": 0.5, "half_life": 50.0, "epsilon": 0.2,
 "score": 5432.083278649931, "optimum": 6065.478214693594, "regret": 633.3949360436627,
 "policy": [5, 6, 0, 0, 3, 0, 0, 0, 0, 0, 0], "rule": "irregular",
 "q_sha256": "4f2ac755e264f344c307850fb76e1e3117f0dba68d107bd7dea6d772be812180"}
```

Training 3000 days in one session (`--days 3000` without `--resume`) prints the same `q_sha256`.

With 50 000 days the policy becomes "order up to 5 when stock <= 1" and the regret falls to
58.9 tenge.

## Compare the three routes of Lab 07

```bash
python -m shoplearn compare --fee 200 --days 3000 --n-seeds 3
```

prints one JSON object with the optimum and one entry per route (order-up-to sweep, value
iteration, Q-learning): runs, mean score, score SD, min, max, mean regret, samples and backups.

## Command reference

```
python -m shoplearn train --fee F --days N --seed S --out FILE [--resume FILE]
                          [--alpha A] [--half-life H] [--epsilon E]
python -m shoplearn evaluate FILE
python -m shoplearn compare --fee F --days N --n-seeds K
```

| argument | meaning | allowed | default |
|---|---|---|---|
| `--fee` | delivery fee | integer ≥ 0 | required |
| `--days` | days to train in this run | integer ≥ 1 | required |
| `--seed` | seed of the run | integer ≥ 0 | required |
| `--alpha` | first step size | (0, 1] | 0.5 |
| `--half-life` | step-size half-life in visits | > 0, or `inf` | 50 |
| `--epsilon` | exploration | [0, 1] | 0.2 |
| `--n-seeds` | seeds 0 … K−1 for `compare` | integer ≥ 2 | required |

With `--resume`, `--fee` and `--seed` must still be given and must match the file; `--alpha`,
`--half-life` and `--epsilon` may be left out (the saved values are used) and must match if
given. γ = 0.95 everywhere.

## When something is wrong

A missing, truncated, edited or wrong-version checkpoint, a bad argument, or settings that do
not match the checkpoint give a one-line message on standard error and a non-zero exit code
(1 for checkpoint problems, 2 for argument problems). There is no traceback, and `--out` is not
written. Example:

```
$ python -m shoplearn train --fee 200 --days 5 --seed 1 --resume runs/shop.json --out runs/x.json
shoplearn: error: --seed 1 does not match the checkpoint (0)
```

## Layout

```
lab08_core.py           the shop and harness (supplied, unchanged)
shoplearn/learners.py   my three Lab 07 functions
shoplearn/trainer.py    Q-learning that can stop and continue
shoplearn/checkpoint.py reading and writing checkpoint files
shoplearn/cli.py        the command line
tests/                  pytest tests
DESIGN.md               design notes and AI-use declaration
```
