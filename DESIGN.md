# Design notes

## 1. What the program remembers, and what it recomputes

| Information | Saved in the checkpoint, or recomputed? | Why |
|---|---|---|
| Q table (11 × 11, `-inf` on orders that do not fit) | Saved | It is what was learned. |
| Visit count of every (stock, order) pair | Saved | The step size of the next update depends on it (`alpha / (1 + n / half_life)`). Without it the step sizes would restart and the table would differ. |
| Current stock (the state the agent is in) | Saved | The next day starts from it. |
| Shop state: stock, day inside the 100-day episode, demand generator state (`env.get_state()`) | Saved | The next demand draw and the end of the episode depend on it. |
| Agent's random generator state (PCG64) | Saved | The next exploration draw depends on it. |
| Total days trained | Saved | `evaluate` reports it. |
| fee, seed, alpha, half-life, epsilon | Saved | To rebuild the shop and to check that a resume uses the same settings. |
| Format name, version, SHA-256 of the data | Saved | To refuse files that are not ours, of another version, or damaged. |
| Legal-order mask, shop parameters | Recomputed | They follow from the fee alone. |
| Greedy policy, its score | Recomputed in `evaluate` | They follow from Q in milliseconds. |
| Optimum (value iteration with my `bellman_backup`) | Recomputed in `evaluate` | It depends only on the fee and takes well under a second. |

**Why not save only fee, seed and days and replay?** The program is deterministic, so replaying
would give the same table. But then the program would not really remember: the cost of a resume
would grow with every session. On my machine 50 000 days took 0.80 s, while resuming from that
checkpoint for 1 more day took 0.09 s; replay would cost the full 0.80 s again, and more after
every session. Replay also breaks easily: any change in numpy's random stream, in my three
functions, or in the shop code would silently give a different table for the "same" checkpoint.
A saved table does not depend on that. Last, the task asks that resuming must not replay; a test
(`test_resume_does_not_replay_old_days`) counts the shop steps after a resume.

## 2. Tools and storage

- **Checkpoint format** — JSON, with a SHA-256 of the data and a format version. Alternative:
  `numpy.savez` (`.npz`). JSON won because the shop and the generator states are nested dicts
  with big integers that JSON stores directly, Python writes floats with `repr` so they read
  back to the same bits (tested by the bit-for-bit resume tests), and a person can open the
  file. The file is written to a temporary file and renamed, so a crash never leaves half a file.
- **Command line library** — `argparse` (standard library). Alternative: `click`. argparse needs
  no extra dependency, gives sub-commands, and its `type=` functions do the range checks. I
  changed its `error` so a bad argument gives one short line.
- **Test tool** — `pytest`. Alternative: `unittest`. pytest has `tmp_path` for temporary
  checkpoint files, `parametrize` for many split points and bad arguments, and `monkeypatch`
  for counting shop steps.
- **Dependency pinning** — `requirements.txt` with exact `==` versions of numpy and pytest and
  of pytest's own dependencies, so the whole tree is fixed. Alternative: `uv` with `uv.lock`. pip
  comes with every Python, so the stranger needs nothing extra. numpy 2.3.5 has wheels for
  Python 3.12.
- **CI** — GitHub Actions, Python 3.12 on Ubuntu and macOS, on every push and pull request.
  Alternative: GitLab CI. The repository is on GitHub, so Actions needs no extra account. macOS is
  included because the instructor's reference run was on a Mac. The workflow runs the tests and
  then the README commands (train, resume, evaluate, compare) as a smoke test.

## 3. Failure behaviour

| Failure | What the program does | Which test covers it |
|---|---|---|
| Checkpoint file missing | "checkpoint … does not exist", exit 1, no `--out` | `test_missing_checkpoint` |
| Checkpoint truncated / not JSON | "checkpoint … is damaged (not valid JSON)", exit 1 | `test_truncated_checkpoint`, `test_not_json_at_all` |
| Checkpoint edited (checksum wrong) | "… is damaged (checksum does not match)", exit 1 | `test_edited_checkpoint_fails_checksum` |
| Unknown format version | "has format version 99; this program reads version 1", exit 1 | `test_unknown_version` |
| Argument missing, not a number or out of range | one-line argparse message, exit 2 | `test_bad_arguments`, `test_compare_needs_two_seeds` |
| Resume with fee, seed, alpha, half-life or epsilon different from the file | "--seed 1 does not match the checkpoint (0)", exit 2, no `--out` | `test_resume_with_mismatched_settings` |
| Failed resume with `--out` equal to `--resume` | file left unchanged | `test_failed_resume_leaves_checkpoint_untouched` |
| Folder of `--out` does not exist | "cannot write …: folder … does not exist", exit 1 | checked by hand |

**Not handled:** two programs writing the same checkpoint at the same time. Each write is atomic,
so the file is never broken, but the last writer wins and the other session's days are lost
without a message. Handling it would need a lock file (or a "days_trained" compare-and-swap:
refuse to write if the file on disk changed since it was read).

## 4. AI-use declaration

I used **Claude (Anthropic, Claude Opus 5.5)** as an AI assistant for learning
and development in this lab. Its purpose was to draft code and documentation, explain technical
concepts, and help me understand how the different parts of the project work.

- **My own work:** the three functions in `shoplearn/learners.py` are from my Lab 07 notebook
  (`lab07_three_routes.ipynb`) and pass the instructor's `check_bellman_backup` and
  `check_q_learning` checks. I created the repository, added the components one at a time with
  individual commits, ran the tests (42 passed) and the README commands on my own computer,
  updated the README with the results my computer produced, and verified that CI passed on GitHub.
- **AI-drafted:** Claude drafted `shoplearn/trainer.py`, `shoplearn/checkpoint.py`,
  `shoplearn/cli.py`, `shoplearn/__main__.py`, the tests in `tests/`, the CI workflow,
  `requirements.txt`, and the first versions of `README.md` and this `DESIGN.md`.
- **Learning and explanations:** Claude explained Truncation vs termination, checkpoint verification, tests, what a checkpoint must save
  for a bit-identical resume (Q-table, visit counts, current stock and both random generators)
  and why replaying the days is worse; how the checksum catches cut-off or edited files; pinned dependencies; how CI runs on
  GitHub. 
- **Instructor material:** `lab08_core.py` is the instructor's file and was not changed. All
  numbers in the README and in this document were produced by running the program on my own
  computer.

I reviewed, tested the submitted work myself, and I take full responsibility for it,
including being able to explain how it works and why it is built this way.