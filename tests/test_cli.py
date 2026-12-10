"""The program as a stranger runs it: ``python -m shoplearn ...`` in a subprocess."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def run(*args):
    return subprocess.run([sys.executable, "-m", "shoplearn", *map(str, args)], cwd=ROOT,
                          capture_output=True, text=True, timeout=300)


def assert_clean_error(result):
    assert result.returncode != 0
    assert "Traceback" not in result.stderr
    assert result.stderr.strip(), "an error must say what is wrong"
    assert len(result.stderr.strip().splitlines()) <= 2


@pytest.fixture
def trained(tmp_path):
    path = tmp_path / "a.json"
    result = run("train", "--fee", 200, "--days", 300, "--seed", 0, "--out", path)
    assert result.returncode == 0, result.stderr
    return path


def test_train_resume_evaluate_same_hash_as_one_run(tmp_path, trained):
    run("train", "--fee", 200, "--days", 500, "--seed", 0, "--resume", trained, "--out", trained)
    once = tmp_path / "once.json"
    run("train", "--fee", 200, "--days", 800, "--seed", 0, "--out", once)
    a = json.loads(run("evaluate", trained).stdout)
    b = json.loads(run("evaluate", once).stdout)
    assert a["days_trained"] == b["days_trained"] == 800
    assert a["q_sha256"] == b["q_sha256"]


def test_evaluate_prints_one_json_object_with_required_keys(trained):
    result = run("evaluate", trained)
    assert result.returncode == 0
    out = json.loads(result.stdout)
    for key in ("days_trained", "fee", "seed", "score", "optimum", "regret", "policy",
                "q_sha256"):
        assert key in out
    assert out["fee"] == 200 and out["seed"] == 0
    assert len(out["policy"]) == 11
    assert out["regret"] == pytest.approx(out["optimum"] - out["score"])
    assert out["regret"] >= -1e-6


def test_same_command_same_table(tmp_path):
    hashes = set()
    for name in ("x.json", "y.json"):
        run("train", "--fee", 50, "--days", 200, "--seed", 4, "--out", tmp_path / name)
        hashes.add(json.loads(run("evaluate", tmp_path / name).stdout)["q_sha256"])
    assert len(hashes) == 1


def test_compare_output(tmp_path):
    result = run("compare", "--fee", 200, "--days", 300, "--n-seeds", 2)
    assert result.returncode == 0, result.stderr
    out = json.loads(result.stdout)
    assert [r["route"] for r in out["routes"]] == ["order-up-to sweep", "value iteration",
                                                   "Q-learning"]
    for route in out["routes"]:
        assert {"route", "runs", "regret_mean", "score_sd"} <= route.keys()


@pytest.mark.parametrize("args", [
    ["train", "--fee", "-1", "--days", "5", "--seed", "0"],
    ["train", "--fee", "1", "--days", "0", "--seed", "0"],
    ["train", "--fee", "1", "--days", "5", "--seed", "-3"],
    ["train", "--fee", "x", "--days", "5", "--seed", "0"],
    ["train", "--fee", "1", "--days", "5", "--seed", "0", "--alpha", "0"],
    ["train", "--fee", "1", "--days", "5", "--seed", "0", "--alpha", "1.5"],
    ["train", "--fee", "1", "--days", "5", "--seed", "0", "--half-life", "0"],
    ["train", "--fee", "1", "--days", "5", "--seed", "0", "--epsilon", "2"],
    ["train", "--days", "5", "--seed", "0"],
])
def test_bad_arguments(tmp_path, args):
    out = tmp_path / "out.json"
    result = run(*args, "--out", out)
    assert_clean_error(result)
    assert not out.exists()


def test_compare_needs_two_seeds():
    assert_clean_error(run("compare", "--fee", 0, "--days", 10, "--n-seeds", 1))


def test_missing_checkpoint(tmp_path):
    assert_clean_error(run("evaluate", tmp_path / "nope.json"))
    out = tmp_path / "out.json"
    assert_clean_error(run("train", "--fee", 200, "--days", 5, "--seed", 0,
                           "--resume", tmp_path / "nope.json", "--out", out))
    assert not out.exists()


def test_truncated_checkpoint(tmp_path, trained):
    bad = tmp_path / "bad.json"
    bad.write_bytes(trained.read_bytes()[:200])
    assert_clean_error(run("evaluate", bad))
    out = tmp_path / "out.json"
    assert_clean_error(run("train", "--fee", 200, "--days", 5, "--seed", 0,
                           "--resume", bad, "--out", out))
    assert not out.exists()


def test_edited_checkpoint_fails_checksum(tmp_path, trained):
    doc = json.loads(trained.read_text())
    doc["data"]["days_trained"] = 1
    bad = tmp_path / "edited.json"
    bad.write_text(json.dumps(doc))
    assert_clean_error(run("evaluate", bad))


def test_unknown_version(tmp_path, trained):
    doc = json.loads(trained.read_text())
    doc["version"] = 99
    bad = tmp_path / "v99.json"
    bad.write_text(json.dumps(doc))
    result = run("evaluate", bad)
    assert_clean_error(result)
    assert "version" in result.stderr


def test_not_json_at_all(tmp_path):
    bad = tmp_path / "garbage.json"
    bad.write_bytes(b"\x00\xffhello")
    assert_clean_error(run("evaluate", bad))


@pytest.mark.parametrize("extra", [
    ["--fee", "100", "--seed", "0"],
    ["--fee", "200", "--seed", "1"],
    ["--fee", "200", "--seed", "0", "--alpha", "0.3"],
    ["--fee", "200", "--seed", "0", "--half-life", "inf"],
    ["--fee", "200", "--seed", "0", "--epsilon", "0.1"],
])
def test_resume_with_mismatched_settings(tmp_path, trained, extra):
    out = tmp_path / "out.json"
    result = run("train", "--days", 5, "--resume", trained, "--out", out, *extra)
    assert_clean_error(result)
    assert "match" in result.stderr
    assert not out.exists()


def test_failed_resume_leaves_checkpoint_untouched(trained):
    before = trained.read_bytes()
    run("train", "--fee", 999, "--days", 5, "--seed", 0, "--resume", trained, "--out", trained)
    assert trained.read_bytes() == before


def test_resume_with_matching_settings_given_is_fine(tmp_path, trained):
    out = tmp_path / "out.json"
    result = run("train", "--fee", 200, "--seed", 0, "--days", 5, "--alpha", 0.5,
                 "--half-life", 50, "--epsilon", 0.2, "--resume", trained, "--out", out)
    assert result.returncode == 0, result.stderr
    assert out.exists()
