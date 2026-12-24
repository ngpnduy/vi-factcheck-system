"""Regression checks for the public evaluation records and prediction example."""

import importlib.util
import json
import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("verify_results", ROOT / "scripts/verify_results.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def test_paper_results():
    scores = audit.verify()
    assert len(scores) == 19
    for seed in audit.SEEDS:
        assert scores["phobert", seed, "M2"][0] > scores["phobert", seed, "A2"][0]
        assert scores["phobert", seed, "A1"][2] == scores["phobert", seed, "M1"][2]


def test_missing_record_is_detected(tmp_path):
    copy = shutil.copytree(audit.ROOT, tmp_path / "artifacts")
    (copy / "mbert/seed-42/m2.json").unlink()
    with pytest.raises(ValueError, match="m2.json"):
        audit.verify(copy)


def test_example_sentences_match_input_offsets():
    example = ROOT / "examples"
    context = json.loads((example / "claim.json").read_text(encoding="utf-8"))["context"]
    prediction = json.loads((example / "prediction.json").read_text(encoding="utf-8"))
    selected = prediction["selected_sentences"]
    assert len(selected) == 5
    assert sum(s["weight"] for s in selected) == pytest.approx(1)
    for sentence in selected:
        assert context[sentence["start"] : sentence["end"]] == sentence["text"]
    probabilities = prediction["probabilities"]
    assert sum(probabilities.values()) == pytest.approx(1)
    assert max(probabilities, key=probabilities.get) == prediction["label"]
