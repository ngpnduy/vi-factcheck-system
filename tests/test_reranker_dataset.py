"""Ranking supervision, artifact integrity, and train/inference batch contracts."""

import copy
import json

import pytest
import torch
from transformers import BertTokenizer

from factcheck.data.prepare_m0 import prepare_dataset
from factcheck.data.vifactcheck import _sha256, _write_jsonl
from factcheck.training.m0_runtime import read_rows
from factcheck.training.reranker_dataset import (
    RerankerCollator,
    RerankerDataset,
    build_ranking_target,
    prepare_ranking,
)


def example(claim_id="a", *, count=3, label="REFUTED", status="aligned", gold=(1,)):
    row = {
        "id": claim_id, "claim": "alpha", "context_id": "ctx_a", "sentence_count": count,
        "candidates": [
            {"sentence_id": f"ctx_a:s{i:04d}", "index": i, "text": "alpha beta",
             "start": i * 12, "end": i * 12 + 10, "score": float(count - i)}
            for i in range(min(count, 20))
        ],
    }
    target = {
        "id": claim_id, "label": label, "alignment_status": status,
        "gold_sentence_ids": [f"ctx_a:s{i:04d}" for i in gold], "alignments": [],
    }
    return row, target


@pytest.mark.parametrize("label", ["SUPPORTED", "REFUTED"])
def test_positive_evidence_is_independent_of_verdict(label):
    row, gold = example(label=label)
    original = copy.deepcopy(row)
    target = build_ranking_target(row, gold)
    assert target["positive_mask"] == [False, True, False]
    assert target["negative_mask"] == [True, False, True]
    assert target["rank_loss_eligible"] is True
    assert target["skip_reason"] is None
    assert row == original


@pytest.mark.parametrize("options,reason", [
    ({"label": "NOT_ENOUGH_INFO", "status": "not_applicable", "gold": ()}, "nei"),
    ({"status": "partial"}, "alignment_partial"),
    ({"status": "ambiguous"}, "alignment_ambiguous"),
    ({"status": "unmatched", "gold": ()}, "alignment_unmatched"),
    ({"gold": ()}, "empty_gold"),
    ({"count": 21, "gold": (20,)}, "no_positive"),
    ({"count": 1, "gold": (0,)}, "no_negative"),
])
def test_ineligible_claims_are_retained(options, reason):
    row, gold = example(**options)
    target = build_ranking_target(row, gold)
    assert target["rank_loss_eligible"] is False
    assert target["skip_reason"] == reason
    assert len(RerankerDataset([row], [target])) == 1
    if reason not in {"no_positive", "no_negative"}:
        assert not any(target["positive_mask"] + target["negative_mask"])
    with pytest.raises(ValueError, match="empty"):
        RerankerDataset([row], [target], eligible_only=True)


@pytest.mark.parametrize("field,value", [
    ("label", "NEI"), ("alignment_status", "typo"),
    ("gold_sentence_ids", ["ctx_other:s0001"]),
    ("gold_sentence_ids", ["ctx_a:s9999"]),
    ("gold_sentence_ids", ["ctx_a:s0001", "ctx_a:s0001"]),
])
def test_invalid_gold_is_rejected(field, value):
    row, gold = example()
    gold[field] = value
    with pytest.raises(ValueError):
        build_ranking_target(row, gold)


def test_candidate_id_index_and_duplicate_validation():
    row, gold = example()
    row["candidates"][0]["sentence_id"] = "ctx_a:s0002"
    with pytest.raises(ValueError):
        build_ranking_target(row, gold)
    row, _ = example()
    with pytest.raises(ValueError, match="duplicate input"):
        RerankerDataset([row, row])


@pytest.mark.parametrize("mutation", ["order", "short", "integer", "overlap", "eligible", "reason"])
def test_corrupt_ranking_targets_are_rejected(mutation):
    row, gold = example()
    target = build_ranking_target(row, gold)
    if mutation == "order":
        target["candidate_ids"].reverse()
    elif mutation == "short":
        target["positive_mask"].pop()
    elif mutation == "integer":
        target["positive_mask"][0] = 0
    elif mutation == "overlap":
        target["negative_mask"][1] = True
    elif mutation == "eligible":
        target["rank_loss_eligible"] = False
    else:
        target["skip_reason"] = "nei"
    with pytest.raises(ValueError):
        RerankerDataset([row], [target])


def test_join_by_id_and_validate_before_filtering():
    a, ga = example("a")
    b, gb = example("b", label="NOT_ENOUGH_INFO", status="not_applicable", gold=())
    ta, tb = build_ranking_target(a, ga), build_ranking_target(b, gb)
    data = RerankerDataset([a, b], [tb, ta])
    assert [data[i]["id"] for i in range(len(data))] == ["a", "b"]
    assert len(RerankerDataset([a, b], [tb, ta], eligible_only=True)) == 1
    for targets in ([ta], [ta, ta], [ta, {**tb, "id": "c"}]):
        with pytest.raises(ValueError):
            RerankerDataset([a, b], targets, eligible_only=True)
    with pytest.raises(ValueError, match="requires ranking targets"):
        RerankerDataset([a], eligible_only=True)
    with pytest.raises(ValueError, match="top_k=20"):
        RerankerDataset([a], top_k=5)


@pytest.fixture
def collator(tmp_path):
    vocab = tmp_path / "vocab.txt"
    vocab.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nalpha\nbeta\n")
    tokenizer = BertTokenizer(vocab_file=str(vocab))
    return RerankerCollator(tokenizer, lambda text: text)


def test_collator_masks_metadata_and_inference(collator):
    a, ga = example("a")
    b, gb = example("b", count=1, gold=(0,))
    # Force both claim and evidence truncation to exercise reused M0 statistics.
    a["claim"] = "alpha " * 120
    a["candidates"][0]["text"] = "beta " * 300
    data = RerankerDataset([a, b], [build_ranking_target(a, ga), build_ranking_target(b, gb)])
    batch = collator([data[0], data[1]])
    assert batch["input_ids"].shape == (4, 256)
    assert batch["bag_index"].tolist() == [0, 0, 0, 1]
    assert batch["positive_mask"].tolist() == [False, True, False, True]
    assert batch["rank_loss_eligible"].tolist() == [True, False]
    assert batch["positive_mask"].dtype == torch.bool
    assert batch["sentence_ids"] == [
        [c["sentence_id"] for c in row["candidates"]] for row in [a, b]
    ]
    assert batch["truncation"] == {"claims": 1, "evidence": 1, "pairs": 3}
    inference = collator([RerankerDataset([a])[0]])
    assert "positive_mask" not in inference
    assert "negative_mask" not in inference
    assert "rank_loss_eligible" not in inference
    assert "labels" not in batch
    with pytest.raises(ValueError, match="mixes"):
        collator([data[0], b])
    partial = dict(data[0])
    del partial["negative_mask"]
    with pytest.raises(ValueError, match="incomplete"):
        collator([partial])


def test_prepare_validates_manifest_and_writes_json_audit(tmp_path):
    source = tmp_path / "processed"
    _write_jsonl(source / "train.jsonl", [
        {"id": "a", "dataset": "vifactcheck", "split": "train", "claim": "Alpha.",
         "context": "Alpha. Beta.", "label": "REFUTED",
         "evidence": [{"evidence_id": "e1", "text": "Alpha."}]},
        {"id": "b", "dataset": "vifactcheck", "split": "train", "claim": "Gamma.",
         "context": "Gamma. Delta.", "label": "NOT_ENOUGH_INFO", "evidence": []},
    ])
    prepared, output = tmp_path / "prepared", tmp_path / "ranking"
    prepare_dataset(source, prepared, splits=("train",))
    inputs, targets = prepared / "train.inputs.jsonl", prepared / "train.targets.jsonl"
    audit = prepare_ranking(inputs, targets, output)
    assert audit["total_claims"] == 2
    assert audit["eligible"] == 1
    assert audit["skip_reasons"] == {"nei": 1}
    assert json.loads((output / "train.ranking.audit.json").read_text()) == audit
    manifest = json.loads((output / "train.ranking.manifest.json").read_text())
    for name, entry in manifest["outputs"].items():
        assert _sha256(output / name) == entry["sha256"]
    ranking = read_rows(output / "train.ranking.targets.jsonl")
    assert len(RerankerDataset(read_rows(inputs), ranking)) == 2
    with pytest.raises(ValueError, match="separate"):
        prepare_ranking(inputs, targets, prepared)
    with targets.open("a") as handle:
        handle.write("\n")
    with pytest.raises(ValueError, match="checksum"):
        prepare_ranking(inputs, targets, tmp_path / "bad-output")
    assert not (tmp_path / "bad-output").exists()
