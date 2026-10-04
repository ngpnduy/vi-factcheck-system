"""Ranking supervision and claim batches over the unchanged M0 top-20 inputs."""

from __future__ import annotations

import re
import tempfile
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

from factcheck.data.vifactcheck import _sha256, _write_jsonl
from factcheck.evaluation.evaluate_m0 import ALIGNMENT_STATUSES, LABELS
from factcheck.training.m0_dataset import INPUT_FIELDS, M0Collator, M0Dataset, _required_text
from factcheck.training.m0_runtime import read_rows, verify_prepared, write_json

SUPERVISION_VERSION = "m1_ranking_v1"
TARGET_FIELDS = {"id", "label", "alignment_status", "gold_sentence_ids", "alignments"}
SUPERVISION_FIELDS = {"positive_mask", "negative_mask", "rank_loss_eligible"}
RANKING_FIELDS = {"id", "candidate_ids", "skip_reason"} | SUPERVISION_FIELDS
UNSUPERVISED_REASONS = {"nei", "empty_gold"} | {
    f"alignment_{status}" for status in ALIGNMENT_STATUSES if status != "aligned"
}


def _sentence_index(sid: str, row: Mapping[str, Any]) -> int:
    """Check the canonical context/index ID, including gold outside the top-20."""
    if not isinstance(sid, str):
        raise ValueError("sentence_id must be a string")
    match = re.fullmatch(re.escape(row["context_id"]) + r":s([0-9]+)", sid)
    if match is None:
        raise ValueError(f"{row['id']}: sentence {sid!r} does not belong to context")
    index = int(match[1])
    if index >= row["sentence_count"] or sid != f"{row['context_id']}:s{index:04d}":
        raise ValueError(f"{row['id']}: invalid sentence index in {sid!r}")
    return index


def _validated_inputs(inputs: Sequence[Mapping[str, Any]]) -> list[dict]:
    # M0Dataset checks fields, duplicates, offsets, scores, and BM25 ordering.
    # Reject excess candidates before it can silently truncate them.
    for row in inputs:
        if isinstance(row.get("candidates"), list) and len(row["candidates"]) > 20:
            raise ValueError("M1 requires at most 20 BM25 candidates")
    rows = M0Dataset(inputs, top_k=20).rows
    for row in rows:
        for candidate in row["candidates"]:
            if _sentence_index(candidate["sentence_id"], row) != candidate["index"]:
                raise ValueError(f"{row['id']}: sentence ID and index disagree")
    return rows


def _index_targets(targets: Sequence[Mapping[str, Any]], input_ids: set[str]) -> dict:
    indexed = {}
    for target in targets:
        tid = _required_text(target.get("id"), "target id")
        if tid in indexed:
            raise ValueError(f"duplicate target ID: {tid}")
        indexed[tid] = target
    if input_ids != set(indexed):
        missing = sorted(input_ids - set(indexed))
        extra = sorted(set(indexed) - input_ids)
        raise ValueError(f"Target ID mismatch: missing={missing}, extra={extra}")
    return indexed


def build_ranking_target(input_row: dict, target_row: dict) -> dict:
    """Build masks for one claim, preserving BM25 order and leaving inputs untouched."""
    row = _validated_inputs([input_row])[0]
    if set(target_row) != TARGET_FIELDS:
        raise ValueError(f"Target fields must be exactly {sorted(TARGET_FIELDS)}")
    if row["id"] != target_row["id"]:
        raise ValueError(f"ID mismatch: input={row['id']}, target={target_row['id']}")
    label, status = target_row["label"], target_row["alignment_status"]
    if not isinstance(label, str) or label not in LABELS:
        raise ValueError(f"Invalid target label: {label!r}")
    if not isinstance(status, str) or status not in ALIGNMENT_STATUSES:
        raise ValueError(f"Invalid alignment status: {status!r}")
    if not isinstance(target_row["alignments"], list):
        raise ValueError("alignments must be a list")
    gold_ids = target_row["gold_sentence_ids"]
    if not isinstance(gold_ids, list):
        raise ValueError("gold_sentence_ids must be a list")
    for sid in gold_ids:
        _sentence_index(sid, row)
    if len(set(gold_ids)) != len(gold_ids):
        raise ValueError("duplicate gold sentence ID")
    gold = set(gold_ids)
    ids = [candidate["sentence_id"] for candidate in row["candidates"]]
    valid_gold = label in {"SUPPORTED", "REFUTED"} and status == "aligned" and bool(gold)
    positive = [valid_gold and sid in gold for sid in ids]
    negative = [valid_gold and sid not in gold for sid in ids]
    if label == "NOT_ENOUGH_INFO":
        reason = "nei"
    elif status != "aligned":
        reason = f"alignment_{status}"
    elif not gold:
        reason = "empty_gold"
    elif not any(positive):
        reason = "no_positive"
    elif not any(negative):
        reason = "no_negative"
    else:
        reason = None
    return {
        "id": row["id"], "candidate_ids": ids,
        "positive_mask": positive, "negative_mask": negative,
        "rank_loss_eligible": any(positive) and any(negative), "skip_reason": reason,
    }


def prepare_ranking(inputs_path: Path, targets_path: Path, output_dir: Path) -> dict:
    """Prepare one canonical M0 split; verify its manifest before publishing outputs."""
    inputs_path, targets_path, output_dir = map(Path, (inputs_path, targets_path, output_dir))
    split = inputs_path.name.removesuffix(".inputs.jsonl")
    if split not in {"train", "validation", "test"}:
        raise ValueError("Expected {train,validation,test}.inputs.jsonl")
    if (targets_path.name != f"{split}.targets.jsonl"
            or targets_path.parent.resolve() != inputs_path.parent.resolve()):
        raise ValueError("Inputs and targets must be the same prepared split and directory")
    if output_dir.resolve() == inputs_path.parent.resolve():
        raise ValueError("Ranking output must be separate from the M0 source directory")
    source_manifest = verify_prepared(inputs_path.parent, (split,))
    inputs = _validated_inputs(read_rows(inputs_path))
    targets = _index_targets(read_rows(targets_path), {row["id"] for row in inputs})
    ranking_targets = []
    counts, reasons, labels, statuses = Counter(), Counter(), Counter(), Counter()
    for row in inputs:
        target = targets[row["id"]]
        result = build_ranking_target(row, target)
        ranking_targets.append(result)
        labels[target["label"]] += 1
        statuses[target["alignment_status"]] += 1
        if result["rank_loss_eligible"]:
            counts["eligible"] += 1
            counts["positive_pairs_in_eligible"] += sum(result["positive_mask"])
            counts["negative_pairs_in_eligible"] += sum(result["negative_mask"])
        else:
            reasons[result["skip_reason"]] += 1
        if (target["label"] in {"SUPPORTED", "REFUTED"}
                and target["alignment_status"] == "aligned" and target["gold_sentence_ids"]):
            counts["valid_gold"] += 1
            counts["bm25_miss_gold"] += result["skip_reason"] == "no_positive"
    audit = {"split": split, "total_claims": len(inputs), **{
        key: counts[key] for key in ("valid_gold", "eligible", "positive_pairs_in_eligible",
                                    "negative_pairs_in_eligible", "bm25_miss_gold")
    }, "skip_reasons": dict(reasons), "label_counts": dict(labels),
        "alignment_status_counts": dict(statuses)}
    output_dir.mkdir(parents=True, exist_ok=True)
    # Stage complete files and publish the manifest last. Readers must verify hashes.
    with tempfile.TemporaryDirectory(prefix=".ranking-", dir=output_dir) as temporary:
        stage = Path(temporary)
        targets_output = stage / f"{split}.ranking.targets.jsonl"
        audit_output = stage / f"{split}.ranking.audit.json"
        manifest_output = stage / f"{split}.ranking.manifest.json"
        _write_jsonl(targets_output, ranking_targets)
        write_json(audit_output, audit)
        write_json(manifest_output, {
            "supervision_version": SUPERVISION_VERSION, "split": split,
            "source_preparation_version": source_manifest["preparation_version"],
            "sources": {path.name: {"sha256": _sha256(path)} for path in
                        (inputs_path, targets_path, inputs_path.parent / "manifest.json")},
            "outputs": {path.name: {"sha256": _sha256(path)} for path in
                        (targets_output, audit_output)},
        })
        for path in (targets_output, audit_output, manifest_output):
            path.replace(output_dir / path.name)
    return audit


def _validate_masks(target: Mapping[str, Any], count: int) -> None:
    for name in ("positive_mask", "negative_mask"):
        mask = target[name]
        if (not isinstance(mask, list) or len(mask) != count
                or any(type(v) is not bool for v in mask)):
            raise ValueError(f"{name} must contain one bool per candidate")
    pos, neg = target["positive_mask"], target["negative_mask"]
    if any(p and n for p, n in zip(pos, neg, strict=True)):
        raise ValueError("positive and negative masks overlap")
    # Valid supervision partitions all candidates; absent supervision masks none.
    if (any(pos) or any(neg)) and not all(p or n for p, n in zip(pos, neg, strict=True)):
        raise ValueError("supervised masks must cover every candidate")
    eligible = target["rank_loss_eligible"]
    if type(eligible) is not bool or eligible != (any(pos) and any(neg)):
        raise ValueError("rank_loss_eligible disagrees with masks")


def _validate_ranking_target(target: Mapping[str, Any], row: Mapping[str, Any]) -> None:
    if set(target) != RANKING_FIELDS:
        raise ValueError(f"Ranking target fields must be exactly {sorted(RANKING_FIELDS)}")
    ids = [candidate["sentence_id"] for candidate in row["candidates"]]
    if target["candidate_ids"] != ids:
        raise ValueError(f"{row['id']}: candidate_ids must match the BM25 order exactly")
    _validate_masks(target, len(ids))
    reason = target["skip_reason"]
    pos, neg = target["positive_mask"], target["negative_mask"]
    if target["rank_loss_eligible"]:
        valid_reason = reason is None
    elif not any(pos) and not any(neg):
        valid_reason = isinstance(reason, str) and reason in UNSUPERVISED_REASONS
    else:
        valid_reason = reason == ("no_negative" if any(pos) else "no_positive")
    if not valid_reason:
        raise ValueError("skip_reason disagrees with ranking supervision")


class RerankerDataset(Dataset):
    """Join ranking targets by ID; inference uses every claim without gold."""

    def __init__(
        self, inputs: Sequence[Mapping[str, Any]],
        ranking_targets: Sequence[Mapping[str, Any]] | None = None,
        *, eligible_only: bool = False, top_k: int = 20,
    ) -> None:
        if type(top_k) is not int or top_k != 20:
            raise ValueError("M1 reranker requires top_k=20")
        rows = _validated_inputs(inputs)
        if ranking_targets is None:
            if eligible_only:
                raise ValueError("eligible_only requires ranking targets")
            self.rows = rows
            return
        targets = _index_targets(ranking_targets, {row["id"] for row in rows})
        self.rows = []
        for row in rows:
            target = targets[row["id"]]
            _validate_ranking_target(target, row)
            if eligible_only and not target["rank_loss_eligible"]:
                continue
            self.rows.append({
                **row, "positive_mask": list(target["positive_mask"]),
                "negative_mask": list(target["negative_mask"]),
                "rank_loss_eligible": target["rank_loss_eligible"],
                "skip_reason": target["skip_reason"],
            })
        if not self.rows:
            raise ValueError("RerankerDataset is empty after filtering")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.rows[index]


class RerankerCollator:
    """Reuse M0 pair tokenization and flatten supervision in the same pair order."""

    def __init__(
        self, tokenizer: Any, segment: Callable[[str], str], *, max_length: int = 256,
        claim_max_tokens: int = 96, segment_cache_size: int = 10000,
    ) -> None:
        self.pair_collator = M0Collator(
            tokenizer, segment, max_length=max_length, claim_max_tokens=claim_max_tokens,
            segment_cache_size=segment_cache_size,
        )

    def __call__(self, rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        if not rows:
            raise ValueError("cannot collate an empty batch")
        supervised = []
        for row in rows:
            present = SUPERVISION_FIELDS.intersection(row)
            if present and present != SUPERVISION_FIELDS:
                raise ValueError("incomplete ranking supervision")
            supervised.append(bool(present))
            if present:
                _validate_masks(row, len(row["candidates"]))
        if any(supervised) and not all(supervised):
            raise ValueError("batch mixes supervised and inference samples")
        # Project to input fields: no verdict labels or gold can reach the pair model.
        batch = self.pair_collator([{key: row[key] for key in INPUT_FIELDS} for row in rows])
        if all(supervised):
            for name in ("positive_mask", "negative_mask"):
                batch[name] = torch.tensor(
                    [flag for row in rows for flag in row[name]], dtype=torch.bool,
                )
            batch["rank_loss_eligible"] = torch.tensor(
                [row["rank_loss_eligible"] for row in rows], dtype=torch.bool,
            )
        return batch
