"""Audit the paper's aggregate results without downloading data or loading models."""

import json
from hashlib import sha256
from math import isclose
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1] / "artifacts"
MODELS = ("M0", "A1", "M1", "A2", "M2")
SEEDS = (42, 13, 2026)


def classification_scores(matrix):
    """Compute accuracy and unweighted class F1 from a three-class confusion matrix."""
    if len(matrix) != 3 or any(len(row) != 3 for row in matrix):
        raise ValueError("Expected three verdicts")
    if any(type(n) is not int or n < 0 for row in matrix for n in row):
        raise ValueError("Invalid confusion matrix counts")
    total = sum(map(sum, matrix))
    if total != 1447:
        raise ValueError(f"Expected 1,447 test claims, found {total}")
    diagonal = [row[i] for i, row in enumerate(matrix)]
    denominators = [sum(row) + sum(column) for row, column in zip(matrix, zip(*matrix))]
    f1 = [2 * tp / n if n else 0 for tp, n in zip(diagonal, denominators)]
    return sum(diagonal) / total, mean(f1)


def verify(root=ROOT):
    manifest = (root / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    expected = {name: digest for digest, name in (line.split("  ", 1) for line in manifest)}
    actual = {
        file.relative_to(root).as_posix(): sha256(file.read_bytes()).hexdigest()
        for file in root.rglob("*.json")
    }
    if expected != actual:
        changed = sorted(
            k for k in expected.keys() | actual.keys() if expected.get(k) != actual.get(k)
        )
        raise ValueError(f"Result files differ from the manifest: {changed}")

    scores = {}
    for backbone in ("phobert", "mbert", "xlmr"):
        folder = root / backbone
        primary = backbone == "phobert"
        for seed in SEEDS if primary else (42,):
            for model in MODELS if primary else ("M0", "M2"):
                path = folder / f"seed-{seed}" / f"{model.lower()}.json"
                result = json.loads(path.read_text(encoding="utf-8"))["test"]
                stats = result["classification"]
                if stats["count"] != 1447 or result["retrieval"]["count"] != 539:
                    raise ValueError(f"Unexpected evaluation population in {path}")
                accuracy, f1 = classification_scores(stats["confusion_matrix"])
                if not isclose(accuracy, stats["accuracy"]) or not isclose(f1, stats["macro_f1"]):
                    raise ValueError(f"Inconsistent accuracy or Macro-F1 in {path}")
                scores[backbone, seed, model] = (
                    f1,
                    accuracy,
                    result["retrieval"]["sentence_recall@5"],
                )
        pairs = json.loads((folder / "paired_bootstrap.json").read_text(encoding="utf-8"))
        if len(pairs) != (12 if primary else 1):
            raise ValueError(f"Missing paired comparisons for {backbone}")
        for name, record in pairs.items():
            prefix, pair = name.split(":")
            seed = int(prefix.removeprefix("seed"))
            left, right = pair.split("-")
            delta = scores[backbone, seed, left][0] - scores[backbone, seed, right][0]
            if not isclose(delta, record["metrics"]["macro_f1"]["difference"], abs_tol=1e-12):
                raise ValueError(f"Incorrect paired difference for {backbone} {name}")
    return scores


def main():
    scores = verify()
    print(f"Verified {len(scores)} test evaluations and 14 paired Macro-F1 differences.")
    print("\nPhoBERT     Macro-F1 (mean ± SD)    Accuracy    Recall@5")
    for model in MODELS:
        f1, accuracy, recall = zip(*(scores["phobert", s, model] for s in SEEDS))
        print(
            f"{model:10}  {mean(f1):.2%} ± {stdev(f1) * 100:.2f} pp          {mean(accuracy):.2%}      {mean(recall):.2%}"
        )
    print("\nSeed 42       M0       M2       Change")
    for name in ("phobert", "mbert", "xlmr"):
        m0, m2 = (scores[name, 42, m][0] for m in ("M0", "M2"))
        print(f"{name:10}  {m0:.2%}   {m2:.2%}   {(m2 - m0) * 100:+.2f} pp")


if __name__ == "__main__":
    main()
