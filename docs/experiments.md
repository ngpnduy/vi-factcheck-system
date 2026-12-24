# Experiment results

[Model definitions](architecture.md) · [Reproduction guide](reproduction.md)

## PhoBERT-base

Mean percentages on the official test split, with sample standard deviation across seeds 42, 13 and 2026. Verdict metrics cover 1,447 claims. Sentence Recall@5 covers 539 supported or refuted claims with aligned evidence.

| System | Macro-F1 ± SD | Accuracy | Recall@5 |
| --- | ---: | ---: | ---: |
| M0 · BM25 | 58.71 ± 1.58 | 59.11 | 94.60 |
| A1 · Frozen, uniform | 59.19 ± 0.38 | 59.41 | **95.46** |
| M1 · Frozen, weighted | 67.33 ± 1.40 | 67.50 | **95.46** |
| A2 · Stop-gradient | 67.99 ± 0.47 | 68.09 | 95.36 |
| M2 · Joint | **70.66 ± 0.57** | **70.81** | 95.24 |

**Selection alone had a small effect.** Replacing BM25 with a learned selector under uniform pooling (A1 versus M0) improved mean Macro-F1 by 0.48 percentage points. Using the same selector with score-weighted pooling (M1 versus A1) improved it by 8.14 points.

**Feedback improved the verdict in all three seeds.** M2 outperformed A2 by 2.66 points on average. Both use evidence supervision during continuation. Only M2 lets the verdict loss change reranker scores. M2 exceeded M0 by 11.94 points overall. Differences use unrounded scores.

**Retrieval and verdict quality diverged.** The frozen selector led on Recall@5 while M2 led on verdict Macro-F1. A higher classification score alone cannot demonstrate better evidence retrieval.

## Backbone comparison

Test Macro-F1 on seed 42 only. These results check whether the direction of the M0-to-M2 change holds with two additional encoders. They cannot estimate training variance for mBERT or XLM-R.

| Encoder | M0 | M2 | Difference (points) |
| --- | ---: | ---: | ---: |
| [PhoBERT-base](../artifacts/phobert/seed-42) | 56.92 | 70.16 | +13.24 |
| [mBERT](../artifacts/mbert/seed-42) | 58.20 | 68.61 | +10.41 |
| [XLM-R-base](../artifacts/xlmr/seed-42) | 55.04 | 68.58 | +13.54 |

## Scope and uncertainty

- The official [ViFactCheck dataset](https://huggingface.co/datasets/tranthaihoa/vifactcheck) contains 5,062 training, 723 development and 1,447 test claims. Of 758 distinct test article IDs, 753 appear in training. Measuring generalization to new articles would require an article-disjoint evaluation.
- [Paired intervals](../artifacts/phobert/paired_bootstrap.json) use 2,000 bootstrap draws of article clusters within a seed. They describe uncertainty conditional on the fitted models. Across-seed standard deviations measure a different source of variation.
- Each [evaluation record](../artifacts) retains the selection metadata and test metrics. Confusion matrices use true labels as rows and predictions as columns, ordered `SUPPORTED`, `REFUTED`, `NOT_ENOUGH_INFO`. The audit recomputes classification metrics and checks stored differences. It does not regenerate predictions, evidence alignments or bootstrap intervals.

## Provenance

The [main experiment](../artifacts/phobert/experiment.json) records the settings and source hashes from the [training revision](https://github.com/ngpnduy/vi-factcheck-system/commit/baa0bdc80379d26e661bd1dcf5e37b3b48ba14a8). The [mBERT](../artifacts/mbert/experiment.json) and [XLM-R](../artifacts/xlmr/experiment.json) files identify the benchmark revision. Machine-specific paths were removed when extracting the records. The [archive](https://github.com/ngpnduy/vi-factcheck-system/tree/archive/assignment/reports/experiments) preserves the complete historical reports and additional runs. The present package uses a reorganized source tree.
