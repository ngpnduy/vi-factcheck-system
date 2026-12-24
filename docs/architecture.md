# Architecture

The input is a `claim` and the full `context` of one article. Each prediction contains a verdict, three class probabilities and the evidence selected from that article. The system does not search the web.

## From text to a verdict

1. [Preprocessing](../src/vifactcheck/data/preparation.py) segments Vietnamese text with VnCoreNLP and maps sentences back to the source text. Offsets use a half-open interval, so `context[start:end]` recovers the sentence. Ambiguous or missing evidence alignments remain available for verdict training.
2. [BM25](../src/vifactcheck/retrieval/bm25.py) ranks sentences within the article. It passes up to 20 candidates to the learned selector. M0 takes the first five directly.
3. The [cross-encoder](../src/vifactcheck/verification/model.py) represents each claim–sentence pair. [Listwise attention](../src/vifactcheck/retrieval/reranker.py) lets candidate vectors exchange information before scoring. The highest five scores win, with ties resolved by sentence index.
4. A separate verifier predicts `SUPPORTED`, `REFUTED` and `NOT_ENOUGH_INFO` probabilities for each selected pair. [Pooling](../src/vifactcheck/verification/pooling.py) computes a mixture of those probability distributions in log space.

For example, a sentence with weight 0.8 contributes 80% of the final probability for **each** class. The weights sum to one. They express the model's use of evidence and do not establish that the evidence is correct.

## Where feedback enters

| Model | Sentence selection | Pooling | Reranker during verifier training |
| --- | --- | --- | --- |
| M0 | BM25 | Uniform | No learned reranker |
| A1 | Listwise | Uniform | Frozen |
| M1 | Listwise | Score softmax | Frozen |
| A2 | Listwise | Score softmax | Evidence loss only during continuation |
| M2 | Listwise | Score softmax | Evidence and verdict losses during continuation |

A1 and M1 share the same frozen selector. M1, A2 and M2 start with a shared verifier warmup. Their continuation phases differ in how they update the reranker.

The top-five index choice is discrete. M2 keeps the selected scores connected to the pooled verdict loss, so gradients can change the scores assigned to these sentences. A2 detaches those scores before pooling while retaining the evidence loss on eligible candidates. The two learned selectors can therefore return different sentences after training.

## Code map

| Directory | Responsibility |
| --- | --- |
| [data](../src/vifactcheck/data) | Pinned assets, segmentation, alignment and splits |
| [retrieval](../src/vifactcheck/retrieval) | BM25, candidate attention, top-k selection and evidence loss |
| [verification](../src/vifactcheck/verification) | Pair encoders, token budgets, probability pooling and inference |
| [training](../src/vifactcheck/training) | Training phases, checkpoint selection, resumption and convergence diagnostics |
| [evaluation](../src/vifactcheck/evaluation) | Verdict metrics, retrieval metrics, paired bootstrap and reporting |
| [benchmarks](../src/vifactcheck/benchmarks) | Controlled mBERT and XLM-R runs |

See [the CLI](../src/vifactcheck/cli.py) for entry points and [the reproduction guide](reproduction.md) for runnable commands.
