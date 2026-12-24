# Vietnamese Fact Checking with ViFactCheck

> Given a Vietnamese claim and its source article, find the sentences that matter and decide whether the article supports the claim, refutes it, or provides insufficient evidence.

[Experiment results](docs/experiments.md) · [Reproduction guide](docs/reproduction.md) · [Example prediction](examples/prediction.json)

---

## How much does each sentence matter?

Two models can retrieve the same five sentences and reach different verdicts. On ViFactCheck, weighting those sentences by their relevance scores improved test Macro-F1 by **8.14 percentage points** over averaging them equally. Letting the verdict loss update the reranker added **2.66 points** over a separate stop-gradient control.

![PhoBERT test Macro-F1 across three seeds. M0 scored 58.71%, A1 59.19%, M1 67.33%, A2 67.99% and M2 70.66%.](docs/figures/results.png)

The joint model reached **70.66% Macro-F1** on 1,447 test claims. The frozen selector still retrieved slightly more of the annotated evidence. [See the retrieval breakdown and limitations](docs/experiments.md).

## How it works

```mermaid
flowchart LR
    A["Claim + article"] --> B["BM25 · top 20"]
    B --> C["Listwise reranker"]
    C --> D["Verifier · top 5"]
    C -->|Scores| E["Weighted pooling"]
    D -->|Verdict probabilities| E
    E --> F["Verdict"]
    E -.->|M2 training feedback| C
```

In one [development example](examples/claim.json), a claim dates Charlie Chaplin's honeymoon to April 1930. The article gives April 1936. M2 assigned **86.8%** of the pooling weight to the sentence containing that date and predicted `REFUTED` with **99.1%** probability. The [recorded output](examples/prediction.json) includes the five sentences, their character offsets and their weights.

---

## Verify the results

Run the audit with Python 3.10+ and the standard library. It runs offline on a CPU.

```bash
git clone https://github.com/ngpnduy/vi-factcheck-system.git
cd vi-factcheck-system
python3 scripts/verify_results.py
```

The script checks file hashes, recomputes accuracy and Macro-F1 from 19 confusion matrices, and checks 14 paired differences. [Train a model or run inference](docs/reproduction.md) with a local checkpoint.

> [!NOTE]
> Each claim comes with its article. The official splits share articles across training and testing, which limits conclusions about performance on unseen sources.

---

[Architecture](docs/architecture.md) · [Source code](src/vifactcheck) · [Tests](tests) · [Evaluation records](artifacts)
