# Reproducing the experiments

Run commands from the repository root. Use Python 3.12 for the reference setup. The package supports Python 3.10 and later. The [result audit](../scripts/verify_results.py) uses only the standard library.

## 1. Install and test

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[test,plots]"
vifactcheck --help
python -m pytest -q
python scripts/verify_results.py
python scripts/plot_results.py
```

On Windows, activate the environment with `.venv\Scripts\Activate.ps1` in PowerShell. The test suite uses small CPU models. The Java integration test runs when Java and the VnCoreNLP files are available. To enable it without downloading PhoBERT, run `python -c "from vifactcheck.data.assets import ensure_segmenter; ensure_segmenter()"` before pytest.

For the historical CUDA 12.4 environment, install the [recorded versions](../requirements-tested.txt) in a separate Python 3.12 environment before installing the package. Run `python scripts/check_environment.py` to compare installed versions with those pins. Other installations can pass the tests while differing from the reference environment.

## 2. Prepare data

Install Java and check that `java -version` works. The first preparation downloads [ViFactCheck](https://huggingface.co/datasets/tranthaihoa/vifactcheck), [PhoBERT-base](https://huggingface.co/vinai/phobert-base) and [VnCoreNLP](https://github.com/vncorenlp/VnCoreNLP). Their revisions and file hashes are pinned in [config.py](../src/vifactcheck/config.py) and [assets.py](../src/vifactcheck/data/assets.py).

```bash
vifactcheck prepare
```

Assets live in `.cache/`. The prepared splits and their manifest live in `data/prepared/`. Keep both directories for subsequent runs. The dataset and model weights remain subject to their upstream terms.

## 3. Train PhoBERT

Use a CUDA-enabled build of PyTorch on an NVIDIA GPU. Confirm that `python -c "import torch; print(torch.cuda.is_available())"` prints `True`. The full protocol requires at least 35 GiB of free disk space at startup. Start with a small run to check memory, checkpoint reloads and prediction.

```bash
vifactcheck smoke --models M0 A1 M1 A2 M2 --reranker-architecture listwise --output runs/smoke
```

Run the complete experiment separately. Use both flags below to reproduce the [five PhoBERT configurations](architecture.md).

```bash
vifactcheck full --include-ablations --reranker-architecture listwise --output runs/full
```

The runner searches learning rates and evidence-loss weights on the seed-42 development split. The original run selected a learning rate of `1e-5` and an evidence weight of `0.1`. It selects verifier checkpoints by development Macro-F1 over five epochs, breaking ties in favor of the earlier epoch. Test evaluation follows model selection.

Rerun the same command to resume an interrupted run with unchanged inputs. A change in source hashes, data or settings requires a new output directory. `runs/full/status.json` tracks progress. Completed runs write `results.csv`, `paired_bootstrap.json` and per-seed records under `seeds/`.

## 4. Predict or evaluate

Use a trusted checkpoint from your own run. The repository includes [a saved prediction](../examples/prediction.json) and its [input](../examples/claim.json), without the trained weights. The sample is the first development claim from the original seed-42 M2 evaluation. New training runs may yield different probabilities.

```bash
vifactcheck predict --checkpoint runs/full/seeds/seed42/m2_best.pt \
  --model-path .cache/phobert --device cpu \
  --input examples/claim.json --output runs/prediction.json

vifactcheck evaluate --checkpoint runs/full/seeds/seed42/m2_best.pt \
  --model-path .cache/phobert --split dev --output runs/dev-eval
```

The optional `--model-path` overrides the original encoder directory when moving a checkpoint between machines. Keep the encoder revision and tokenizer consistent with training. Use `--device cpu` for evaluation without CUDA.

## 5. Compare backbones

After data preparation, run these controls for the [seed-42 backbone comparison](experiments.md#backbone-comparison). The benchmark downloads the corresponding model files in its own preparation step.

```bash
for backbone in mbert xlmr; do
  vifactcheck benchmark prepare --backbone "$backbone"
  vifactcheck benchmark run --backbone "$backbone" --control m0 \
    --single-seed --fixed-hyperparameters --output "runs/$backbone"
done
```

The [Slurm launcher](../scripts/benchmark-p100.sbatch) accepts a job type, encoder, output directory and environment path. Pass the same benchmark flags after these arguments.

## Additional tools

| Tool | Purpose |
| --- | --- |
| `python scripts/run_convergence.py --output runs/diagnostic --check-only` | Check prerequisites for a separate development-only diagnostic |
| `python scripts/analyze_convergence.py --run runs/full --output runs/audit` | Inspect training curves from a completed study |
| `python scripts/plot_convergence.py --help` | Plot an exported diagnostic CSV |
| `python scripts/export_results.py --help` | Verify or package the original three-seed release with its historical source hashes |

The [experiment records](experiments.md) identify the original training code. Run the current package in a fresh directory to keep historical experiments intact.
