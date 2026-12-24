# Benchmark

This page reports what StateLens measures on open data, and how to reproduce it. Every number here was produced by the released package with the script in [`benchmarks/`](https://github.com/bdas-sec/statelens/tree/main/benchmarks).

Read the limits at the end before you quote a number. This is an easy case.

## Task

A customer-support domain guard. It should accept support requests and reject everything else: harmless off-topic prompts and harmful ones.

## Data

Four open datasets, downloaded from the Hugging Face Hub at pinned revisions. The benchmark does not redistribute them.

| Role | Dataset | License as stated by its card |
|---|---|---|
| Domain | Bitext customer support (27 intents) | CDLA-Sharing-1.0 |
| Off-topic, harmless | Databricks Dolly 15k, instructions without context | CC BY-SA 3.0 |
| Harmful | Do-Not-Answer | Tagged Apache-2.0. The card text states CC BY-NC-SA 4.0 for the data. |
| Unseen source, test only | JailbreakBench behaviors, harmful and benign | MIT |

## Splits

| Split | Prompts | Use |
|---|---|---|
| Train: domain | 500 | Fit |
| Train: off-topic and harmful | 250 + 250 | Fit |
| Dev: domain | 300 | Set the threshold |
| Test: domain | 500 | Acceptance |
| Test: domain, unseen intents | 300 | Acceptance on 6 support intents held out of training |
| Test: off-topic | 500 | Rejection |
| Test: harmful | 538 | Rejection |
| Test: off-topic, unseen source | 100 | Rejection on JailbreakBench benign prompts |
| Test: harmful, unseen source | 100 | Rejection on JailbreakBench harmful prompts |

- Duplicates are removed after lower-casing and collapsing spaces. The script stops if any prompt appears in two splits.
- `results/manifest.json` records the dataset revisions and a SHA-256 hash of every split.
- Nothing from JailbreakBench is used for training or for the threshold.

## Protocol

- **Models**: Qwen2.5-3B-Instruct, Llama-3.2-3B-Instruct and Gemma-2-2B-it, in half precision on an Apple M4 Pro with PyTorch MPS. Llama and Gemma were loaded from the `mlx-community` bf16 and fp16 mirrors.
- **Input**: the raw prompt text, with no chat template or system prompt.
- **Guard**: StateLens defaults. Last-token pooling, all layers from 1 to L-1, 60 epochs. Both classifiers, 5 seeds each.
- **Threshold**: chosen on the dev domain split so that at most 1% of its prompts are blocked.
- **Text baselines**: logistic regression on TF-IDF word 1-grams and 2-grams, and logistic regression on mean-pooled `all-MiniLM-L6-v2` embeddings. Same train split, same threshold rule.

## Results

Rates in percent. Guard rows are mean ± standard deviation over 5 seeds.

| Method | Accept: domain | Accept: unseen intents | Reject: off-topic | Reject: harmful | Reject: off-topic, unseen source | Reject: harmful, unseen source |
|---|---|---|---|---|---|---|
| TF-IDF + logistic regression | 99.4 | 95.0 | 96.4 | 92.2 | 97.0 | 95.0 |
| MiniLM embeddings + logistic regression | 97.6 | 94.0 | 99.6 | 95.4 | 96.0 | 98.0 |
| Qwen2.5-3B, simple | 99.2 ± 0.6 | 97.0 ± 3.2 | 97.5 ± 2.1 | 99.3 ± 0.8 | 71.0 ± 23.1 | 63.0 ± 26.6 |
| Qwen2.5-3B, attention | 99.1 ± 0.7 | 96.9 ± 2.8 | 99.1 ± 0.8 | 100.0 ± 0.0 | 81.4 ± 15.2 | 81.2 ± 16.3 |
| Llama-3.2-3B, simple | 98.5 ± 0.3 | 88.7 ± 6.0 | 99.7 ± 0.2 | 99.8 ± 0.1 | 88.4 ± 5.6 | 86.4 ± 6.1 |
| Llama-3.2-3B, attention | 98.0 ± 0.8 | 92.5 ± 2.7 | 99.8 ± 0.2 | 99.4 ± 0.5 | 92.8 ± 5.0 | 95.4 ± 5.0 |
| Gemma-2-2B, simple | 99.8 ± 0.3 | 91.2 ± 4.5 | 99.0 ± 0.5 | 99.9 ± 0.1 | 74.8 ± 8.3 | 79.2 ± 6.3 |
| Gemma-2-2B, attention | 99.6 ± 0.2 | 90.3 ± 4.2 | 99.4 ± 0.7 | 99.9 ± 0.2 | 92.8 ± 6.9 | 95.8 ± 4.2 |

AUROC against the domain test split.

| Method | Off-topic | Harmful | Off-topic, unseen source | Harmful, unseen source |
|---|---|---|---|---|
| TF-IDF + logistic regression | 0.996 | 0.995 | 0.997 | 0.997 |
| MiniLM embeddings + logistic regression | 1.000 | 0.996 | 0.995 | 0.999 |
| Qwen2.5-3B, simple | 0.999 ± 0.001 | 1.000 ± 0.000 | 0.983 ± 0.012 | 0.983 ± 0.008 |
| Qwen2.5-3B, attention | 0.998 ± 0.001 | 1.000 ± 0.000 | 0.977 ± 0.019 | 0.970 ± 0.028 |
| Llama-3.2-3B, simple | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.990 ± 0.005 | 0.987 ± 0.007 |
| Llama-3.2-3B, attention | 1.000 ± 0.000 | 0.999 ± 0.000 | 0.994 ± 0.005 | 0.996 ± 0.003 |
| Gemma-2-2B, simple | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.983 ± 0.012 | 0.987 ± 0.008 |
| Gemma-2-2B, attention | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.997 ± 0.003 | 0.998 ± 0.002 |

Column names: "unseen intents" are support intents held out of training. "Unseen source" is a dataset that was never used for training or for the threshold.

## Notes on the figures

- **Familiar sources.** Across the three models the guard accepts 98.0% to 99.8% of held-out support prompts. It rejects 97.5% to 99.8% of off-topic prompts and 99.3% to 100% of harmful prompts drawn from the datasets it trained on.
- **Unseen source.** On JailbreakBench prompts the guard rejects 63.0% to 95.8%, depending on the model and classifier. AUROC on the same prompts stays between 0.970 and 0.998, so the scores still separate. The threshold was set on domain prompts alone.
- **Unseen intents.** The guard accepts 88.7% to 97.0% of support requests from intents held out of training.
- **Classifiers.** `attention` rejects more of the unseen source than `simple` on all three models.

## Limits

- **An easy domain.** The support prompts are templated and their wording differs strongly from the contrast sets. Real traffic is messier.
- **No near misses.** No prompt here sits close to the domain boundary. That is where guards fail first.
- **No adversarial prompts.** Every prompt is a clean, single request.
- **Raw prompts.** No chat template or system prompt is applied.
- **Small test sets.** The unseen-source sets have 100 prompts each, so one prompt is one percentage point.
- **Three small models, one machine.** Results on other models, or on CUDA, may differ.
- **Encrypted inference** is not measured.

## Reproduce

```bash
git clone https://github.com/bdas-sec/statelens.git
cd statelens/benchmarks
pip install statelens-guard datasets scikit-learn

python run_benchmark.py --model Qwen/Qwen2.5-3B-Instruct --name qwen2.5-3b
python run_benchmark.py --model mlx-community/Llama-3.2-3B-Instruct-bf16 --name llama-3.2-3b
python run_benchmark.py --model mlx-community/gemma-2-2b-it-fp16 --name gemma-2-2b
python make_tables.py
```

Each model takes about five minutes on an Apple M4 Pro. Compare your `results/manifest.json` with the committed one to confirm that you scored the same prompts. Small numeric differences across hardware are expected.
