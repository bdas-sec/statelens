# Benchmark

A reproducible benchmark of StateLens on open data, with two text baselines.

| File | Contents |
|---|---|
| `run_benchmark.py` | Builds the splits, extracts hidden states, trains and scores the guards and the text baselines |
| `make_tables.py` | Turns the result files into Markdown and LaTeX tables |
| `results/manifest.json` | Dataset revisions and a SHA-256 hash of every split |
| `results/text_baselines.json` | TF-IDF and MiniLM baselines |
| `results/<model>.json` | Per-seed and summary results for each model |

The protocol, results and limits are in [docs/benchmark.md](../docs/benchmark.md).

```bash
pip install statelens-guard datasets scikit-learn
python run_benchmark.py --model Qwen/Qwen2.5-3B-Instruct --name qwen2.5-3b
python make_tables.py
```

Add `--smoke` to test the script on tiny splits. The datasets are downloaded from the Hugging Face Hub and are not redistributed here. Check each dataset's license before you use it.
