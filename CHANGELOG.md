# Changelog

## 0.2.2 - 2026-12-24

README only. No code changes to the library.

- Credits link both maintainers.

## 0.2.1 - 2026-12-24

Documentation and notices only. No code changes to the library.

- `NOTICE`: copyright is held by the authors and contributors.
- Plainer wording in the README, user guide and benchmark page.
- `benchmarks/make_tables.py` prints Markdown tables only.

## 0.2.0 - 2026-12-24

Evaluation, command line and benchmark.

- New `statelens.evaluation` module: `score_states`, `score_prompts`, `threshold_at_fpr`, `evaluate` and `EvalReport`.
- New `statelens` command with `train`, `evaluate`, `check` and `select`.
- Guard cards: `guard.save()` also writes `<path>.card.json`. Training statistics are stored in the checkpoint.
- `Guard.train_from_states()` now records the pooling mode from its config.
- New docs: command line reference, benchmark, roadmap and governance. A docs site is built with MkDocs.
- New reproducible benchmark in `benchmarks/`, on open data with two text baselines.
- New example `09_end_to_end.py`.

## 0.1.1 - 2026-12-24

Security hardening.

- `Guard.load()` and `SpectralMonitor.load()` now use PyTorch's `weights_only` loader. A checkpoint can no longer run code on load. Guard checkpoints from 0.1.0 load unchanged.
- New `allow_pickle` argument on both loaders, off by default, for older files you trust. A spectral baseline saved by 0.1.0 may need it.
- `guard.train()` no longer sets `trust_remote_code=True`. It is now an argument, off by default.

## 0.1.0 - 2026-12-24

First public release.

- `Guard`: train, check, save, load and `protect()` for Hugging Face pipelines and models.
- Two classifiers that use only polynomial operations: `simple` and `attention`.
- `DataSelector`: farthest-point sampling for contrast and domain sets.
- `SpectralMonitor`: training-free anomaly check on activation spectra.
- Optional CKKS encrypted inference through HEonGPU. The C++ sources are in `cpp/`.
- Published on PyPI as `statelens-guard`. The import name is `statelens`.
