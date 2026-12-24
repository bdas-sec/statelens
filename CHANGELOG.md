# Changelog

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
