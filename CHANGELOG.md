# Changelog

## 0.1.0 - 2026-12-24

First public release.

- `Guard`: train, check, save, load and `protect()` for Hugging Face pipelines and models.
- Two classifiers that use only polynomial operations: `simple` and `attention`.
- `DataSelector`: farthest-point sampling for contrast and domain sets.
- `SpectralMonitor`: training-free anomaly check on activation spectra.
- Optional CKKS encrypted inference through HEonGPU. The C++ sources are in `cpp/`.
- Published on PyPI as `statelens-guard`. The import name is `statelens`.
