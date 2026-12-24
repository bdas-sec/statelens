# Examples

| # | Example | Description |
|---|---|---|
| 01 | [Train a guard](01_train_guard.py) | Train from raw prompts, save checkpoint |
| 02 | [Check prompts](02_check_prompts.py) | Load a guard and classify individual prompts |
| 03 | [Protect a pipeline](03_protect_pipeline.py) | Zero-overhead guard-railing via forward hooks |
| 04 | [Select training data](04_select_training_data.py) | Farthest-point sampling for optimal contrast sets |
| 05 | [Encrypted inference](05_encrypted_inference.py) | Classify on CKKS-encrypted hidden states |
| 06 | [Manual integration](06_manual_integration.py) | Custom serving loop with full control |
| 07 | [Train from states](07_train_from_states.py) | Separate extraction from training for efficiency |
| 08 | [Spectral monitor](08_spectral_monitor.py) | Training-free anomaly check on activation spectra |
| 09 | [End to end](09_end_to_end.py) | Split, train, set a threshold, evaluate and compare with a text baseline |

## Prerequisites

```bash
pip install statelens-guard
```

Examples 01 to 08 assume a CUDA GPU and a Hugging Face model. Example 09 picks the best device it finds and also needs `pip install datasets scikit-learn`. All but example 05 work without HE binaries. Example 05 requires the [HE build](../docs/building-he-binaries.md).
