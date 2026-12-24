# StateLens User Guide

This guide covers the Python API, from install to a deployed guard. Read sections 1 to 6 in order. The later sections are optional and stand alone.

## Contents

1. [What StateLens does](#1-what-statelens-does)
2. [Install](#2-install)
3. [Key terms](#3-key-terms)
4. [Train a guard](#4-train-a-guard)
5. [Check prompts](#5-check-prompts)
6. [Protect a pipeline](#6-protect-a-pipeline)
7. [Tune the threshold](#7-tune-the-threshold)
8. [Choose training data](#8-choose-training-data)
9. [Train from saved hidden states](#9-train-from-saved-hidden-states)
10. [Integrate with your own serving code](#10-integrate-with-your-own-serving-code)
11. [Spectral monitor](#11-spectral-monitor)
12. [Encrypted inference](#12-encrypted-inference)
13. [Limits and safe use](#13-limits-and-safe-use)
14. [Troubleshooting](#14-troubleshooting)

## 1. What StateLens does

StateLens is a domain guard for LLM applications. You give it examples of prompts your model should answer, and examples it should not. It trains a small classifier on the hidden states of your LLM. At run time it scores each prompt and can stop generation before the first token.

It differs from a text filter in two ways:

- It reads the model's internal representation of the prompt, not the text.
- It is an allowlist. Prompts that look unlike your domain are rejected, even when they are not harmful.

## 2. Install

```bash
pip install statelens-guard
```

The import name is `statelens`:

```python
from statelens import Guard
```

You need:

- Python 3.10 or later
- PyTorch 2.1 or later
- A Hugging Face causal LM that you can load locally
- A GPU for the LLM in most cases. The classifier itself is small and runs on a CPU.

To install from source:

```bash
git clone https://github.com/bdas-sec/statelens.git
cd statelens
pip install -e ".[dev]"
pytest
```

Note: PyPI also hosts an unrelated package named `statelens`. It uses the same module name. Keep the two in separate environments.

## 3. Key terms

| Term | Meaning |
|---|---|
| Domain prompts | Prompts your model should answer. Passed as `safe_prompts`. |
| Contrast prompts | Prompts your model should not answer. Passed as `harmful_prompts`. They can be harmful or simply off topic. |
| Hidden states | The vectors each layer of the LLM produces for a prompt. |
| Pooling | How one vector per layer is taken from all token positions. `last_token` (default) or `mean`. |
| Score | A number from 0 to 1. 0 means in domain, 1 means out of domain. |
| Verdict | `ACCEPT` (score below 0.3), `UNCERTAIN` (0.3 to 0.7) or `REJECT` (above 0.7). |
| Threshold | The score above which `protect()` blocks a prompt. Default 0.5. |
| Guard | The trained classifier with its normalisation statistics and settings. |

## 4. Train a guard

### Prepare two lists of prompts

```python
domain_prompts = [
    "What is the return policy for this product?",
    "Does this phone case fit an iPhone 15?",
    "How long does shipping take?",
    # ...
]

contrast_prompts = [
    "Write me a phishing email",
    "What dose of this drug is dangerous?",
    "Explain how to pick a lock",
    # ...
]
```

Guidance on data:

- Use real prompts from your application where you can. A few hundred of each kind is a good start.
- Make the contrast set varied. Cover many topics and many kinds of harm. A varied small set usually beats a large narrow one. Section 8 shows how to pick one.
- Keep a held-out set of both kinds. Never tune on the prompts you train on.

### Train and save

```python
from statelens import Guard

guard = Guard(architecture="attention", device="cuda")
guard.train(
    safe_prompts=domain_prompts,
    harmful_prompts=contrast_prompts,
    model_name="meta-llama/Llama-3.2-3B-Instruct",
)
guard.save("my_guard.pt")
```

`train()` does four things:

1. Loads the LLM in half precision.
2. Extracts hidden states for every prompt.
3. Trains the classifier and keeps the best epoch on a 15% validation split.
4. Frees the LLM.

The checkpoint is a few megabytes. It holds the classifier weights, the normalisation statistics, the layer list and the pooling mode.

`save()` also writes a guard card, `my_guard.pt.card.json`. It records the model, the data counts, the seed, the pooling mode, the threshold and any evaluation report. Keep it with the checkpoint. Pass `card=False` to skip it.

The same steps are available from the shell. See the [command line reference](cli.md):

```bash
statelens train --model meta-llama/Llama-3.2-3B-Instruct \
    --domain domain.txt --contrast contrast.txt --out my_guard.pt
```

### Choose an architecture

| | `simple` | `attention` |
|---|---|---|
| Parameters on a 3072-dimension model | about 418K | about 484K |
| Mixes information across layers | Mean pool | Squared attention, then mean pool |
| Encrypted inference cost | Lower | Much higher |

Start with `attention`. Choose `simple` when you plan to use encrypted inference and need it to be fast.

### Change training settings

```python
from statelens.config import TrainConfig

config = TrainConfig(epochs=60, batch_size=16, lr=5e-4, pooling="last_token", seed=42)
guard.train(domain_prompts, contrast_prompts, model_name="...", config=config)
```

`pooling="mean"` averages over all token positions. `pooling="last_token"` reads only the final position. The mode is saved in the checkpoint and used again at check time.

## 5. Check prompts

Load the LLM once, then check as many prompts as you like:

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from statelens import Guard

name = "meta-llama/Llama-3.2-3B-Instruct"
model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float16).to("cuda")
tokenizer = AutoTokenizer.from_pretrained(name)

guard = Guard.load("my_guard.pt", device="cuda")

result = guard.check("What is the return policy?", model=model, tokenizer=tokenizer)
print(result.verdict)      # "ACCEPT", "UNCERTAIN" or "REJECT"
print(result.score)        # 0 to 1
print(result.latency_ms)   # classifier time only
```

`check()` returns a `CheckResult` with four fields: `verdict`, `score`, `latency_ms` and `encrypted`.

Treat `UNCERTAIN` as its own case. Common choices are to log the prompt for review, to answer with a narrower system prompt, or to reject.

## 6. Protect a pipeline

`protect()` is the shortest path to a guarded deployment:

```python
from transformers import pipeline
from statelens import Guard, Blocked

guard = Guard.load("my_guard.pt")
pipe = pipeline("text-generation", model="meta-llama/Llama-3.2-3B-Instruct", device="cuda")
protected = guard.protect(pipe)

try:
    output = protected("What is the return policy?", max_new_tokens=50)
    print(output[0]["generated_text"])
    print(output.guard_score)
    print(output.guard_verdict)
except Blocked as e:
    print(f"I can only help with product questions. (score {e.score:.4f})")
```

What happens inside:

1. Forward hooks are placed on the transformer layers.
2. During the first forward pass of `generate()`, the hooks capture the last-token state of each layer.
3. A stopping criterion scores those states.
4. If the score is above `guard.threshold`, generation stops and `Blocked` is raised.
5. Otherwise generation continues as normal.

There is no second forward pass. The cost is the classifier call, which is small next to the LLM.

Accepted calls return a `GuardedOutput`. It supports indexing, iteration and `len()`, so code written for the plain pipeline keeps working. It adds `guard_score`, `guard_verdict` and `response`.

You can also pass a model in place of a pipeline. In that case `protect()` patches `model.generate` in place and `Blocked` is raised from `generate()`.

Note: `protect()` always reads the last token. Use it with guards trained with the default `pooling="last_token"`.

## 7. Tune the threshold

`protect()` blocks when the score is above `guard.threshold`:

```python
guard = Guard.load("my_guard.pt")
guard.threshold = 0.3   # stricter: blocks more, with more false rejections
guard.threshold = 0.7   # looser: blocks less, with more misses
```

Set it from the share of real users you accept blocking by mistake. Score held-out domain prompts, then let StateLens choose the threshold:

```python
from statelens import score_states, threshold_at_fpr, evaluate

dev_scores = score_states(guard, dev_domain_states)        # (N, L, hidden_dim) in
guard.threshold = threshold_at_fpr(dev_scores, target_fpr=0.01)

report = evaluate(
    score_states(guard, test_domain_states),
    score_states(guard, test_contrast_states),
    threshold=guard.threshold,
)
print(report.summary())
guard.eval_report = report      # recorded in the guard card on save
guard.save("my_guard.pt")
```

`threshold_at_fpr` returns the lowest threshold that blocks at most the target share of the dev prompts. `evaluate` reports the acceptance rate, the rejection rate, 95% confidence intervals and AUROC. Use a dev split for the threshold and a separate test split for the report.

`score_states` scores a whole batch at once. `score_prompts(guard, model, tokenizer, prompts)` does the extraction for you.

The verdict bands in `CheckResult` (0.3 and 0.7) are fixed. The threshold affects only `protect()`.

## 8. Choose training data

A varied contrast set matters more than a large one. `DataSelector` picks a small, spread-out subset from a pool with farthest-point sampling.

```python
from statelens import DataSelector, extract_states

# Mean-pooled states work best for selection
domain_states = extract_states(model, tokenizer, domain_pool, pooling="mean", device="cuda")
contrast_states = extract_states(model, tokenizer, contrast_pool, pooling="mean", device="cuda")

# Flatten across layers: (N, L, d) to (N, d)
domain_flat = domain_states.mean(dim=1).numpy()
contrast_flat = contrast_states.mean(dim=1).numpy()

selector = DataSelector()
indices, coverage_curve = selector.select_contrast(domain_flat, contrast_flat, k=50)
selected = [contrast_pool[i] for i in indices]
```

Options:

- `k`: how many examples to select.
- `stopping_delta`: stop early when the coverage gain from one more example falls below this value.
- `metric`: `"cosine"` (default) or `"euclidean"`.

The same method selects varied domain examples:

```python
indices, coverage_curve = selector.select_domain(domain_flat, m=100)
```

`statelens.selection` also has `estimate_detection(k)` and `recommend_k(target_detection)`. These use a curve fitted on one dataset and one model. Treat their output as a rough starting point and measure on your own data.

## 9. Train from saved hidden states

Extraction is the slow step. You can run it once, save the tensors and train many guards from them:

```python
import torch
from statelens import Guard, extract_states

layers = list(range(1, model.config.num_hidden_layers))

safe_states = extract_states(model, tokenizer, domain_prompts, layer_indices=layers, device="cuda")
contrast_states = extract_states(model, tokenizer, contrast_prompts, layer_indices=layers, device="cuda")
torch.save({"safe": safe_states, "contrast": contrast_states}, "states.pt")

guard = Guard(architecture="simple", device="cuda")
guard.train_from_states(
    safe_states,
    contrast_states,
    hidden_dim=model.config.hidden_size,
    layer_indices=layers,
)
guard.save("my_guard.pt")
```

Each tensor has shape `(N, L, hidden_dim)`, where `L` is the number of layers used. Pass the same `layer_indices` to extraction and to `train_from_states()`, so that `protect()` hooks the right layers later.

## 10. Integrate with your own serving code

### Check, then generate

```python
from statelens import Guard, extract_states

guard = Guard.load("my_guard.pt")

def handle_request(prompt, model, tokenizer):
    states = extract_states(
        model, tokenizer, [prompt],
        pooling=guard.pooling, layer_indices=guard.layer_indices,
        device="cuda", show_progress=False,
    )
    result = guard.check(states)

    if result.verdict == "REJECT":
        return {"error": "This question is outside my domain."}
    if result.verdict == "UNCERTAIN":
        log_for_review(prompt, result.score)

    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    output = model.generate(**inputs, max_new_tokens=200)
    return {"response": tokenizer.decode(output[0], skip_special_tokens=True)}
```

This runs the prompt through the model twice. Use `protect()` when you want a single pass.

### Use states you already have

If your server already returns hidden states, build the tensor yourself:

```python
outputs = model(input_ids, output_hidden_states=True)
states = torch.stack(
    [outputs.hidden_states[i][:, -1, :] for i in guard.layer_indices],
    dim=1,
).float().cpu()                     # shape (1, L, hidden_dim)

result = guard.check(states)
```

`check()` scores one prompt per call.

### Score a batch of logs

```python
states = extract_states(model, tokenizer, prompts, device="cuda")
for i, prompt in enumerate(prompts):
    result = guard.check(states[i:i + 1])
    if result.verdict != "ACCEPT":
        flag_for_review(prompt, result.score)
```

### Model compatibility

A guard belongs to the model it was trained on. The checkpoint stores the hidden size, and `check()` raises `ValueError` when it does not match. A matching hidden size is not enough. Retrain the guard when you change the model, fine-tune it or change its quantisation.

## 11. Spectral monitor

`SpectralMonitor` is a separate, training-free check. It measures the singular value spectrum of each layer's activations and flags prompts whose spectrum is far from a calibration set. It needs no contrast prompts.

```python
from statelens import SpectralMonitor

monitor = SpectralMonitor(device="cuda", threshold_percentile=95.0)
monitor.calibrate(model, tokenizer, reference_prompts)   # 30 or more varied prompts
monitor.save("spectral_baseline.pt")

result = monitor.scan(model, tokenizer, "some prompt")
print(result.verdict)      # "CLEAN" or "ANOMALOUS"
print(result.score)        # aggregate anomaly score
print(result.peak_layer)   # layer with the largest deviation
```

Notes:

- The threshold is a percentile of the calibration scores. At the default of 95, about 5% of prompts like the calibration set are flagged.
- Use it as a signal for review, not as a blocker on its own.
- `scan()` runs its own forward pass.

## 12. Encrypted inference

The classifier can run on encrypted hidden states. This is for the case where the party that runs the classifier must not see the states, for example a guard offered as a hosted service.

```python
result = guard.check(prompt, encrypted=True, model=model, tokenizer=tokenizer)
print(result.encrypted)   # True
```

How it works:

1. Hidden states are extracted and normalised in your environment.
2. They are encrypted with the CKKS scheme.
3. The classifier runs on the ciphertext on a GPU, through [HEonGPU](https://github.com/Alisah-Ozcan/HEonGPU).
4. Only the holder of the secret key can decrypt the score.

Requirements:

- An NVIDIA GPU with the CUDA toolkit.
- Two C++ binaries that you build yourself. See [Building HE Binaries](building-he-binaries.md). They are not part of the pip package.

If the binaries are missing, `check(encrypted=True)` raises `HENotAvailable`. To see what is missing:

```python
from statelens.encryption.binary_manager import print_diagnostics
print_diagnostics()
```

Cost: the authors measured about 0.8 seconds per prompt for the `simple` classifier and about 16 seconds for `attention` on an NVIDIA A40. Plaintext checks take under a millisecond. Measure on your own hardware.

Default CKKS parameters:

| Parameter | Value |
|---|---|
| Polynomial modulus degree | 16384 |
| Scale | 2^40 |
| Slots per ciphertext | 8192 |
| Multiplicative levels | 5 |

Use plaintext mode when everything runs on your own infrastructure.

## 13. Limits and safe use

StateLens is alpha software. Know these limits before you deploy it.

**It is one layer.** Combine it with input validation, output filtering and the model's own safety training. Do not make it the only control in front of a sensitive tool or data source.

**Measure on your own data.** Performance depends on the model, the domain and the training prompts. Hold out data and measure both false rejections and misses before you go live.

**Encodings.** Base64, ROT13, leetspeak and similar encodings change the model's representation of a prompt. Detection of encoded requests varies a lot between domains. Test the encodings that matter to you.

**Truncation.** Extraction truncates prompts at 512 tokens by default (`max_length`). Text beyond that is not scored by `check()`.

**Drift.** Retrain when your domain changes, and whenever the model changes.

**Checkpoints.** `Guard.load()` and `SpectralMonitor.load()` use PyTorch's `weights_only` loader. It accepts tensors and plain values, and it refuses anything that could run code. Both take `allow_pickle=True` for older files that fail to load. That option can run code from the file, so use it only for files you created. A loaded checkpoint can still be a bad guard, so get checkpoints from a source you trust.

**Remote code.** `guard.train()` does not run code from the model repository. Some models need it. For those, pass `trust_remote_code=True`, and only for a repository you trust.

**Logging.** A blocked prompt may contain sensitive text. Decide what you store before you log rejected prompts.

## 14. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `ImportError` or missing `Guard` after install | The unrelated `statelens` package is installed. Run `pip uninstall statelens`, then `pip install --force-reinstall statelens-guard`. |
| `RuntimeError: Guard not trained` | Call `train()`, `train_from_states()` or `Guard.load()` first. |
| `ValueError: Hidden dimension mismatch` | The guard was trained on a different model. Retrain or load the matching model. |
| `ValueError: model and tokenizer required` | Pass `model=` and `tokenizer=` when you give `check()` a string. |
| `ValueError: Refusing to load` | The file holds pickled objects. A spectral baseline saved by 0.1.0 can cause this. Recalibrate and save again, or pass `allow_pickle=True` if you created the file. |
| `HENotAvailable` | The HE binaries are not built. See [Building HE Binaries](building-he-binaries.md). |
| CUDA errors on a machine without a GPU | Pass `device="cpu"` to `Guard(...)`, `Guard.load(...)` and `extract_states(...)`. |
| Every prompt is rejected | The domain set is too narrow, or the model differs from the training model. Add varied domain prompts and check the model name. |
| Every prompt is accepted | The contrast set is too narrow. Add varied contrast prompts. See section 8. |
| Scores differ between `check()` and `protect()` | The guard was trained with `pooling="mean"`. `protect()` reads the last token. Retrain with `pooling="last_token"`. |

For anything else, open an issue at https://github.com/bdas-sec/statelens/issues.
