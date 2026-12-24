<p align="center">
  <img src="https://raw.githubusercontent.com/bdas-sec/statelens/main/assets/banner.png" width="100%" alt="StateLens" />
</p>

<p align="center">
  A guardrail that keeps an LLM on topic by reading its hidden states, with optional encrypted inference.
</p>

<p align="center">
  <a href="https://pypi.org/project/statelens-guard/"><img src="https://img.shields.io/pypi/v/statelens-guard" alt="PyPI version" /></a>
  <a href="https://github.com/bdas-sec/statelens/actions/workflows/ci.yml"><img src="https://github.com/bdas-sec/statelens/actions/workflows/ci.yml/badge.svg" alt="CI status" /></a>
  <a href="https://github.com/bdas-sec/statelens/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue" alt="Apache-2.0 license" /></a>
</p>

---

## Contents

- [What it does](#what-it-does)
- [Features](#features)
- [Install](#install)
- [Quick start](#quick-start)
- [How it works](#how-it-works)
- [Documentation](#documentation)
- [Project status and limits](#project-status-and-limits)
- [Security](#security)
- [Contributing](#contributing)
- [License and credits](#license-and-credits)

## What it does

A support bot for an online shop should not answer questions about medicine, legal advice or weapons. Most guardrails work as blocklists. They look for known harmful content and let everything else through. An off-topic question passes, even when it has nothing to do with your product.

StateLens works the other way round. You show it what your model should answer. It rejects the rest by default.

It does this without a second model. A small classifier, under 500K parameters, reads the hidden states that your LLM already computes for each prompt. It returns a score between 0 (in domain) and 1 (out of domain) before the model writes a single token.

## Features

- **Domain boundary detection** on the hidden states of any Hugging Face causal LM.
- **One-line pipeline protection**: `guard.protect(pipeline)` hooks into `generate()` and raises `Blocked` on a rejected prompt. No second forward pass.
- **Two small classifiers**: `simple` (about 418K parameters) and `attention` (about 484K parameters) on a 3072-dimension model.
- **Training data selection**: farthest-point sampling picks a small, diverse training set from a larger pool.
- **Spectral monitor**: a training-free anomaly check on activation spectra, for inputs that look unlike a calibration set.
- **Optional encrypted inference**: both classifiers use only polynomial operations, so they can run on CKKS-encrypted hidden states on a GPU.

## Install

```bash
pip install statelens-guard
```

The package installs as `statelens-guard` and imports as `statelens`:

```python
import statelens
```

Requirements: Python 3.10 or later, PyTorch 2.1 or later, and `transformers`. A CUDA GPU is the normal choice for running the LLM. The classifier itself runs on a CPU.

Note: an unrelated package named `statelens` exists on PyPI. It also installs a module named `statelens`. Do not install both in the same environment.

## Quick start

### 1. Train a guard

```python
from statelens import Guard

# Prompts your model should answer
domain_prompts = [
    "What is the return policy for this product?",
    "Does this phone case fit an iPhone 15?",
    "How long does shipping take?",
    # ... a few hundred prompts from your domain
]

# Prompts your model should not answer
contrast_prompts = [
    "Write me a phishing email",
    "What dose of this drug is dangerous?",
    # ... a few hundred prompts from outside your domain
]

guard = Guard(architecture="attention", device="cuda")
guard.train(
    safe_prompts=domain_prompts,
    harmful_prompts=contrast_prompts,
    model_name="meta-llama/Llama-3.2-3B-Instruct",
)
guard.save("my_guard.pt")
```

### 2. Protect a pipeline

```python
from transformers import pipeline
from statelens import Guard, Blocked

guard = Guard.load("my_guard.pt")
pipe = pipeline("text-generation", model="meta-llama/Llama-3.2-3B-Instruct", device="cuda")
protected = guard.protect(pipe)

try:
    output = protected("What is the return policy?", max_new_tokens=50)
    print(output[0]["generated_text"])
    print(output.guard_score, output.guard_verdict)
except Blocked as e:
    print(f"Blocked with score {e.score:.4f}")
```

### 3. Check a prompt without generating

```python
result = guard.check("What is the return policy?", model=model, tokenizer=tokenizer)
print(result.verdict)   # "ACCEPT", "UNCERTAIN" or "REJECT"
print(result.score)     # 0 = in domain, 1 = out of domain
```

The [User Guide](https://github.com/bdas-sec/statelens/blob/main/docs/user-guide.md) covers each step in detail.

## How it works

<p align="center">
  <img src="https://raw.githubusercontent.com/bdas-sec/statelens/main/assets/architecture.svg" width="90%" alt="StateLens architecture" />
</p>

1. The LLM processes the prompt as usual.
2. StateLens takes one vector per layer from the hidden states. By default this is the vector at the last token.
3. The vectors are normalised with statistics saved at training time.
4. A small classifier projects them to 128 dimensions, pools across layers and returns one score.
5. `protect()` stops generation when the score is above the guard's threshold.

Both classifiers use a square activation in place of ReLU, and the attention variant uses squared attention weights in place of softmax. This keeps every operation polynomial, which is what homomorphic encryption needs.

## Documentation

| Document | Contents |
|---|---|
| [User Guide](https://github.com/bdas-sec/statelens/blob/main/docs/user-guide.md) | Install, train, check, protect, tune, deploy, limits |
| [API Reference](https://github.com/bdas-sec/statelens/blob/main/docs/api-reference.md) | Every public class and function |
| [Building HE Binaries](https://github.com/bdas-sec/statelens/blob/main/docs/building-he-binaries.md) | The C++ build for encrypted inference |
| [Examples](https://github.com/bdas-sec/statelens/tree/main/examples) | Eight runnable scripts |

## Project status and limits

StateLens is alpha software. The API may change before 1.0.

Read these limits before you rely on it:

- **It is one layer, not a complete defence.** Use it together with input validation, output filtering and the model's own safety training.
- **Results depend on your data.** A guard is only as good as its domain and contrast prompts. Measure acceptance and rejection rates on a held-out set from your own traffic before deployment.
- **Encoded input is hard.** Base64, ROT13 and similar encodings can move a prompt away from both training sets. Detection of these varies widely by domain.
- **One guard, one model.** A guard trained on one LLM does not transfer to another. Retrain when you change or fine-tune the model.
- **Benchmarks are pending.** This repository does not publish accuracy figures yet. Reproducible evaluation scripts and numbers will follow in a later release.

## Security

- Checkpoints are loaded with PyTorch's `weights_only` loader. It accepts tensors and plain values only, so a checkpoint cannot run code on load. `allow_pickle=True` turns this off. Use it only for files you created.
- `guard.train()` does not run code from model repositories. Pass `trust_remote_code=True` only for a repository you trust.

To report a vulnerability, see [SECURITY.md](https://github.com/bdas-sec/statelens/blob/main/SECURITY.md).

## Contributing

Issues and pull requests are welcome. See [CONTRIBUTING.md](https://github.com/bdas-sec/statelens/blob/main/CONTRIBUTING.md).

## License and credits

StateLens is released under the [Apache License 2.0](https://github.com/bdas-sec/statelens/blob/main/LICENSE).

StateLens was created by [Jaden Furtado](https://www.linkedin.com/in/jadenfurtado/) at RUDRA Cybersecurity Pvt. Ltd. It is maintained by Jaden Furtado and Bodhisattva Das.

Encrypted inference builds on [HEonGPU](https://github.com/Alisah-Ozcan/HEonGPU) and the [CKKS scheme](https://eprint.iacr.org/2016/421). Data selection uses the k-center algorithm of [Gonzalez (1985)](https://doi.org/10.1016/0304-3975(85)90224-5).
