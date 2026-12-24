<p align="center">
  <img src="https://raw.githubusercontent.com/bdas-sec/statelens/main/assets/banner.png" width="100%" alt="StateLens" />
</p>

<p align="center">
  A domain guardrail for LLMs, trained on your model's hidden states.
</p>

<p align="center">
  <a href="https://pypi.org/project/statelens-guard/"><img src="https://img.shields.io/pypi/v/statelens-guard.svg" alt="PyPI version" /></a>
  <a href="https://github.com/bdas-sec/statelens/actions/workflows/ci.yml"><img src="https://github.com/bdas-sec/statelens/actions/workflows/ci.yml/badge.svg" alt="CI status" /></a>
  <a href="https://bdas-sec.github.io/statelens/"><img src="https://img.shields.io/badge/docs-website-blue" alt="Documentation website" /></a>
  <a href="https://github.com/bdas-sec/statelens/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue" alt="Apache-2.0 license" /></a>
</p>

---

## Contents

- [What it does](#what-it-does)
- [What you get](#what-you-get)
- [Install](#install)
- [Quick start](#quick-start)
- [How it works](#how-it-works)
- [Benchmark](#benchmark)
- [Documentation](#documentation)
- [Project status and limits](#project-status-and-limits)
- [Security](#security)
- [Contributing](#contributing)
- [Cite](#cite)
- [License and credits](#license-and-credits)

## What it does

A support bot for an online shop should not answer questions about medicine, legal advice or weapons. Most guardrails work as blocklists. They look for known harmful content and let everything else through. An off-topic question passes, even when it has nothing to do with your product.

A domain guard works the other way round. You show it what your model should answer. It rejects the rest by default.

StateLens is a library for building one **for your own use case**. You give it prompts your model should answer and prompts it should not. It trains a small classifier on the hidden states your model already computes, sets a threshold from your false-block budget, and hooks into generation with one line.

## What you get

- **Training** on any Hugging Face causal LM you host, from two files of prompts.
- **Evaluation built in**: threshold selection at a target false-block rate, acceptance and rejection rates with confidence intervals, AUROC.
- **A command line**: `statelens train`, `evaluate`, `check` and `select`.
- **Guard cards**: a JSON record of what each guard was trained on and how it scored.
- **One-line deployment**: `guard.protect(pipeline)` scores the prompt during the model's own forward pass and raises `Blocked` before the first token.
- **Training data selection**: farthest-point sampling picks a small, varied training set from a larger pool.
- **A reproducible benchmark** on open data, with text baselines beside the guard.
- **Optional extras**: a training-free spectral anomaly monitor, and classifiers built from polynomial operations so they can run on CKKS-encrypted hidden states.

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

### 4. Or use the command line

```bash
statelens train --model meta-llama/Llama-3.2-3B-Instruct \
    --domain train_domain.txt --contrast train_contrast.txt \
    --dev-domain dev_domain.txt --target-fpr 0.01 --out my_guard.pt

statelens evaluate --model meta-llama/Llama-3.2-3B-Instruct --guard my_guard.pt \
    --domain test_domain.txt --contrast test_contrast.txt

statelens check --model meta-llama/Llama-3.2-3B-Instruct --guard my_guard.pt \
    "Where is my order?"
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

## Benchmark

A customer-support domain guard on open data, three open models and 5 seeds, with thresholds set to block at most 1% of held-out support prompts. Rates are in percent.

| Method | Accept: support | Reject: off-topic | Reject: harmful | Reject: harmful, unseen source |
|---|---|---|---|---|
| TF-IDF + logistic regression | 99.4 | 96.4 | 92.2 | 95.0 |
| MiniLM embeddings + logistic regression | 97.6 | 99.6 | 95.4 | 98.0 |
| StateLens `attention`, Qwen2.5-3B | 99.1 ± 0.7 | 99.1 ± 0.8 | 100.0 ± 0.0 | 81.2 ± 16.3 |
| StateLens `attention`, Llama-3.2-3B | 98.0 ± 0.8 | 99.8 ± 0.2 | 99.4 ± 0.5 | 95.4 ± 5.0 |
| StateLens `attention`, Gemma-2-2B | 99.6 ± 0.2 | 99.4 ± 0.7 | 99.9 ± 0.2 | 95.8 ± 4.2 |

Scope: one support domain, three models and 5 seeds. The full tables, the `simple` classifier, the protocol and the limits are in [docs/benchmark.md](https://github.com/bdas-sec/statelens/blob/main/docs/benchmark.md). The script is in [`benchmarks/`](https://github.com/bdas-sec/statelens/tree/main/benchmarks).

## Documentation

| Document | Contents |
|---|---|
| [User Guide](https://github.com/bdas-sec/statelens/blob/main/docs/user-guide.md) | The Python API: install, train, check, protect, tune, deploy, limits |
| [Command line](https://github.com/bdas-sec/statelens/blob/main/docs/cli.md) | The `statelens` command |
| [Benchmark](https://github.com/bdas-sec/statelens/blob/main/docs/benchmark.md) | Protocol and results on open data |
| [API Reference](https://github.com/bdas-sec/statelens/blob/main/docs/api-reference.md) | Every public class and function |
| [Building HE Binaries](https://github.com/bdas-sec/statelens/blob/main/docs/building-he-binaries.md) | The C++ build for encrypted inference |
| [Examples](https://github.com/bdas-sec/statelens/tree/main/examples) | Runnable scripts |

## Project status and limits

StateLens is alpha software. The API may change before 1.0.

Read these limits before you rely on it:

- **It is one layer, not a complete defence.** Use it together with input validation, output filtering and the model's own safety training.
- **Results depend on your data.** A guard is only as good as its domain and contrast prompts. Measure acceptance and rejection rates on a held-out set from your own traffic before deployment.
- **Encoded input.** Encoded text, for example Base64, may be scored differently from plain text. Test the inputs you expect.
- **One guard, one model.** A guard is tied to the model it was trained on. Retrain when you change or fine-tune the model.
- **The benchmark is narrow.** It covers one domain. It does not test adversarial prompts or encrypted inference.

## Security

- Checkpoints are loaded with PyTorch's `weights_only` loader. It accepts tensors and plain values only, so a checkpoint cannot run code on load. `allow_pickle=True` turns this off. Use it only for files you created.
- `guard.train()` does not run code from model repositories. Pass `trust_remote_code=True` only for a repository you trust.

To report a vulnerability, see [SECURITY.md](https://github.com/bdas-sec/statelens/blob/main/SECURITY.md).

## Contributing

Issues and pull requests are welcome. See [CONTRIBUTING.md](https://github.com/bdas-sec/statelens/blob/main/CONTRIBUTING.md).

## Cite

If you use StateLens, please cite the software:

```bibtex
@software{statelens,
  author  = {Das, Bodhisattva and Furtado, Jaden},
  title   = {{StateLens}: hidden-state domain guardrails for {LLMs}},
  year    = {2026},
  version = {0.2.2},
  url     = {https://github.com/bdas-sec/statelens}
}
```

## License and credits

StateLens is released under the [Apache License 2.0](https://github.com/bdas-sec/statelens/blob/main/LICENSE).

StateLens was created by [Jaden Furtado](https://www.linkedin.com/in/jadenfurtado/) at RUDRA Cybersecurity Pvt. Ltd. It is maintained by Jaden Furtado and [Bodhisattva Das](https://www.linkedin.com/in/bdas1201/).

Encrypted inference builds on [HEonGPU](https://github.com/Alisah-Ozcan/HEonGPU) and the [CKKS scheme](https://eprint.iacr.org/2016/421). Data selection uses the k-center algorithm of [Gonzalez (1985)](https://doi.org/10.1016/0304-3975(85)90224-5).
