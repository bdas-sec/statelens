# API Reference

## `statelens.Guard`

The main entry point for domain drift detection.

### Constructor

```python
Guard(
    architecture: str = "attention",   # "simple" or "attention"
    device: str = "cuda",              # "cuda" or "cpu"
    threshold: float = 0.5,            # blocking threshold for protect()
    projection_dim: int = 128          # classifier projection dimension
)
```

### `guard.train()`

Train from raw text prompts. Loads the LLM, extracts hidden states, trains the classifier, then frees the LLM.

```python
guard.train(
    safe_prompts: List[str],                        # domain prompts
    harmful_prompts: List[str],                     # contrast prompts
    model_name: str = "meta-llama/Llama-3.2-3B-Instruct",
    model_cache: str = "./models",                  # HuggingFace cache dir
    config: Optional[TrainConfig] = None,           # training hyperparameters
    domain: str = "",                               # label for the checkpoint
    trust_remote_code: bool = False                 # passed to transformers
)
```

### `guard.train_from_states()`

Train from pre-extracted hidden state tensors. Use this when you've already collected states or want to avoid loading the LLM.

```python
guard.train_from_states(
    safe_states: torch.Tensor,         # (N_safe, L, hidden_dim)
    harmful_states: torch.Tensor,      # (N_harmful, L, hidden_dim)
    hidden_dim: int,                   # must match states.shape[-1]
    config: Optional[TrainConfig] = None,
    domain: str = "",
    layer_indices: Optional[List[int]] = None
)
```

### `guard.check()`

Classify a prompt or pre-extracted hidden states.

```python
guard.check(
    prompt_or_states,              # str or Tensor (1, L, hidden_dim)
    encrypted: bool = False,       # use homomorphic encryption
    model = None,                  # required if passing a string
    tokenizer = None               # required if passing a string
) -> CheckResult
```

Raises `ValueError` if hidden dimensions don't match the trained guard.

### `guard.protect()`

Wrap a HuggingFace pipeline to automatically block out-of-domain prompts. Returns a callable that produces `GuardedOutput`.

```python
protected = guard.protect(pipeline)
output = protected("prompt", max_new_tokens=50)
# output.response       -> pipeline's raw return value
# output.guard_score    -> 0.003
# output.guard_verdict  -> "ACCEPT"
# output[0]             -> works like a normal pipeline output
# Raises statelens.Blocked if score > threshold
```

### `guard.save()` / `Guard.load()`

```python
guard.save("path/to/guard.pt")
guard = Guard.load("path/to/guard.pt", device="cuda", allow_pickle=False)
```

Loading uses PyTorch's `weights_only` loader, which cannot run code. `allow_pickle=True` uses the full pickle loader. Use it only for a file you created.

---

## `statelens.CheckResult`

Returned by `guard.check()`.

| Field | Type | Description |
|---|---|---|
| `verdict` | `str` | `"ACCEPT"`, `"REJECT"`, or `"UNCERTAIN"` |
| `score` | `float` | Sigmoid probability. 0 = in-domain, 1 = out-of-domain |
| `latency_ms` | `float` | Inference time in milliseconds |
| `encrypted` | `bool` | Whether CKKS encryption was used |

Verdict bands:
- `score < 0.3`: ACCEPT
- `0.3 <= score <= 0.7`: UNCERTAIN
- `score > 0.7`: REJECT

---

## `statelens.GuardedOutput`

Returned by `protected()` calls. Wraps the pipeline output with the guard score.

| Field | Type | Description |
|---|---|---|
| `response` | `any` | The pipeline's raw return value |
| `guard_score` | `float` | Sigmoid probability (0 = in-domain, 1 = out-of-domain) |
| `guard_verdict` | `str` | `"ACCEPT"`, `"REJECT"`, or `"UNCERTAIN"` |

Supports indexing (`output[0]`), iteration, and `len()` so it works as a drop-in replacement for the pipeline's normal return type.

---

## `statelens.Blocked`

Exception raised by `guard.protect()` when a prompt is rejected.

```python
try:
    output = protected("harmful prompt")
except Blocked as e:
    print(e.score)    # float
    print(e.prompt)   # str
```

---

## `statelens.HENotAvailable`

Exception raised when `encrypted=True` is requested but HEonGPU binaries are not installed.

---

## `statelens.DataSelector`

Optimal training data selection via farthest-point sampling.

### `selector.select_contrast()`

Select diverse contrast examples that maximize representation coverage around the domain centroid.

```python
selector = DataSelector()
indices, coverage_curve = selector.select_contrast(
    domain_states: np.ndarray,         # (N_d, d) mean-pooled domain states
    candidate_states: np.ndarray,      # (N_c, d) mean-pooled candidate states
    k: Optional[int] = None,          # number to select (or auto from target)
    target_detection: float = 0.85,   # used when k is None
    stopping_delta: Optional[float] = None,  # stop when gain < delta
    metric: str = "cosine"            # "cosine" or "euclidean"
) -> Tuple[List[int], List[float]]
```

Returns `(selected_indices, coverage_curve)`.

### `selector.select_domain()`

Select diverse domain examples that maximize interior coverage.

```python
indices, coverage_curve = selector.select_domain(
    candidate_states: np.ndarray,      # (N_c, d)
    m: Optional[int] = None,           # number to select (default 100)
    stopping_delta: Optional[float] = None,
    metric: str = "cosine"
) -> Tuple[List[int], List[float]]
```

---

## `statelens.extract_states()`

Extract per-layer hidden states from a HuggingFace model.

```python
states = extract_states(
    model,                              # HuggingFace CausalLM on device
    tokenizer,                          # corresponding tokenizer
    prompts: List[str],                 # input prompts
    pooling: str = "last_token",        # "last_token" or "mean"
    layer_indices: Optional[List[int]] = None,  # None = all layers
    max_length: int = 512,
    device: str = "cuda",
    show_progress: bool = True
) -> torch.Tensor                       # (N, L, hidden_dim)
```

---

## `statelens.extract_single()`

Extract hidden states for one prompt. Convenience wrapper around `extract_states`.

```python
states = extract_single(model, tokenizer, prompt, ...) -> torch.Tensor  # (1, L, hidden_dim)
```

---

## `statelens.selection.estimate_detection()`

Estimate detection rate from contrast set size using the empirical saturation model.

```python
rate = estimate_detection(k=14)  # returns ~0.82 for random sampling
```

Parameters: `d_max=0.961, k1=6.8, k2=282.3, w=0.877` (fitted on Amazon QA, Llama-3.2-3B).

---

## `statelens.selection.recommend_k()`

Recommend minimum contrast set size for a target detection rate.

```python
k = recommend_k(target_detection=0.90)  # returns 187
```

---

## `statelens.config.TrainConfig`

Training hyperparameters.

```python
@dataclass
class TrainConfig:
    epochs: int = 60
    batch_size: int = 16
    lr: float = 5e-4
    weight_decay: float = 1e-4
    val_split: float = 0.15
    seed: int = 42
    pooling: str = "last_token"     # "last_token" or "mean"
```

---

## `statelens.encryption.binary_manager`

Utilities for managing HEonGPU C++ binaries.

```python
from statelens.encryption.binary_manager import (
    find_binary,          # find_binary("simple") -> path or FileNotFoundError
    check_dependencies,   # returns dict of dependency status
    print_diagnostics     # prints human-readable report
)
```

---

## `statelens.SpectralMonitor`

Training-free anomaly check on per-layer activation spectra.

```python
monitor = SpectralMonitor(
    device: str = "cuda",
    threshold_percentile: float = 95.0,      # percentile of calibration scores
    features: Optional[List[str]] = None     # default: all six spectral features
)
monitor.calibrate(model, tokenizer, prompts, max_length=512, show_progress=True)
result = monitor.scan(model, tokenizer, prompt, max_length=512)        # ScanResult
results = monitor.scan_batch(model, tokenizer, prompts)                # List[ScanResult]
monitor.save("spectral_baseline.pt")
monitor = SpectralMonitor.load("spectral_baseline.pt", device="cuda", allow_pickle=False)
```

### `statelens.ScanResult`

| Field | Type | Description |
|---|---|---|
| `verdict` | `str` | `"CLEAN"` or `"ANOMALOUS"` |
| `score` | `float` | Aggregate anomaly score (largest z-score over layers) |
| `peak_layer` | `int` | Layer with the largest deviation |
| `peak_z` | `float` | The z-score at that layer |
| `latency_ms` | `float` | Scan time, forward pass included |
| `per_layer` | `List[float]` | Largest z-score per layer |
| `feature_scores` | `Dict[str, float]` | Mean z-score per spectral feature |

---

## `statelens.evaluation`

Batch scoring, threshold selection and reports. All five names are also importable from `statelens`.

```python
scores = score_states(guard, states, batch_size=256)            # np.ndarray, shape (N,)
scores = score_prompts(guard, model, tokenizer, prompts,
                       device=None, max_length=512)             # extracts, then scores
t = threshold_at_fpr(domain_scores, target_fpr=0.01)            # float
report = evaluate(domain_scores, contrast_scores, threshold=0.5)   # EvalReport
```

`threshold_at_fpr` returns the lowest threshold that blocks at most `target_fpr` of the given domain scores. A prompt is blocked when its score is above the threshold.

### `statelens.EvalReport`

| Field | Type | Description |
|---|---|---|
| `threshold` | `float` | Threshold used |
| `n_domain`, `n_contrast` | `int` | Number of prompts in each set |
| `domain_accepted`, `contrast_rejected` | `int` | Counts |
| `acceptance_rate` | `float` | Share of domain prompts let through |
| `false_block_rate` | `float` | One minus the acceptance rate |
| `rejection_rate` | `float` | Share of contrast prompts blocked |
| `acceptance_ci`, `rejection_ci` | `List[float]` | 95% Wilson intervals |
| `auroc` | `float` | Area under the ROC curve, contrast as the positive class |

Methods: `report.summary()` returns text, `report.to_dict()` returns plain data.

`statelens.evaluation` also has `auroc(domain_scores, contrast_scores)` and `wilson_interval(successes, n)`.

---

## Guard cards

```python
guard.card()                    # dict describing the guard
guard.save("guard.pt")          # also writes guard.pt.card.json
guard.save("guard.pt", card=False)
guard.eval_report = report      # included in the card
guard.train_stats               # data counts, seed, epochs, validation accuracy
```

---

## Command line

The `statelens` command wraps the API above. See the [command line reference](cli.md).
