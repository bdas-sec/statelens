# Command line reference

`pip install statelens-guard` adds a `statelens` command.

```bash
statelens --version
statelens <command> --help
```

## Prompt files

Every command reads prompts from files:

- `.txt`: one prompt per line. Blank lines are skipped.
- `.jsonl`: one JSON object per line with a `prompt` or `text` field.

Use `.jsonl` for prompts that contain line breaks.

## Common options

| Option | Meaning |
|---|---|
| `--model NAME` | Hugging Face model name or local path. Required. |
| `--device auto` | `auto`, `cuda`, `mps` or `cpu`. `auto` picks the best one available. |
| `--cache-dir DIR` | Hugging Face cache directory. |
| `--trust-remote-code` | Allow code from the model repository to run. Off by default. |
| `--quiet` | Hide progress lines. |

## `statelens train`

Train a guard from two prompt files.

```bash
statelens train --model YOUR_MODEL \
    --domain train_domain.txt --contrast train_contrast.txt \
    --dev-domain dev_domain.txt --target-fpr 0.01 \
    --out guard.pt
```

| Option | Default | Meaning |
|---|---|---|
| `--domain FILE` | required | Prompts the model should answer |
| `--contrast FILE` | required | Prompts it should not answer |
| `--out FILE` | required | Where to save the guard |
| `--architecture` | `attention` | `simple` or `attention` |
| `--pooling` | `last_token` | `last_token` or `mean` |
| `--epochs` | 60 | Training epochs |
| `--seed` | 42 | Random seed |
| `--threshold` | 0.5 | Blocking threshold, unless `--dev-domain` is given |
| `--dev-domain FILE` | none | Held-out domain prompts used to set the threshold |
| `--target-fpr` | 0.01 | Share of dev domain prompts that may be blocked |

Writes the checkpoint and `<out>.card.json`.

## `statelens evaluate`

Measure a guard on held-out prompts.

```bash
statelens evaluate --model YOUR_MODEL --guard guard.pt \
    --domain test_domain.txt --contrast test_contrast.txt --out report.json
```

| Option | Meaning |
|---|---|
| `--guard FILE` | The guard to evaluate. Required. |
| `--domain FILE` | Held-out domain prompts. Required. |
| `--contrast FILE` | Held-out contrast prompts. Required. |
| `--threshold X` | Use this threshold in place of the saved one |
| `--dev-domain FILE` | Set the threshold from these prompts |
| `--target-fpr` | Used with `--dev-domain`. Default 0.01. |
| `--out FILE` | Write the report as JSON |

Prints acceptance rate, rejection rate, 95% confidence intervals and AUROC.

## `statelens check`

Score one or more prompts.

```bash
statelens check --model YOUR_MODEL --guard guard.pt "Where is my order?"
statelens check --model YOUR_MODEL --guard guard.pt --file prompts.txt --json
```

| Option | Meaning |
|---|---|
| `--file FILE` | Score every prompt in a file |
| `--json` | Print one JSON object per prompt |
| `--exit-code` | Exit with status 1 if any prompt is blocked |

## `statelens select`

Pick a varied contrast set from a larger pool.

```bash
statelens select --model YOUR_MODEL --domain train_domain.txt \
    --pool contrast_pool.txt -k 200 --out train_contrast.jsonl
```

| Option | Meaning |
|---|---|
| `--domain FILE` | Domain prompts, used as the reference point |
| `--pool FILE` | Candidate contrast prompts |
| `-k N` | How many to select. Default 50. |
| `--out FILE` | Output file, in JSON Lines |
