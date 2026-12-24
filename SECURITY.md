# Security Policy

## Report a vulnerability

Please do not open a public issue for a security problem.

Use GitHub's private reporting form: https://github.com/bdas-sec/statelens/security/advisories/new

Include the version, a description of the problem and steps to reproduce it. We aim to reply within 7 days.

## Scope

In scope:

- Code execution, file access or data exposure caused by the `statelens` package.
- Flaws in the encrypted inference path that expose hidden states or classifier weights.

Out of scope:

- Prompts that a trained guard scores wrongly. A guard is a statistical classifier and will make errors. Report these as normal issues. They help us improve the documentation and tests.

## Known design limits

- `Guard.load()` and `SpectralMonitor.load()` use PyTorch's `weights_only` loader by default. The `allow_pickle=True` option uses the full pickle loader and can run code from the file. Use it only for files you created.
- `guard.train()` runs code from a model repository only when you pass `trust_remote_code=True`.
- Version 0.1.0 loaded checkpoints with pickle and always set `trust_remote_code=True`. Upgrade to 0.2.0 or later.
