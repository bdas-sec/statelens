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

- Checkpoints are loaded with PyTorch's pickle loader. Load only files you trust.
- `guard.train()` loads models with `trust_remote_code=True`. Use only model repositories you trust.
