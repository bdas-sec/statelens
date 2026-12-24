# Contributing to StateLens

Thank you for your interest. Issues and pull requests are welcome.

## Set up

```bash
git clone https://github.com/bdas-sec/statelens.git
cd statelens
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

The tests download a tiny random model from Hugging Face and run on a CPU.

## Pull requests

1. Open an issue first for anything larger than a small fix.
2. Create a branch from `main`.
3. Add or update a test for every behaviour change.
4. Run `pytest` before you push.
5. Describe what changed and why in the pull request.

## Evaluation claims

Do not add accuracy or detection figures to the docs without the script and data split that produce them. Train and test prompts must not overlap.

## Writing style

Docs use short, direct sentences. Do not use em dashes or semicolons in prose. Use a hyphen, a colon or a comma.

## Security issues

Do not report vulnerabilities in public issues. See [SECURITY.md](SECURITY.md).

## Sign your work (DCO)

This project uses the [Developer Certificate of Origin](https://developercertificate.org/). It is a statement that you wrote the change or have the right to submit it. Add a sign-off line to each commit:

```bash
git commit -s -m "Fix threshold rounding"
```

This adds `Signed-off-by: Your Name <you@example.com>` to the commit message.

## License

By contributing, you agree that your contribution is licensed under the Apache License 2.0.
