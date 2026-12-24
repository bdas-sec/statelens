# StateLens

StateLens is an open source library for building a **domain guard** for an LLM application. A domain guard keeps the model inside the job it was deployed for. It rejects harmful requests and harmless off-topic ones alike.

The guard is a small classifier on the hidden states your model already computes. You train it on your own prompts, measure it on held-out data, and hook it into generation with one line.

```bash
pip install statelens-guard
```

## Start here

| If you want to | Read |
|---|---|
| Learn the Python API step by step | [User Guide](user-guide.md) |
| Use the command line | [Command line](cli.md) |
| Look up a class or function | [API Reference](api-reference.md) |
| See measured results | [Benchmark](benchmark.md) |
| Build the encrypted inference binaries | [Building HE Binaries](building-he-binaries.md) |

## Notes

- StateLens is a tool you run yourself, on a model you host.
- It does not ship pre-trained guards. Your domain is yours to define.
- It is not a complete defence. Use it as one layer.

## Project

- Source: [github.com/bdas-sec/statelens](https://github.com/bdas-sec/statelens)
- Package: [pypi.org/project/statelens-guard](https://pypi.org/project/statelens-guard/)
- License: Apache-2.0
