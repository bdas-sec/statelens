#!/usr/bin/env python3
"""Turn results/*.json into Markdown tables.

    python make_tables.py
"""

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODELS = [("qwen2.5-3b", "Qwen2.5-3B"), ("llama-3.2-3b", "Llama-3.2-3B"),
          ("gemma-2-2b", "Gemma-2-2B")]
RATE_COLS = [("accept/test_domain", "Accept: domain"),
             ("accept/test_domain_unseen_intent", "Accept: unseen intents"),
             ("reject/test_offtopic", "Reject: off-topic"),
             ("reject/test_harmful", "Reject: harmful"),
             ("reject/test_offtopic_unseen_source", "Reject: off-topic, unseen source"),
             ("reject/test_harmful_unseen_source", "Reject: harmful, unseen source")]
AUROC_COLS = [("auroc/test_offtopic", "Off-topic"), ("auroc/test_harmful", "Harmful"),
              ("auroc/test_offtopic_unseen_source", "Off-topic, unseen source"),
              ("auroc/test_harmful_unseen_source", "Harmful, unseen source")]


def load(results):
    base = json.load(open(results / "text_baselines.json"))["results"]
    rows = [("TF-IDF + logistic regression", "text", base["tfidf_logreg"], None),
            ("MiniLM embeddings + logistic regression", "text", base["minilm_logreg"], None)]
    for key, label in MODELS:
        f = results / f"{key}.json"
        if not f.exists():
            continue
        r = json.load(open(f))
        for arch in ["simple", "attention"]:
            s = r["architectures"][arch]["summary"]
            rows.append((f"{label}, {arch}", "guard",
                         {k: v["mean"] for k, v in s.items()},
                         {k: v["std"] for k, v in s.items()}))
    return rows


def cell(mean, std, scale, digits, pm):
    if std is None:
        return f"{mean * scale:.{digits}f}"
    return f"{mean * scale:.{digits}f} {pm} {std * scale:.{digits}f}"


def markdown(rows, cols, scale, digits):
    out = ["| Method | " + " | ".join(c[1] for c in cols) + " |",
           "|---|" + "---|" * len(cols)]
    for name, _, mean, std in rows:
        out.append(f"| {name} | " + " | ".join(
            cell(mean[k], std[k] if std else None, scale, digits, "±") for k, _ in cols) + " |")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(HERE / "results"))
    args = ap.parse_args()
    rows = load(Path(args.results))

    print("Rates in percent. Guard rows are mean ± standard deviation over 5 seeds.\n")
    print(markdown(rows, RATE_COLS, 100, 1))
    print("\nAUROC against the domain test split.\n")
    print(markdown(rows, AUROC_COLS, 1, 3))


if __name__ == "__main__":
    main()
