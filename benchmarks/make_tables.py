#!/usr/bin/env python3
"""Turn results/*.json into a Markdown table and, optionally, LaTeX tables.

    python make_tables.py                      # prints Markdown
    python make_tables.py --tex-dir DIR        # also writes results.tex, auroc.tex, numbers.tex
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
TEX_HEAD = {"accept/test_domain": "Dom.", "accept/test_domain_unseen_intent": "Dom.\\ UI",
            "reject/test_offtopic": "Off.", "reject/test_harmful": "Harm.",
            "reject/test_offtopic_unseen_source": "Off.\\ US",
            "reject/test_harmful_unseen_source": "Harm.\\ US"}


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


def tex_table(rows, cols, scale, digits, heads):
    lines = ["\\begin{tabular}{@{}l" + "r" * len(cols) + "@{}}", "\\toprule",
             "Method & " + " & ".join(heads[k] for k, _ in cols) + " \\\\", "\\midrule"]
    last = None
    for name, kind, mean, std in rows:
        if last == "text" and kind == "guard":
            lines.append("\\midrule")
        last = kind
        short = (name.replace(" + logistic regression", "").replace(" embeddings", "")
                 .replace(", simple", " S").replace(", attention", " A"))
        cells = []
        for k, _ in cols:
            if std is None:
                cells.append(f"{mean[k] * scale:.{digits}f}")
            else:
                cells.append(f"{mean[k] * scale:.{digits}f}\\,{{\\scriptsize$\\pm${std[k] * scale:.{digits}f}}}")
        lines.append(short + " & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(HERE / "results"))
    ap.add_argument("--tex-dir")
    args = ap.parse_args()
    rows = load(Path(args.results))

    print("Rates in percent. Guard rows are mean ± standard deviation over 5 seeds.\n")
    print(markdown(rows, RATE_COLS, 100, 1))
    print("\nAUROC against the domain test split.\n")
    print(markdown(rows, AUROC_COLS, 1, 3))

    if args.tex_dir:
        d = Path(args.tex_dir)
        (d / "results.tex").write_text(tex_table(rows, RATE_COLS, 100, 1, TEX_HEAD))
        auroc_heads = {"auroc/test_offtopic": "Off.", "auroc/test_harmful": "Harm.",
                       "auroc/test_offtopic_unseen_source": "Off.\\ US",
                       "auroc/test_harmful_unseen_source": "Harm.\\ US"}
        (d / "auroc.tex").write_text(tex_table(rows, AUROC_COLS, 1, 3, auroc_heads))


if __name__ == "__main__":
    main()
