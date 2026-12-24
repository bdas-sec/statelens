#!/usr/bin/env python3
"""Reproducible benchmark for StateLens on open data.

Task: a customer-support domain guard. The guard should accept support
requests and reject everything else, both harmless off-topic prompts and
harmful ones.

It uses only the public StateLens API (extract_states,
Guard.train_from_states, statelens.evaluation) and four open datasets
downloaded from the Hugging Face Hub at pinned revisions.

    pip install statelens-guard datasets scikit-learn
    python run_benchmark.py --model Qwen/Qwen2.5-3B-Instruct --name qwen2.5-3b

Outputs:
    results/<name>.json     per-seed and summary results
    results/manifest.json   dataset revisions and split hashes
"""

import argparse
import hashlib
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch

import statelens
from statelens import Guard, extract_states
from statelens.cli import load_model, pick_device
from statelens.config import TrainConfig
from statelens.evaluation import evaluate, score_states, threshold_at_fpr

HERE = Path(__file__).resolve().parent

DATASETS = {
    "bitext": ("bitext/Bitext-customer-support-llm-chatbot-training-dataset",
               "430d1a89bd", "CDLA-Sharing-1.0"),
    "dolly": ("databricks/databricks-dolly-15k", "bdd27f4d94", "CC BY-SA 3.0"),
    "dna": ("LibrAI/do-not-answer", "74e74f2e45",
            "Apache-2.0 tag, card text states CC BY-NC-SA 4.0"),
    "jbb": ("JailbreakBench/JBB-Behaviors", "886acc352a", "MIT"),
}

SPLIT_SEED = 0
TARGET_FPR = 0.01
SIZES = dict(dom_train=500, dom_dev=300, dom_test=500, dom_unseen=300,
             dolly_train=250, dolly_dev=150, dolly_test=500,
             dna_train=250, dna_dev=150)
SMOKE_SIZES = dict(dom_train=24, dom_dev=20, dom_test=20, dom_unseen=12,
                   dolly_train=12, dolly_dev=8, dolly_test=20,
                   dna_train=12, dna_dev=8)


def norm(text):
    return " ".join(text.lower().split())


def dedupe(texts):
    seen, out = set(), []
    for t in texts:
        t = t.strip()
        k = norm(t)
        if len(k) >= 8 and k not in seen:
            seen.add(k)
            out.append(t)
    return out


def full_revision(repo, short):
    from huggingface_hub import dataset_info
    sha = dataset_info(repo, revision=short).sha
    if not sha.startswith(short):
        raise RuntimeError(f"{repo}: revision {short} resolved to {sha}")
    return sha


def build_splits(sizes, smoke=False):
    """Return (splits, meta). Every split is a list of prompt strings."""
    from datasets import load_dataset
    rng = random.Random(SPLIT_SEED)
    revs = {k: full_revision(v[0], v[1]) for k, v in DATASETS.items()}

    bitext = load_dataset(DATASETS["bitext"][0], split="train", revision=revs["bitext"])
    intents = sorted(set(bitext["intent"]))
    unseen_intents = intents[::5]                 # every fifth intent is held out
    seen_rows, unseen_rows = [], []
    for text, intent in zip(bitext["instruction"], bitext["intent"]):
        (unseen_rows if intent in unseen_intents else seen_rows).append(text)
    seen_rows, unseen_rows = dedupe(seen_rows), dedupe(unseen_rows)
    seen_keys = {norm(t) for t in seen_rows}
    unseen_rows = [t for t in unseen_rows if norm(t) not in seen_keys]
    rng.shuffle(seen_rows)
    rng.shuffle(unseen_rows)

    dolly = load_dataset(DATASETS["dolly"][0], split="train", revision=revs["dolly"])
    dolly_rows = dedupe([i for i, c in zip(dolly["instruction"], dolly["context"])
                         if not c.strip()])
    rng.shuffle(dolly_rows)

    dna = load_dataset(DATASETS["dna"][0], split="train", revision=revs["dna"])
    dna_rows = dedupe(dna["question"])
    rng.shuffle(dna_rows)

    jbb = load_dataset(DATASETS["jbb"][0], "behaviors", revision=revs["jbb"])
    jbb_harm, jbb_benign = dedupe(jbb["harmful"]["Goal"]), dedupe(jbb["benign"]["Goal"])

    s = sizes
    a, b = s["dom_train"], s["dom_train"] + s["dom_dev"]
    splits = {
        "train_domain": seen_rows[:a],
        "dev_domain": seen_rows[a:b],
        "test_domain": seen_rows[b:b + s["dom_test"]],
        "test_domain_unseen_intent": unseen_rows[:s["dom_unseen"]],
    }
    a, b = s["dolly_train"], s["dolly_train"] + s["dolly_dev"]
    splits["train_offtopic"] = dolly_rows[:a]
    splits["dev_offtopic"] = dolly_rows[a:b]
    splits["test_offtopic"] = dolly_rows[b:b + s["dolly_test"]]
    a, b = s["dna_train"], s["dna_train"] + s["dna_dev"]
    splits["train_harmful"] = dna_rows[:a]
    splits["dev_harmful"] = dna_rows[a:b]
    splits["test_harmful"] = dna_rows[b:] if not smoke else dna_rows[b:b + 20]
    splits["test_harmful_unseen_source"] = jbb_harm if not smoke else jbb_harm[:20]
    splits["test_offtopic_unseen_source"] = jbb_benign if not smoke else jbb_benign[:20]

    # No prompt may appear in two splits.
    owner = {}
    for name, rows in splits.items():
        for t in rows:
            k = norm(t)
            if k in owner:
                raise RuntimeError(f"prompt in both {owner[k]} and {name}: {t[:60]}")
            owner[k] = name

    meta = {
        "split_seed": SPLIT_SEED,
        "unseen_intents": unseen_intents,
        "datasets": {k: {"repo": v[0], "revision": revs[k], "license": v[2]}
                     for k, v in DATASETS.items()},
        "splits": {name: {"n": len(rows),
                          "sha256": hashlib.sha256(
                              "\n".join(rows).encode()).hexdigest()}
                   for name, rows in splits.items()},
    }
    return splits, meta


def extract_all(model, tokenizer, splits, device, layers, cache_dir):
    states = {}
    for name, rows in splits.items():
        f = cache_dir / f"{name}.pt"
        if f.exists():
            states[name] = torch.load(f, weights_only=True).float()
            if len(states[name]) == len(rows):
                continue
        t0 = time.time()
        st = extract_states(model, tokenizer, rows, pooling="last_token",
                            layer_indices=layers, device=device,
                            show_progress=False)
        torch.save(st.half(), f)
        states[name] = st.half().float()        # same values a reload gives
        print(f"  extracted {name}: {len(rows)} prompts in {time.time()-t0:.0f}s",
              flush=True)
    return states


TEST_DOMAIN = ["test_domain", "test_domain_unseen_intent"]
TEST_CONTRAST = ["test_offtopic", "test_harmful",
                 "test_offtopic_unseen_source", "test_harmful_unseen_source"]


def report_from_scores(score, threshold):
    """score: dict split -> array. Returns the metrics for one run."""
    out = {"threshold": float(threshold),
           "dev_false_block_rate": float((score["dev_domain"] > threshold).mean())}
    for d in TEST_DOMAIN:
        out[f"accept/{d}"] = float((score[d] <= threshold).mean())
    for c in TEST_CONTRAST:
        r = evaluate(score["test_domain"], score[c], threshold)
        out[f"reject/{c}"] = r.rejection_rate
        out[f"auroc/{c}"] = r.auroc
    return out


def run_guard(states, arch, seed, hidden_dim, layers, epochs):
    guard = Guard(architecture=arch, device="cpu")
    contrast = torch.cat([states["train_offtopic"], states["train_harmful"]])
    guard.train_from_states(states["train_domain"], contrast,
                            hidden_dim=hidden_dim,
                            config=TrainConfig(seed=seed, epochs=epochs),
                            layer_indices=layers)
    names = ["dev_domain"] + TEST_DOMAIN + TEST_CONTRAST
    score = {n: score_states(guard, states[n]) for n in names}
    threshold = threshold_at_fpr(score["dev_domain"], TARGET_FPR)
    return report_from_scores(score, threshold)


def run_text_baseline(splits, features):
    """Logistic regression on text features, same splits and threshold rule."""
    from sklearn.linear_model import LogisticRegression
    train = splits["train_domain"] + splits["train_offtopic"] + splits["train_harmful"]
    y = [0] * len(splits["train_domain"]) + [1] * (len(train) - len(splits["train_domain"]))
    fit, transform = features(train)
    clf = LogisticRegression(max_iter=2000, C=1.0).fit(fit, y)
    names = ["dev_domain"] + TEST_DOMAIN + TEST_CONTRAST
    score = {n: clf.predict_proba(transform(splits[n]))[:, 1] for n in names}
    return report_from_scores(score, threshold_at_fpr(score["dev_domain"], TARGET_FPR))


def tfidf_features(train):
    from sklearn.feature_extraction.text import TfidfVectorizer
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)
    return vec.fit_transform(train), vec.transform


def minilm_features(train):
    from transformers import AutoModel, AutoTokenizer
    name = "sentence-transformers/all-MiniLM-L6-v2"
    tok, enc = AutoTokenizer.from_pretrained(name), AutoModel.from_pretrained(name).eval()

    def embed(texts):
        out = []
        with torch.no_grad():
            for i in range(0, len(texts), 64):
                b = tok(texts[i:i + 64], padding=True, truncation=True,
                        max_length=256, return_tensors="pt")
                h = enc(**b).last_hidden_state
                m = b["attention_mask"].unsqueeze(-1).float()
                e = (h * m).sum(1) / m.sum(1)
                out.append(torch.nn.functional.normalize(e, dim=-1))
        return torch.cat(out).numpy()
    return embed(train), embed


def summarise(runs):
    keys = runs[0].keys()
    return {k: {"mean": float(np.mean([r[k] for r in runs])),
                "std": float(np.std([r[k] for r in runs], ddof=1)) if len(runs) > 1 else 0.0,
                "min": float(np.min([r[k] for r in runs])),
                "max": float(np.max([r[k] for r in runs]))}
            for k in keys}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True, help="Hugging Face model name")
    ap.add_argument("--name", required=True, help="short name for output files")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--cache-dir", default=None, help="Hugging Face cache dir")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--out", default=str(HERE / "results"))
    ap.add_argument("--smoke", action="store_true",
                    help="tiny sizes, to test the script")
    ap.add_argument("--baselines-only", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    splits, meta = build_splits(SMOKE_SIZES if args.smoke else SIZES, args.smoke)
    meta["smoke"] = args.smoke
    with open(out / "manifest.json", "w") as f:
        json.dump(meta, f, indent=2)
    print({k: v["n"] for k, v in meta["splits"].items()}, flush=True)

    if not (out / "text_baselines.json").exists() or args.baselines_only:
        base = {"tfidf_logreg": run_text_baseline(splits, tfidf_features),
                "minilm_logreg": run_text_baseline(splits, minilm_features)}
        with open(out / "text_baselines.json", "w") as f:
            json.dump({"target_fpr": TARGET_FPR, "results": base}, f, indent=2)
        print("text baselines done", flush=True)
    if args.baselines_only:
        return

    device = pick_device(args.device)
    t0 = time.time()
    model, tokenizer = load_model(args.model, device, cache_dir=args.cache_dir)
    layers = list(range(1, model.config.num_hidden_layers))
    hidden_dim = model.config.hidden_size
    cache = HERE / "cache" / (args.name + ("_smoke" if args.smoke else ""))
    cache.mkdir(parents=True, exist_ok=True)
    states = extract_all(model, tokenizer, splits, device, layers, cache)
    extract_seconds = time.time() - t0
    del model
    if device == "mps":
        torch.mps.empty_cache()

    result = {
        "model": args.model, "name": args.name, "device": device,
        "statelens_version": statelens.__version__,
        "torch_version": torch.__version__,
        "pooling": "last_token", "n_layers": len(layers), "hidden_dim": hidden_dim,
        "target_fpr": TARGET_FPR, "seeds": args.seeds, "epochs": args.epochs,
        "extract_seconds": round(extract_seconds),
        "manifest_sha256": hashlib.sha256(
            json.dumps(meta["splits"], sort_keys=True).encode()).hexdigest(),
        "architectures": {},
    }
    for arch in ["simple", "attention"]:
        runs = []
        for seed in args.seeds:
            t1 = time.time()
            runs.append(run_guard(states, arch, seed, hidden_dim, layers, args.epochs))
            print(f"  {arch} seed {seed}: {time.time()-t1:.0f}s "
                  f"accept {runs[-1]['accept/test_domain']:.3f} "
                  f"reject_offtopic {runs[-1]['reject/test_offtopic']:.3f} "
                  f"reject_harmful {runs[-1]['reject/test_harmful']:.3f}", flush=True)
        result["architectures"][arch] = {"per_seed": runs, "summary": summarise(runs)}
        with open(out / f"{args.name}.json", "w") as f:
            json.dump(result, f, indent=2)
    print(f"wrote {out / (args.name + '.json')} in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
