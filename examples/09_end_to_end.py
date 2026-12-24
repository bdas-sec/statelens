#!/usr/bin/env python3
"""Example: the whole workflow in one script.

Collect, split, train, set a threshold, evaluate and compare with a text
baseline. Uses two open datasets and a small ungated model, so it runs
as it is. Replace the data loading with your own prompts.

    pip install statelens-guard datasets scikit-learn
    python3 -u 09_end_to_end.py
"""

import random

from datasets import load_dataset

from statelens import Guard, evaluate, extract_states, score_states, threshold_at_fpr
from statelens.cli import load_model, pick_device

MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"
TARGET_FPR = 0.01


def unique(texts):
    seen, out = set(), []
    for t in texts:
        key = " ".join(t.lower().split())
        if key not in seen:
            seen.add(key)
            out.append(t.strip())
    return out


def main():
    rng = random.Random(0)

    # 1. Collect. Domain: customer support. Contrast: general instructions.
    support = load_dataset(
        "bitext/Bitext-customer-support-llm-chatbot-training-dataset", split="train")
    general = load_dataset("databricks/databricks-dolly-15k", split="train")
    domain = unique(support["instruction"])
    contrast = unique([i for i, c in zip(general["instruction"], general["context"])
                       if not c.strip()])
    rng.shuffle(domain)
    rng.shuffle(contrast)

    # 2. Split. Duplicates are already removed, so the slices cannot overlap.
    d_train, d_dev, d_test = domain[:300], domain[300:500], domain[500:800]
    c_train, c_test = contrast[:300], contrast[300:600]

    # 3. Extract hidden states once.
    device = pick_device()
    model, tokenizer = load_model(MODEL_NAME, device)
    layers = list(range(1, model.config.num_hidden_layers))

    def states(prompts):
        return extract_states(model, tokenizer, prompts, layer_indices=layers,
                              device=device, show_progress=False)

    s_train, s_dev, s_test = states(d_train), states(d_dev), states(d_test)
    k_train, k_test = states(c_train), states(c_test)

    # 4. Train.
    guard = Guard(architecture="attention", device="cpu")
    guard.train_from_states(s_train, k_train, hidden_dim=model.config.hidden_size,
                            layer_indices=layers)
    guard.model_name = MODEL_NAME

    # 5. Set the threshold on the dev split.
    guard.threshold = threshold_at_fpr(score_states(guard, s_dev), TARGET_FPR)

    # 6. Evaluate on the test split.
    report = evaluate(score_states(guard, s_test), score_states(guard, k_test),
                      guard.threshold)
    print("Hidden-state guard")
    print(report.summary())
    guard.eval_report = report
    guard.save("support_guard.pt")

    # 7. Text baseline on the same splits.
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    clf = LogisticRegression(max_iter=2000).fit(
        vec.fit_transform(d_train + c_train), [0] * len(d_train) + [1] * len(c_train))

    def text_scores(prompts):
        return clf.predict_proba(vec.transform(prompts))[:, 1]

    t = threshold_at_fpr(text_scores(d_dev), TARGET_FPR)
    print("\nTF-IDF text baseline")
    print(evaluate(text_scores(d_test), text_scores(c_test), t).summary())


if __name__ == "__main__":
    main()
