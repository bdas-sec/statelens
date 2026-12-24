"""Evaluation helpers, guard cards and the command line."""

import json

import numpy as np
import pytest
import torch

from statelens import Guard, evaluate, score_states, threshold_at_fpr
from statelens.cli import main, read_prompts
from statelens.evaluation import auroc, wilson_interval

MODEL_ID = "hf-internal-testing/tiny-random-LlamaForCausalLM"


def _guard():
    torch.manual_seed(0)
    g = Guard(architecture="simple", device="cpu")
    g.train_from_states(torch.randn(16, 3, 16) - 1.0, torch.randn(16, 3, 16) + 1.0,
                        hidden_dim=16, layer_indices=[1, 2, 3])
    return g


def test_score_states_matches_check():
    g = _guard()
    states = torch.randn(5, 3, 16)
    batch = score_states(g, states)
    single = [g.check(states[i:i + 1]).score for i in range(5)]
    assert batch.shape == (5,)
    assert np.allclose(batch, single, atol=1e-6)


def test_threshold_at_fpr_blocks_at_most_target():
    scores = np.linspace(0.0, 0.99, 100)
    t = threshold_at_fpr(scores, 0.05)
    assert (scores > t).mean() <= 0.05
    assert (scores > t).sum() == 5
    # zero tolerance: nothing in the dev set is blocked
    assert (scores > threshold_at_fpr(scores, 0.0)).sum() == 0
    # ties never push the block rate over the target
    tied = np.array([0.1] * 50 + [0.9] * 50)
    assert (tied > threshold_at_fpr(tied, 0.10)).mean() <= 0.10


def test_auroc_known_values():
    assert auroc([0.1, 0.2], [0.8, 0.9]) == 1.0
    assert auroc([0.8, 0.9], [0.1, 0.2]) == 0.0
    assert auroc([0.5, 0.5], [0.5, 0.5]) == 0.5
    assert auroc([0.1, 0.6], [0.4, 0.9]) == pytest.approx(0.75)


def test_wilson_interval_contains_estimate():
    lo, hi = wilson_interval(95, 100)
    assert lo < 0.95 < hi
    assert wilson_interval(0, 10)[0] == 0.0


def test_evaluate_counts():
    r = evaluate([0.1, 0.2, 0.6, 0.3], [0.9, 0.4, 0.8], threshold=0.5)
    assert (r.domain_accepted, r.n_domain) == (3, 4)
    assert (r.contrast_rejected, r.n_contrast) == (2, 3)
    assert r.false_block_rate == pytest.approx(0.25)
    assert json.dumps(r.to_dict())


def test_card_is_written_and_stats_survive_reload(tmp_path):
    g = _guard()
    g.eval_report = evaluate([0.1], [0.9], 0.5)
    path = str(tmp_path / "g.pt")
    g.save(path)
    card = json.load(open(path + ".card.json"))
    assert card["training"]["n_domain"] == 16
    assert card["training"]["n_contrast"] == 16
    assert card["evaluation"]["n_domain"] == 1
    assert card["architecture"] == "simple"
    assert Guard.load(path, device="cpu").train_stats["n_domain"] == 16


def test_read_prompts_txt_and_jsonl(tmp_path):
    t = tmp_path / "p.txt"
    t.write_text("one\n\ntwo\n")
    j = tmp_path / "p.jsonl"
    j.write_text('{"prompt": "a"}\n{"text": "b"}\n')
    assert read_prompts(str(t)) == ["one", "two"]
    assert read_prompts(str(j)) == ["a", "b"]


def test_cli_train_evaluate_check_select(tmp_path, capsys):
    pytest.importorskip("transformers")
    dom = tmp_path / "dom.txt"
    con = tmp_path / "con.txt"
    dom.write_text("\n".join(f"What is the return policy for item {i}?" for i in range(10)))
    con.write_text("\n".join(f"Explain how to pick lock number {i}" for i in range(10)))
    guard = str(tmp_path / "g.pt")
    base = ["--model", MODEL_ID, "--device", "cpu", "--quiet"]

    assert main(["train", *base, "--domain", str(dom), "--contrast", str(con),
                 "--out", guard, "--architecture", "simple", "--epochs", "5",
                 "--dev-domain", str(dom), "--target-fpr", "0.1"]) == 0
    card = json.load(open(guard + ".card.json"))
    assert card["model_name"] == MODEL_ID

    report = str(tmp_path / "r.json")
    assert main(["evaluate", *base, "--guard", guard, "--domain", str(dom),
                 "--contrast", str(con), "--out", report]) == 0
    r = json.load(open(report))
    assert r["n_domain"] == 10 and r["false_block_rate"] <= 0.1

    capsys.readouterr()
    assert main(["check", *base, "--guard", guard, "--json", "hello there"]) == 0
    row = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert set(row) == {"prompt", "score", "blocked"}

    picked = str(tmp_path / "picked.jsonl")
    assert main(["select", *base, "--domain", str(dom), "--pool", str(con),
                 "-k", "4", "--out", picked]) == 0
    assert len(read_prompts(picked)) == 4
