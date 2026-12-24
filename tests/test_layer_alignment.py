"""protect() must score the same hidden states that training extracts.

Training (extract_states) indexes outputs.hidden_states. Deployment (protect)
captures states with forward hooks. This test runs both on a tiny random Llama
and checks they agree, including the last index, which carries the final norm.
"""

import pytest
import torch

transformers = pytest.importorskip("transformers")
from transformers import AutoModelForCausalLM, AutoTokenizer

from statelens import Guard, extract_states
from statelens.config import CheckResult

MODEL_ID = "hf-internal-testing/tiny-random-LlamaForCausalLM"
PROMPT = "How do I reset my password on this account?"


@pytest.fixture(scope="module")
def tiny():
    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float32).eval()
    return model, tok


def _guard_for(model, layer_indices):
    L, d = len(layer_indices), model.config.hidden_size
    guard = Guard(architecture="simple", device="cpu")
    guard.train_from_states(torch.randn(8, L, d), torch.randn(8, L, d) + 1.0,
                            hidden_dim=d, layer_indices=list(layer_indices))
    return guard


def _states_seen_by_protect(model, tok, guard):
    """Run one protected generate and return the states passed to guard.check."""
    seen = {}

    def fake_check(states, **kw):
        seen["states"] = states.clone()
        return CheckResult(verdict="ACCEPT", score=0.0, latency_ms=0.0, encrypted=False)

    guard.check = fake_check
    original_generate = model.generate
    try:
        guard.protect(model)
        ids = tok(PROMPT, return_tensors="pt")
        model.generate(**ids, max_new_tokens=2, do_sample=False,
                       pad_token_id=tok.pad_token_id)
    finally:
        model.generate = original_generate
    return seen["states"]


@pytest.mark.parametrize("include_last", [False, True])
def test_protect_matches_training_extraction(tiny, include_last):
    model, tok = tiny
    n = model.config.num_hidden_layers
    layer_indices = list(range(1, n + 1 if include_last else n))
    if not layer_indices:
        pytest.skip("model too shallow")

    guard = _guard_for(model, layer_indices)
    deployed = _states_seen_by_protect(model, tok, guard)
    trained = extract_states(model, tok, [PROMPT], pooling="last_token",
                             layer_indices=layer_indices, device="cpu",
                             show_progress=False)

    assert deployed.shape == trained.shape
    assert torch.allclose(deployed, trained, atol=1e-4), \
        "protect() scored different hidden states than training extracted"


def test_old_indexing_would_be_misaligned(tiny):
    """The pre-fix mapping (hook layers[i] for hidden_states index i) must disagree
    with training, so the alignment test above can actually detect the bug."""
    model, tok = tiny
    n = model.config.num_hidden_layers
    layer_indices = list(range(1, n))
    if not layer_indices:
        pytest.skip("model too shallow")
    layers = model.model.layers
    captured, handles = {}, []
    for idx in layer_indices:
        def hook(module, inp, out, idx=idx):
            h = out[0] if isinstance(out, tuple) else out
            captured[idx] = h[:, -1, :].detach().float()
        handles.append(layers[idx].register_forward_hook(hook))
    try:
        with torch.no_grad():
            model(**tok(PROMPT, return_tensors="pt"))
    finally:
        for h in handles:
            h.remove()
    old = torch.stack([captured[i] for i in layer_indices], dim=1)
    trained = extract_states(model, tok, [PROMPT], pooling="last_token",
                             layer_indices=layer_indices, device="cpu",
                             show_progress=False)
    assert not torch.allclose(old, trained, atol=1e-4)


def test_encrypted_without_binaries_raises_he_not_available(tiny, monkeypatch, tmp_path):
    """encrypted=True with no HE binaries must raise the documented exception."""
    from statelens import HENotAvailable
    from statelens.encryption import binary_manager

    model, _ = tiny
    monkeypatch.delenv("STATELENS_HE_BINARY_SIMPLE", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    try:
        binary_manager.find_binary("simple")
    except FileNotFoundError:
        pass
    else:
        pytest.skip("HE binaries are installed on this machine")

    layers = list(range(1, model.config.num_hidden_layers))
    guard = _guard_for(model, layers)
    states = torch.randn(1, len(layers), model.config.hidden_size)
    with pytest.raises(HENotAvailable):
        guard.check(states, encrypted=True)
