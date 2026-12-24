"""Checkpoints must load without running pickled code."""

import os

import pytest
import torch

from statelens import Guard, SpectralMonitor


class _Payload:
    """Pickles to a call that creates a marker file when unpickled."""

    def __init__(self, marker):
        self.marker = marker

    def __reduce__(self):
        return (open, (self.marker, "w"))


def _trained_guard(arch="simple"):
    torch.manual_seed(0)
    guard = Guard(architecture=arch, device="cpu")
    guard.train_from_states(torch.randn(8, 3, 16), torch.randn(8, 3, 16) + 1.0,
                            hidden_dim=16, layer_indices=[1, 2, 3])
    return guard


@pytest.mark.parametrize("arch", ["simple", "attention"])
def test_guard_round_trip_with_safe_loader(tmp_path, arch):
    guard = _trained_guard(arch)
    path = str(tmp_path / "g.pt")
    guard.save(path)
    loaded = Guard.load(path, device="cpu")
    states = torch.randn(1, 3, 16)
    assert loaded.layer_indices == [1, 2, 3]
    assert loaded.check(states).score == pytest.approx(guard.check(states).score)


def test_malicious_guard_checkpoint_is_refused(tmp_path):
    guard = _trained_guard()
    good = str(tmp_path / "g.pt")
    guard.save(good)
    ckpt = torch.load(good, weights_only=True)
    marker = str(tmp_path / "pwned")
    ckpt["domain"] = _Payload(marker)
    bad = str(tmp_path / "bad.pt")
    torch.save(ckpt, bad)

    with pytest.raises(ValueError, match="Refusing to load"):
        Guard.load(bad, device="cpu")
    assert not os.path.exists(marker), "payload ran during a refused load"


def _calibrated_monitor():
    import numpy as np
    monitor = SpectralMonitor(device="cpu")
    monitor._baseline = [{f"{f}_mean": 0.0, f"{f}_std": 1.0} for f in monitor.features]
    monitor._n_layers = 1
    # numpy scalars, as calibrate() produces them
    monitor._calibration_scores = [np.float64(0.5), np.float64(1.5)]
    monitor._threshold = np.float64(1.4)
    return monitor


def test_spectral_round_trip_with_safe_loader(tmp_path):
    path = str(tmp_path / "s.pt")
    _calibrated_monitor().save(path)
    loaded = SpectralMonitor.load(path, device="cpu")
    assert loaded.is_calibrated
    assert loaded._threshold == pytest.approx(1.4)
    assert loaded._calibration_scores == [0.5, 1.5]


def test_malicious_spectral_baseline_is_refused(tmp_path):
    marker = str(tmp_path / "pwned")
    bad = str(tmp_path / "bad.pt")
    torch.save({"baseline": _Payload(marker)}, bad)
    with pytest.raises(ValueError, match="Refusing to load"):
        SpectralMonitor.load(bad, device="cpu")
    assert not os.path.exists(marker)


def test_train_does_not_trust_remote_code_by_default(monkeypatch):
    import transformers

    seen = []

    class Stop(Exception):
        pass

    def fake_from_pretrained(*args, **kwargs):
        seen.append(kwargs.get("trust_remote_code"))
        raise Stop

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", fake_from_pretrained)
    guard = Guard(architecture="simple", device="cpu")
    with pytest.raises(Stop):
        guard.train(["a"], ["b"], model_name="x")
    with pytest.raises(Stop):
        guard.train(["a"], ["b"], model_name="x", trust_remote_code=True)
    assert seen == [False, True]
