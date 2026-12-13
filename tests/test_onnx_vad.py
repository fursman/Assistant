"""The voice detector without torch (voice_assistant.py: _OnnxVad, VAD_ENGINE=onnx): the
same Silero model on onnxruntime, for machines where torch's 200 MB is too much.

    .venv/bin/python -m pytest tests
"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import voice_assistant as va  # noqa: E402

pytest.importorskip("onnxruntime")
torch = pytest.importorskip("torch")
silero_vad = pytest.importorskip("silero_vad")


def _audio(seconds=4.0, seed=7):
    """Nothing like speech, but busy: noise, a sweep and bursts, so the model's state and
    the context carried between windows both matter to what comes out."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * 16000)) / 16000
    sweep = 0.3 * np.sin(2 * np.pi * (120 + 180 * t) * t) * (np.sin(2 * np.pi * 3 * t) > 0)
    return (sweep + 0.05 * rng.standard_normal(t.size)).astype(np.float32)


def test_it_gives_what_the_packages_own_onnx_wrapper_gives_window_for_window():
    theirs = silero_vad.load_silero_vad(onnx=True)
    ours = va._OnnxVad()
    x = _audio()
    for i in range(x.size // 512):
        w = x[i * 512:(i + 1) * 512]
        assert ours(w, 16000) == pytest.approx(theirs(torch.from_numpy(w), 16000).item(), abs=1e-6)


def test_the_detector_runs_on_it_and_carries_part_windows_between_calls():
    x = _audio(2.0)
    whole = va.SpeechDetector(va._OnnxVad()).probabilities(x)
    det = va.SpeechDetector(va._OnnxVad())
    pieces = det.probabilities(x[:3200]) + det.probabilities(x[3200:7000]) + det.probabilities(x[7000:])
    assert len(whole) == x.size // 512 and pieces == pytest.approx(whole, abs=1e-6)
    assert all(0.0 <= p <= 1.0 for p in whole)


def test_reset_puts_it_back_where_it_started():
    vad = va._OnnxVad()
    x = _audio(1.0)
    first = [vad(x[i * 512:(i + 1) * 512], 16000) for i in range(20)]
    vad.reset_states()
    assert [vad(x[i * 512:(i + 1) * 512], 16000) for i in range(20)] == pytest.approx(first, abs=1e-6)


def test_the_torch_engine_still_works_and_agrees_on_silence_and_noise():
    jit = va.SpeechDetector(silero_vad.load_silero_vad(onnx=False))
    onnx = va.SpeechDetector(va._OnnxVad())
    x = _audio(2.0)
    assert jit.probabilities(x) == pytest.approx(onnx.probabilities(x), abs=0.05)
