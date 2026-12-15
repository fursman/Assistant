"""A machine with no speech engines of its own (VOICE_ASSISTANT_LOCAL_SPEECH=0), listening
from the start (START_ON), and the owner's notes about the machine in the local model's
instructions (machine-notes.md).

    .venv/bin/python -m pytest tests
"""
import logging
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import remote_speech  # noqa: E402
import voice_assistant as va  # noqa: E402

LOG = logging.getLogger("test-thin")


def test_no_recogniser_hears_nothing_and_says_so_except_for_the_warm_up(caplog):
    stt = va._NoLocalStt(LOG)
    with caplog.at_level(logging.WARNING):
        assert stt.transcribe(np.zeros(16000, np.float32)) == ([], None)
        assert caplog.records == []
        assert stt.transcribe(np.ones(16000, np.float32) * 0.1) == ([], None)
    assert "nothing was heard" in caplog.text


def test_lost_words_ask_for_another_look_for_speech_servers_and_the_warm_up_does_not():
    looks = []
    stt = va._NoLocalStt(LOG, look_again=lambda: looks.append(1))
    stt.transcribe(np.zeros(16000, np.float32))
    assert looks == []
    stt.transcribe(np.ones(16000, np.float32) * 0.1)
    assert looks == [1]


def test_looks_for_speech_servers_come_quickly_at_first_and_settle_at_a_minute():
    assert [va._speech_retry_after(n) for n in (1, 2, 3, 4, 5, 6, 50)] == [5, 10, 20, 40, 60, 60, 60]
    assert va._speech_retry_after(0) == 5


def test_no_voice_is_silence_and_says_what_was_not_said_after_the_warm_up(caplog):
    tts = va._NoLocalTts(LOG)
    with caplog.at_level(logging.WARNING):
        samples, rate = tts.create("Hello.")
        assert len(samples) == 0 and rate == 24000 and caplog.records == []
        tts.create("The weather is fine.")
    assert "not said: The weather is fine." in caplog.text


def test_the_lan_wrappers_take_the_stand_ins_as_their_fallback():
    stt = remote_speech.FallbackStt(va._NoLocalStt(LOG), [], lambda: True)
    stt.begin_utterance()
    stt.feed(np.zeros(512, np.float32), 16000)
    assert stt.finish() is None and stt.transcribe(np.zeros(16000, np.float32)) == ([], None)
    tts = remote_speech.FallbackTts(va._NoLocalTts(LOG), [], lambda: True)
    samples, rate = tts.create("Hello.")
    assert len(samples) == 0 and rate == 24000


class Host(va.VoiceAssistant):
    tier = "local"            # the one tier that keeps its speech on the machine

    def __init__(self, tier="local", mode="local"):
        self.speech_mode = mode


def test_without_engines_every_tier_speaks_through_the_lan(monkeypatch):
    monkeypatch.setattr(va, "LOCAL_SPEECH", True)
    assert not Host("local", "local")._use_remote_speech()
    monkeypatch.setattr(va, "LOCAL_SPEECH", False)
    assert Host("local", "local")._use_remote_speech()


@pytest.fixture
def notes(tmp_path, monkeypatch):
    f = tmp_path / "machine-notes.md"
    monkeypatch.setattr(va, "MACHINE_NOTES_FILE", f)
    monkeypatch.setattr(va, "_MACHINE_NOTES", None)
    return f


def test_the_owners_notes_about_the_machine_reach_the_local_model(notes):
    notes.write_text("A radio is attached: `radio play 100.3` tunes it.\n")
    tier = va.LlmTier("network", "http://10.0.0.5:8080/v1", "qwen4", "native", "none", 60.0, False)
    prompt = va._tier_prompt("BASE", tier)
    assert prompt.startswith("BASE") and prompt.endswith(
        "About this machine, from its owner:\nA radio is attached: `radio play 100.3` tunes it.")


def test_no_notes_file_adds_nothing_and_is_read_once(notes):
    assert va._machine_notes() == ""
    notes.write_text("too late for this run")
    assert va._machine_notes() == ""
