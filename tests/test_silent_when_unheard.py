"""A reply is not spoken when nobody would hear it (voice_assistant.py: _unheard_reason,
_output_unheard, SILENT_WHEN_UNHEARD): the sound system's own word for it, and speech
whenever there is any doubt.

    .venv/bin/python -m pytest tests
"""
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import voice_assistant as va  # noqa: E402


def _sink(name="alsa_output.jack", mute=False, value=36045, availability="availability unknown"):
    """A sink as `pactl -f json list sinks` gives it (the shape a Raspberry Pi's jack has)."""
    level = {"value": value, "value_percent": f"{round(value / 655.36)}%", "db": "-15.58 dB"}
    return {"name": name, "mute": mute, "volume": {"front-left": dict(level), "front-right": dict(level)},
            "active_port": "analog-output",
            "ports": [{"name": "analog-output", "type": "Analog", "availability": availability}]}


def test_an_ordinary_output_is_heard():
    assert va._unheard_reason("alsa_output.jack", [_sink()]) == ""
    assert va._unheard_reason("alsa_output.jack", [_sink(availability="available")]) == ""


def test_a_jack_that_cannot_tell_counts_as_plugged_in():
    # A Raspberry Pi's headphone jack has no switch: it always says this.
    assert va._unheard_reason("alsa_output.jack", [_sink(availability="availability unknown")]) == ""


def test_mute_zero_and_an_empty_jack_are_not_heard():
    assert va._unheard_reason("alsa_output.jack", [_sink(mute=True)]) == "the output is muted"
    assert va._unheard_reason("alsa_output.jack", [_sink(value=0)]) == "the volume is at zero"
    assert va._unheard_reason("alsa_output.jack", [_sink(availability="not available")]) == "nothing is plugged in"


def test_one_channel_still_up_is_heard():
    sink = _sink(value=0)
    sink["volume"]["front-right"]["value"] = 20000
    assert va._unheard_reason("alsa_output.jack", [sink]) == ""


def test_no_output_at_all_is_not_heard():
    assert va._unheard_reason("", []) == "there is no audio output"
    assert va._unheard_reason("auto_null", [_sink(name="auto_null")]) == "there is no audio output"
    # The default names something that is gone (a headset just unplugged).
    assert va._unheard_reason("bluez_output.headset", [_sink()]) == "there is no audio output"


def test_only_the_default_output_is_judged():
    sinks = [_sink(name="hdmi", mute=True), _sink(name="alsa_output.jack")]
    assert va._unheard_reason("alsa_output.jack", sinks) == ""
    assert va._unheard_reason("hdmi", sinks) == "the output is muted"


def test_a_port_list_without_the_active_port_is_no_reason():
    sink = _sink()
    sink["active_port"] = None
    sink["ports"] = []
    assert va._unheard_reason("alsa_output.jack", [sink]) == ""


def _pactl(monkeypatch, default="alsa_output.jack", sinks="[]", rc=0, boom=None):
    def run(cmd, **kw):
        if boom:
            raise boom
        out = default + "\n" if cmd[1] == "get-default-sink" else sinks
        return SimpleNamespace(returncode=rc, stdout=out, stderr="")
    monkeypatch.setattr(va.subprocess, "run", run)


def test_the_live_check_reads_pactl(monkeypatch):
    _pactl(monkeypatch, sinks=json.dumps([_sink(mute=True)]))
    assert va._output_unheard() == "the output is muted"
    _pactl(monkeypatch, sinks=json.dumps([_sink()]))
    assert va._output_unheard() == ""


def test_any_doubt_means_speak(monkeypatch):
    _pactl(monkeypatch, boom=FileNotFoundError("pactl"))                 # no pactl on this machine
    assert va._output_unheard() == ""
    _pactl(monkeypatch, boom=subprocess.TimeoutExpired("pactl", 3))     # the sound server hangs
    assert va._output_unheard() == ""
    _pactl(monkeypatch, rc=1, sinks="")                                  # no sound server answers
    assert va._output_unheard() == ""
    _pactl(monkeypatch, sinks="Sink #52\n\tState: RUNNING")              # an old pactl: no JSON
    assert va._output_unheard() == ""
    _pactl(monkeypatch, sinks='{"not": "a list"}')
    assert va._output_unheard() == ""


def test_off_unless_asked_for():
    assert va.SILENT_WHEN_UNHEARD is False


# --- the turn itself ---------------------------------------------------------------

import asyncio      # noqa: E402
import logging      # noqa: E402
import threading    # noqa: E402


class TurnHost(va.VoiceAssistant):
    """Just enough of the assistant for _process_audio to run one ordinary spoken turn."""
    def __init__(self, state_dir):
        self.logger = logging.getLogger("test-unheard")
        self.state_dir = state_dir
        self.backend = "local"
        self._status_state = "thinking"
        self.is_active = True
        self.is_processing = True
        self.tts_available = True
        self._abort_event = threading.Event()
        self._claude = None
        self._claude_pending_model = self._claude_pending_effort = None
        self.flushed, self.chimes, self.turns = [], [], []
        self._last_tts_text = ""
        self.capture = self.vad = SimpleNamespace(
            mute=lambda *a: None, flush=lambda: self.flushed.append(1), reset=lambda: None)
        self.voice_only, self.voice_unlock = False, None
        self._voiceprint = self._embedder = None

    def _transcribe(self, audio): return "What is on the radio right now?"
    def _save_turn(self, audio, transcript): pass
    def _append_transcript(self, role, text): pass
    def _notify(self, *a, **k): pass
    def _router_finish(self): pass
    def _router_judge_spoken(self, text): return None      # no judge: no opinion
    def _play_chime_async(self, name): self.chimes.append(name)

    def _query_and_speak(self, text, abort, speak=True):
        self.turns.append(speak)
        return "CBC Radio One."


def _turn(tmp_path, monkeypatch, setting, unheard):
    monkeypatch.setattr(va, "SILENT_WHEN_UNHEARD", setting)
    monkeypatch.setattr(va, "TTS_TAIL_GATE", 0)
    monkeypatch.setattr(va, "LISTEN_RESUME_CHIME", True)
    asked = []
    monkeypatch.setattr(va, "_output_unheard", lambda: asked.append(1) or unheard)
    host = TurnHost(tmp_path)
    asyncio.run(host._process_audio([]))
    return host, asked


def test_a_muted_machine_answers_in_text_and_listens_again_at_once(tmp_path, monkeypatch):
    host, asked = _turn(tmp_path, monkeypatch, True, "the output is muted")
    assert host.turns == [False], "the reply is produced, not spoken"
    assert host.flushed == [] and "ready" not in host.chimes, "nothing was said: no tail to swallow, no chime"
    assert host.is_processing is False and json.loads((tmp_path / "status").read_text())["class"][0] == "ready"


def test_a_machine_that_is_heard_speaks_as_before(tmp_path, monkeypatch):
    host, asked = _turn(tmp_path, monkeypatch, True, "")
    assert asked == [1] and host.turns == [True]
    assert host.flushed == [1] and "ready" in host.chimes


def test_without_the_setting_the_sound_system_is_not_even_asked(tmp_path, monkeypatch):
    host, asked = _turn(tmp_path, monkeypatch, False, "the output is muted")
    assert asked == [] and host.turns == [True]
    assert host.flushed == [1] and "ready" in host.chimes
