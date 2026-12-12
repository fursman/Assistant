"""The judge alarm (voice_assistant.py: _router_judge, _judge_turn_failed,
_judge_report, _watch_judge's rules): a chime, a notification and a status flag
when the judge stops answering, once per outage, and a quiet note when it is back.

No network and no audio: the router, chime, notification and status are fakes.

    .venv/bin/python -m pytest tests
"""
import logging
import sys
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import voice_assistant as va  # noqa: E402


class FakeRouter:
    enabled = True
    url = "http://judge.test/judge"

    def __init__(self):
        self.verdict = object()
        self.last_error = None
        self.health = None

    def judge(self, text, typed=False, previous=None, **kw):
        return self.verdict

    def probe(self, timeout=1.0):
        return self.health


class Host(va.VoiceAssistant):
    def __init__(self):
        self.logger = logging.getLogger("test-judge-alarm")
        self._router = FakeRouter()
        self._judge_down = None
        self._judge_alarm_at = 0.0
        self._judge_slow = 0
        self._judge_loading_since = None
        self._judge_probe_fails = 0
        self._judge_lock = threading.Lock()
        self._status_state = "ready"
        self.chimes, self.notes, self.lines, self.statuses = [], [], [], 0

    def _router_active(self):
        return True

    def _router_previous(self):
        return None

    def _play_chime_async(self, name):
        self.chimes.append(name)

    def _notify(self, message, **kw):
        self.notes.append(message)

    def _append_transcript(self, role, text):
        self.lines.append(text)

    def _set_status(self, state, backend=None):
        self.statuses += 1


@pytest.fixture
def host(monkeypatch):
    monkeypatch.setattr(va, "JUDGE_ALARM", True)
    monkeypatch.setattr(va, "JUDGE_SLOW_TURNS", 3)
    monkeypatch.setattr(va, "JUDGE_ALARM_REPEAT_SECONDS", 900)
    # One named judge, as before there was a search (tests/test_judge_discovery.py has that).
    monkeypatch.setattr(va, "ROUTER_DISCOVER", False)
    # Run the off-path thread inline so the test sees its effect.
    monkeypatch.setattr(va.threading, "Thread", _InlineThread)
    return Host()


class _InlineThread:
    def __init__(self, target=None, args=(), **kw):
        self._t, self._a = target, args

    def start(self):
        self._t(*self._a)


def test_an_outage_alarms_once_then_the_recovery_is_noted(host):
    host._router.verdict = None
    host._router.last_error = "not answering"
    host._router.health = "not answering"
    assert host._router_judge("turn on the lights") is None
    assert host.chimes == ["judge_down"] and host._judge_down == "not answering"
    assert "Judge down" in host.notes[0]
    host._router_judge("and the fan")                       # still down: no second chime
    assert host.chimes == ["judge_down"] and len(host.notes) == 1
    host._router.verdict = object()
    host._router.health = None
    assert host._router_judge("what time is it") is not None
    assert host._judge_down is None and "back" in host.notes[-1]
    assert host.chimes == ["judge_down"]                     # recovery is quiet


def test_the_alarm_repeats_while_it_stays_down(host, monkeypatch):
    host._judge_report("not answering")
    monkeypatch.setattr(va, "JUDGE_ALARM_REPEAT_SECONDS", 0)
    host._judge_report("not answering")
    assert host.chimes == ["judge_down", "judge_down"]


def test_a_slow_turn_with_a_healthy_server_alarms_only_when_it_keeps_happening(host):
    host._router.verdict = None
    host._router.last_error = "timed out"
    host._router.health = None                               # /health answers
    host._router_judge("one")
    host._router_judge("two")
    assert host.chimes == [] and host._judge_down is None
    host._router_judge("three")
    assert host.chimes == ["judge_down"] and "3 turns in a row timed out" in host._judge_down


def test_loading_is_not_an_outage_on_a_turn(host):
    host._router.verdict = None
    host._router.last_error = "loading"
    host._router.health = "loading"
    host._router_judge("hello")
    assert host.chimes == [] and host._judge_loading_since is not None


def test_empty_text_and_the_switch_stay_silent(host, monkeypatch):
    host._router.verdict = None
    host._router.health = "not answering"
    host._router_judge("   ")
    assert host.chimes == []
    monkeypatch.setattr(va, "JUDGE_ALARM", False)
    host._router_judge("hello")
    assert host.chimes == [] and host._judge_down is None
