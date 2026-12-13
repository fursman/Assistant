"""Finding a judge on the LAN (voice_assistant.py: _judge_candidates, _judge_find,
_judge_find_another; turn_router.py: has_judge, fitted_on, retarget): with no judge
named in the env file, this machine's own server is asked first, then the model
servers the LAN scan found, and the alarm only sounds when none of them answers.

No network and no audio: the probe, the scan, the chime and the notification are fakes.

    .venv/bin/python -m pytest tests
"""
import logging
import sys
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import llm_discovery  # noqa: E402
import turn_router  # noqa: E402
import voice_assistant as va  # noqa: E402

HOME = "http://127.0.0.1:8081"
TOWER = llm_discovery.Server("http://10.0.0.7:8081/v1", "qwen3.8-27b", "tower")
QWEN4 = llm_discovery.Server("http://10.0.0.5:8080/v1", "qwen4-35b-a3b", "laptop")
PLAIN = llm_discovery.Server("http://10.0.0.2:8080/v1", "deepseek-v4.1-flash", "server")


class FakeRouter:
    enabled = True
    fitted_model = "Qwen3.8-27B-UD-IQ4_XS via llama-server /judge"

    def __init__(self, url=HOME):
        self.retarget(url)
        self.verdict = object()
        self.last_error = None
        self.health = None

    def retarget(self, url):
        self.url = turn_router.judge_url(url)

    def judge(self, text, typed=False, previous=None, **kw):
        return self.verdict

    def probe(self, timeout=1.0):
        return self.health


class Host(va.VoiceAssistant):
    def __init__(self):
        self.logger = logging.getLogger("test-judge-discovery")
        self._router = FakeRouter()
        self._judge_down = None
        self._judge_alarm_at = 0.0
        self._judge_slow = 0
        self._judge_loading_since = None
        self._judge_probe_fails = 0
        self._judge_lock = threading.Lock()
        self._judge_search_lock = threading.Lock()
        self._judge_searched_at = 0.0
        self._status_state = "ready"
        self.chimes, self.notes, self.scans = [], [], 0

    def _router_active(self):
        return True

    def _router_previous(self):
        return None

    def _discover_network_servers(self):
        self.scans += 1
        return True

    def _play_chime_async(self, name):
        self.chimes.append(name)

    def _notify(self, message, **kw):
        self.notes.append(message)

    def _append_transcript(self, role, text):
        pass

    def _set_status(self, state, backend=None):
        pass


class _InlineThread:
    def __init__(self, target=None, args=(), **kw):
        self._t, self._a = target, args

    def start(self):
        self._t(*self._a)


@pytest.fixture
def host(monkeypatch, tmp_path):
    monkeypatch.setattr(va, "JUDGE_ALARM", True)
    monkeypatch.setattr(va, "ROUTER_DISCOVER", True)
    monkeypatch.setattr(va, "ROUTER_URL", HOME)
    monkeypatch.setattr(va, "JUDGE_SEARCH_SECONDS", 60)
    monkeypatch.setattr(va, "_DISCOVERED_SERVERS", [QWEN4, PLAIN, TOWER])
    monkeypatch.setattr(va.threading, "Thread", _InlineThread)
    h = Host()
    h.judges = set()          # the servers that answer a /judge question
    h.asked = []
    def has_judge(url, timeout=3.0, session=None):
        h.asked.append(url)
        return turn_router.judge_url(url) in {turn_router.judge_url(u) for u in h.judges}
    monkeypatch.setattr(turn_router, "has_judge", has_judge)
    monkeypatch.setattr(va.judge_guard, "JUDGE_URL_FILE", tmp_path / "judge-url")
    return h


def test_this_machines_own_server_is_asked_first_then_the_fitted_model(host):
    assert [u for u, _ in host._judge_candidates()] == [HOME, TOWER.url, QWEN4.url, PLAIN.url]


def test_a_judge_on_the_lan_is_adopted_when_this_machine_has_none(host):
    host.judges = {TOWER.url, QWEN4.url}
    assert host._judge_find() == "http://10.0.0.7:8081/judge"
    assert host._router.url == "http://10.0.0.7:8081/judge"
    assert host.asked == [HOME, TOWER.url]              # the fitted model's server before Qwen 4's


def test_its_own_judge_is_returned_to_once_it_answers(host):
    host._router.retarget(TOWER.url)
    host.judges = {TOWER.url, HOME}
    assert host._judge_find() == HOME + "/judge" and host._router.url == HOME + "/judge"


def test_no_judge_anywhere_leaves_the_router_where_it_was(host):
    assert host._judge_find() is None and host._router.url == HOME + "/judge"


def test_an_outage_moves_to_another_judge_without_an_alarm(host):
    host._router.retarget(TOWER.url)
    host._router.verdict, host._router.last_error, host._router.health = None, "not answering", "not answering"
    host.judges = {QWEN4.url}
    assert host._router_judge("turn on the lights") is None
    assert host._router.url == "http://10.0.0.5:8080/judge"
    assert host.chimes == [] and host._judge_down is None and host.scans == 1


def test_an_outage_with_no_other_judge_alarms_and_says_none_was_found(host):
    host._router.verdict, host._router.last_error, host._router.health = None, "not answering", "not answering"
    host._router_judge("turn on the lights")
    assert host.chimes == ["judge_down"] and "No other judge found" in host.notes[0]
    host._router_judge("and the fan")                   # the LAN is not scanned again at once
    assert host.scans == 1


def test_a_named_judge_is_never_replaced(host, monkeypatch):
    monkeypatch.setattr(va, "ROUTER_DISCOVER", False)
    host.judges = {TOWER.url}
    assert host._judge_find() is None and host._judge_find_another() is None
    assert host._router.url == HOME + "/judge" and host.asked == [] and host.scans == 0


def test_fitted_on_reads_the_calibrations_wording():
    cal = "Qwen3.8-27B-UD-IQ4_XS via llama-server /judge"
    assert turn_router.fitted_on(cal, "qwen3.8-27b")
    assert not turn_router.fitted_on(cal, "qwen4-35b-a3b")
    assert not turn_router.fitted_on(cal, "") and not turn_router.fitted_on("", "qwen3.8-27b")


def test_has_judge_wants_a_real_answer():
    class R:
        def __init__(self, code, data=None):
            self.status_code, self._d = code, data
        def json(self):
            if self._d is None:
                raise ValueError("not json")
            return self._d
    class S:
        def __init__(self, r):
            self.r, self.urls = r, []
        def post(self, url, json=None, timeout=None):
            self.urls.append(url)
            if isinstance(self.r, Exception):
                raise self.r
            return self.r
    good = {"questions": [{"id": "probe", "options": [{"text": "yes", "logprob": -0.1},
                                                       {"text": "no", "logprob": -2.4}]}]}
    s = S(R(200, good))
    assert turn_router.has_judge("http://h:8081/v1", session=s) and s.urls == ["http://h:8081/judge"]
    assert not turn_router.has_judge("http://h:8081", session=S(R(404, {"error": {}})))   # no patch
    assert not turn_router.has_judge("http://h:8081", session=S(R(503, {"error": {}})))   # loading
    assert not turn_router.has_judge("http://h:8081", session=S(R(200, {"questions": []})))
    assert not turn_router.has_judge("http://h:8081", session=S(OSError("refused")))


def test_the_guard_asks_the_judge_the_assistant_found(host, monkeypatch):
    guard = va.judge_guard
    monkeypatch.delenv("VOICE_ASSISTANT_ROUTER_URL", raising=False)
    monkeypatch.delenv("VOICE_ASSISTANT_LOCAL_URL", raising=False)
    monkeypatch.setattr(guard, "ENV_FILE", guard.JUDGE_URL_FILE.with_name("no-env"))
    assert guard.judge_url() == "http://127.0.0.1:8081/v1"        # nothing found yet
    host.judges = {TOWER.url}
    host._judge_find()
    assert guard.judge_url() == "http://10.0.0.7:8081/judge"
    monkeypatch.setenv("VOICE_ASSISTANT_ROUTER_URL", "http://named:8080")   # a named judge wins
    assert guard.judge_url() == "http://named:8080"
    monkeypatch.setenv("VOICE_ASSISTANT_ROUTER_URL", "auto")
    assert guard.judge_url() == "http://10.0.0.7:8081/judge"


def test_the_guard_alone_is_reason_enough_to_look_for_a_judge(host, monkeypatch):
    # On Claude with no screening the router is not consulted, but the guard still asks.
    monkeypatch.setattr(type(host), "_router_active", lambda self: False)
    monkeypatch.setattr(va.judge_guard, "mode", lambda: "enforce")
    assert host._judge_wanted()
    monkeypatch.setattr(va.judge_guard, "mode", lambda: "shadow")
    assert host._judge_wanted()
    monkeypatch.setattr(va.judge_guard, "mode", lambda: "off")
    assert not host._judge_wanted()
    monkeypatch.setattr(type(host), "_router_active", lambda self: True)
    assert host._judge_wanted()

