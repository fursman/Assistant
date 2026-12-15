"""The OpenAI stop of the swap key, and the swap key's "signed in" check
(voice_assistant.py: _llm_tier("openai"), _openai_health, _tier_available,
_claude_signed_in). No internet and no key: the API is a stand-in on
127.0.0.1, the key a made-up string that must turn up nowhere but in the
request to that stand-in.

    .venv/bin/python -m pytest tests
"""
import http.server
import json
import logging
import sys
import threading
from pathlib import Path

import types

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import voice_assistant as va  # noqa: E402
from test_local_think import FakeClient, FakeVerdict, Host, env  # noqa: E402,F401
from test_network_cycle import CONFIGURED, CycleHost, lan, press  # noqa: E402,F401

KEY = "sk-test-not-a-real-key-0123456789"
API = "https://api.openai.test/v1"
MODEL = "gpt-test-1"


@pytest.fixture
def keyed(lan, monkeypatch):
    """One LAN server and an OpenAI key and model, the API answering."""
    monkeypatch.setattr(va, "_DISCOVERED_SERVERS", [])
    monkeypatch.setattr(va, "OPENAI_API_KEY", KEY)
    monkeypatch.setattr(va, "OPENAI_MODEL", MODEL)
    monkeypatch.setattr(va, "OPENAI_URL", API)
    monkeypatch.setattr(va, "NETWORK_LLM_API_KEY", "lan-key")
    lan["health"][API] = "ready"
    return lan


# --- the stop ----------------------------------------------------------------

def test_without_a_key_there_is_no_stop(tmp_path, lan, monkeypatch):
    monkeypatch.setattr(va, "_DISCOVERED_SERVERS", [])
    monkeypatch.setattr(va, "OPENAI_API_KEY", "")
    monkeypatch.setattr(va, "OPENAI_MODEL", MODEL)
    host = CycleHost(tmp_path, local="absent")
    assert press(host, 3) == [CONFIGURED, "claude", CONFIGURED]
    assert host._switch_backend("openai")["ok"] is False


def test_a_key_without_a_model_is_no_stop_either(tmp_path, keyed, monkeypatch):
    monkeypatch.setattr(va, "OPENAI_MODEL", "")
    host = CycleHost(tmp_path, local="absent")
    assert press(host, 3) == [CONFIGURED, "claude", CONFIGURED]
    res = host._switch_backend("openai")
    assert res["ok"] is False and "VOICE_ASSISTANT_OPENAI_MODEL" in res["error"]
    host.backend_pref = "openai"
    assert host._resolve_backend()[:2] == ("local", "network"), "a restart falls to auto"


def test_keyed_it_comes_after_the_lan_servers_and_before_claude(tmp_path, keyed):
    host = CycleHost(tmp_path, local="absent")
    assert press(host, 4) == [CONFIGURED, "openai", "claude", CONFIGURED]


def test_landing_on_it_keeps_the_pinned_lan_server_and_survives_a_restart(tmp_path, keyed):
    host = CycleHost(tmp_path, local="absent")
    press(host, 2)
    assert (host.backend, host.tier) == ("local", "openai")
    assert keyed["written"] == [("VOICE_ASSISTANT_LLM_BACKEND", "network"),
                                ("VOICE_ASSISTANT_LLM_BACKEND", "openai")]
    assert va.NETWORK_LLM_URL == CONFIGURED, "the network tier still points at the LAN server"
    again = CycleHost(tmp_path, local="absent")       # the service, started again
    again.backend_pref = "openai"
    assert again._resolve_backend()[:2] == ("local", "openai")


def test_the_status_file_names_it_and_never_holds_the_key(tmp_path, keyed):
    host = CycleHost(tmp_path, local="absent")
    press(host, 2)
    raw = (tmp_path / "status").read_text()
    status = json.loads(raw)
    assert (status["backend"], status["tier"], status["label"]) == ("openai", "openai", f"OpenAI · {MODEL}")
    assert status["class"][1] == "openai"
    assert status["local_model"] == va._local_model_label(MODEL)
    assert host._backend_label(spoken=True) == "OpenAI"
    assert KEY not in raw and KEY not in " ".join(host.notes)
    assert KEY not in json.dumps(host._switch_backend("openai"))


def test_each_server_gets_its_own_key(keyed):
    assert va._llm_tier("openai").api_key == KEY and va._llm_tier("openai").url == API
    assert va._llm_tier("network").api_key == "lan-key"
    assert va._llm_tier("local").api_key != KEY


def test_with_no_internet_the_stop_is_skipped(tmp_path, keyed):
    keyed["health"][API] = "down"
    host = CycleHost(tmp_path, local="absent")
    assert press(host, 3) == [CONFIGURED, "claude", CONFIGURED]


# --- whether the API answers ---------------------------------------------------

class _Api(http.server.BaseHTTPRequestHandler):
    seen = []
    code = 200

    def do_GET(self):
        type(self).seen.append((self.path, self.headers.get("Authorization")))
        self.send_response(type(self).code)
        self.end_headers()
        self.wfile.write(b"{}")

    def log_message(self, *a):
        pass


@pytest.fixture
def api(monkeypatch):
    _Api.seen, _Api.code = [], 200
    server = http.server.HTTPServer(("127.0.0.1", 0), _Api)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}/v1"
    monkeypatch.setattr(va, "OPENAI_API_KEY", KEY)
    monkeypatch.setattr(va, "OPENAI_MODEL", MODEL)
    monkeypatch.setattr(va, "OPENAI_URL", url)
    monkeypatch.setattr(va, "_OPENAI_READY_AT", 0.0)
    yield url
    server.shutdown()


def test_answers_means_the_models_entry_for_this_key(api, caplog):
    assert va._llm_health(api) == "ready"
    assert _Api.seen == [(f"/v1/models/{MODEL}", f"Bearer {KEY}")]
    assert va._llm_health(api) == "ready" and len(_Api.seen) == 1, "believed for a minute"


def test_a_refused_key_is_down_and_the_key_is_not_logged(api, monkeypatch, caplog):
    _Api.code = 401
    with caplog.at_level(logging.DEBUG):
        assert va._llm_health(api) == "down"
        assert va._llm_health(api) == "down" and len(_Api.seen) == 2, "a no is asked again"
    assert "401" in caplog.text and KEY not in caplog.text


def test_nothing_listening_is_down(api, monkeypatch):
    monkeypatch.setattr(va, "OPENAI_URL", "http://127.0.0.1:9/v1")
    assert va._llm_health("http://127.0.0.1:9/v1") == "down"


def test_a_lan_server_is_still_asked_for_health_without_any_key(api, monkeypatch):
    lan_url = api.replace("/v1", "") + "/lan/v1"
    assert va._llm_health(lan_url) == "ready"
    assert _Api.seen == [("/lan/health", None)]


# --- what is sent ----------------------------------------------------------------

class OpenAiHost(Host):
    llm_tier = "openai"


def test_the_request_carries_nothing_of_llama_cpps(env, monkeypatch):  # noqa: F811
    monkeypatch.setattr(va, "OPENAI_API_KEY", KEY)
    monkeypatch.setattr(va, "OPENAI_MODEL", MODEL)
    client = FakeClient()
    host = OpenAiHost(client, FakeVerdict(hard=False))
    assert host._stream_local_llm("what is two plus two", threading.Event()) is True
    kw = client.chat.completions.calls[0]
    assert kw["model"] == MODEL and "tools" in kw and kw["stream"] is True
    assert not {"temperature", "top_p", "extra_body", "max_tokens"} & set(kw)
    assert kw["max_completion_tokens"] == va.LOCAL_LLM_MAX_TOKENS


def test_a_llama_server_turn_is_sent_as_before(env):  # noqa: F811
    client = FakeClient()
    host = Host(client, FakeVerdict(hard=False))
    assert host._stream_local_llm("what is two plus two", threading.Event()) is True
    kw = client.chat.completions.calls[0]
    assert "max_completion_tokens" not in kw and "extra_body" in kw and "max_tokens" in kw


# --- signed in -------------------------------------------------------------------

@pytest.fixture
def clis(lan, monkeypatch, tmp_path):
    """Both hosted CLIs installed, neither signed in."""
    monkeypatch.setattr(va, "_DISCOVERED_SERVERS", [])
    monkeypatch.setattr(va.shutil, "which", lambda name: "/usr/bin/" + name)
    for name in ("CLAUDE_CODE_OAUTH_TOKEN", "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(home / ".claude"))
    monkeypatch.setattr(va.Path, "home", staticmethod(lambda: home))
    return home


def test_installed_is_enough_unless_asked_otherwise(tmp_path, clis):
    host = CycleHost(tmp_path, local="absent")
    assert press(host, 4) == ["gemini", CONFIGURED, "claude", "gemini"]


def test_asked_the_swap_skips_a_cli_that_is_not_signed_in(tmp_path, clis, monkeypatch):
    monkeypatch.setattr(va, "SWAP_SIGNED_IN", True)
    host = CycleHost(tmp_path, local="absent")
    assert press(host, 2) == [CONFIGURED, CONFIGURED], "one usable model: the press stays put"
    assert host._switch_backend("claude")["ok"], "asked for by name, it is still given"


def test_a_login_file_or_a_token_makes_claude_a_stop(tmp_path, clis, monkeypatch):
    monkeypatch.setattr(va, "SWAP_SIGNED_IN", True)
    host = CycleHost(tmp_path, local="absent")
    (clis / ".claude").mkdir()
    (clis / ".claude" / ".credentials.json").write_text("{}")
    assert press(host, 3) == [CONFIGURED, "claude", CONFIGURED]
    (clis / ".claude" / ".credentials.json").unlink()
    assert press(host, 1) == [CONFIGURED]
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "t")
    assert press(host, 1) == ["claude"]


def test_gemini_is_a_stop_only_when_agy_says_it_is_signed_in(tmp_path, clis, monkeypatch):
    monkeypatch.setattr(va, "SWAP_SIGNED_IN", True)
    asked = []

    def run(argv, **kw):
        asked.append(argv[1:])
        return types.SimpleNamespace(returncode=answer[0])

    answer = [1]
    monkeypatch.setattr(va.subprocess, "run", run)
    monkeypatch.setattr(va, "_GEMINI_SIGNED_IN", [0.0, False])
    host = CycleHost(tmp_path, local="absent")
    assert "gemini" not in press(host, 3)
    assert asked == [], "never run: agy is not even asked"
    (clis / ".gemini" / "antigravity-cli").mkdir(parents=True)
    assert "gemini" not in press(host, 2), "run but signed out"
    assert asked == [["login", "--status"]], "and the answer is kept for a while"
    answer[0] = 0
    monkeypatch.setattr(va, "_GEMINI_SIGNED_IN", [0.0, False])
    assert press(host, 2) == ["gemini", CONFIGURED]
