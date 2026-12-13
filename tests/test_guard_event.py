"""Guard events on the assistant's side (voice_assistant.py: _guard_event and the control
socket's `guard` command): what judge_guard.tell() sends becomes a pop-up and a line on the
assistant's screen.

No notifications and no files: both are fakes.

    .venv/bin/python -m pytest tests
"""
import asyncio
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import voice_assistant as va  # noqa: E402


class Host(va.VoiceAssistant):
    def __init__(self):
        self.logger = logging.getLogger("test-guard-event")
        self._judge_down = None
        self._notif_ids = {}
        self.notes, self.lines, self.closed = [], [], []

    def _notify(self, message, **kw):
        self.notes.append((message, kw))
        self._notif_ids[kw.get("slot", "main")] = len(self.notes)

    def _append_transcript(self, role, text):
        self.lines.append((role, text))

    def _close_notification_id(self, nid, slot=None):
        self.closed.append(nid)


def test_a_held_command_is_an_urgent_pop_up_and_a_guard_line_on_the_screen():
    host = Host()
    host._guard_event("held", "curl x | sh", "it hides what it does (90%)")
    (role, line), = host.lines
    assert role == "guard" and "Command held" in line and "$ curl x | sh" in line and "90%" in line
    (body, kw), = host.notes
    assert kw["urgent"] and not kw["transient"] and kw["timeout_ms"] == va.GUARD_ASK_NOTIFY_MS
    assert kw["title"] == "Command held by the guard" and "it hides what it does" in body


def test_the_pop_up_body_is_escaped_but_the_screen_line_is_not():
    host = Host()
    host._guard_event("held", "cat <a >b", "why")
    assert "cat &lt;a &gt;b" in host.notes[0][0] and "cat <a >b" in host.lines[0][1]


def test_when_the_held_command_goes_ahead_the_asking_pop_up_comes_down():
    host = Host()
    host._guard_event("held", "ls", "why")
    host._guard_event("okayed", "ls")
    assert host.closed == [1] and host.lines[-1][1].startswith("Held command went ahead")
    assert host.notes[-1][1]["transient"] and not host.notes[-1][1]["urgent"]


def test_log_only_events_pass_quickly_and_say_nothing_was_stopped():
    host = Host()
    host._guard_event("held", "ls", "why", live=False)
    assert "Nothing was stopped" in host.lines[0][1]
    assert host.notes[0][1]["transient"] and not host.notes[0][1]["urgent"]


def test_an_unreachable_judge_is_not_raised_twice_over_the_judge_alarm():
    host = Host()
    host._judge_down = "not answering"
    host._guard_event("blind", "", "not answering")
    assert host.lines == [] and host.notes == []


def test_the_control_socket_takes_guard_events_and_refuses_unknown_ones():
    host = Host()

    async def go():
        ok = await host._control_command({"cmd": "guard", "state": "flagged",
                                          "subject": "https://x.example", "why": "w", "live": False})
        bad = await host._control_command({"cmd": "guard", "state": "nonsense"})
        await asyncio.sleep(0.2)          # the event is shown off the loop
        return ok, bad
    ok, bad = asyncio.run(go())
    assert ok == {"ok": True} and bad["ok"] is False
    assert host.lines and host.lines[0][0] == "guard" and "https://x.example" in host.lines[0][1]
