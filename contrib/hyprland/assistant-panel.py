#!/usr/bin/env python3
"""A live terminal view of the voice-assistant conversation, for Hyprland.

The GNOME build shows the conversation in a Shell-extension side pane. Hyprland
has no equivalent, so this renders the very same data -- the transcript and the
status file the assistant already publishes -- in a terminal, and redraws the
instant either file changes. It is meant to run in kitty on a special
workspace (a scratchpad) toggled with SUPER+A, exactly like the music pane.

Pure stdlib on purpose: no GTK, no rich, nothing to install. It only reads the
state files, so several copies can run and none of them can disturb the
assistant.
"""
import json, os, sys, time, shutil

STATE      = os.path.expanduser("~/.local/state/voice-assistant")
TRANSCRIPT = os.path.join(STATE, "transcript.json")
STATUS     = os.path.join(STATE, "status")

R="\x1b[0m"; B="\x1b[1m"; D="\x1b[2m"
CLR="\x1b[2J\x1b[H"; HOME="\x1b[H"; HIDE="\x1b[?25l"; SHOW="\x1b[?25h"; EOL="\x1b[K"
def fg(n): return f"\x1b[38;5;{n}m"
# Colours are the terminal's own sixteen, not fixed ones, so the panel wears
# whatever theme the desktop is in (desktop-theme writes kitty's palette and
# kitty re-reads it on the spot): Dracula's colours under Dracula, shades of
# red under a red-on-black theme. The bright half is used throughout: on a
# near-monochrome theme the normal half is too dim to read as text.
GREY=fg(8); WHITE=fg(15); BLUE=fg(12); CYAN=fg(14); MAGENTA=fg(13)
GREEN=fg(10); YELLOW=fg(11); ORANGE=fg(9)      # the sixteen have no orange: bright red stands in
PLAIN=fg(7)                                    # the theme's ordinary text colour
I="\x1b[3m"
# Quiet text (tool steps, thinking, the key hints) is a real colour, dimmed,
# never the theme's own "comment" grey: that grey is the hardest thing to read
# in most themes, and dimming it as well made it worse. How far "dimmed" goes
# is kitty's dim_opacity, which the launcher sets for this window; GREY is
# kept for the rule under the header and the idle state.

STATES = {  # glyph + colour for the phase published in status.class[0]
    "off":       ("○", "off",       GREY),
    "ready":     ("●", "ready",     GREEN),
    "listening": ("◉", "listening", BLUE),
    "thinking":  ("◈", "thinking",  YELLOW),
    "speaking":  ("◆", "speaking",  MAGENTA),
}
BACKENDS = {"claude": "Claude", "gemini": "Gemini", "local": "Local", "network": "Network", "dsh": "Harness"}
ROLES = {  # colour + label + whether it is dimmed secondary text
    "you":       (BLUE,    "You",       False),
    "assistant": (WHITE,   "Assistant", False),
    "thinking":  (PLAIN + I, "· thinking",True),
    "tool":      (CYAN,    "· tool",    True),
    "system":    (ORANGE,  "· system",  True),
    # The command guard (judge_guard.py): a held command, a flagged page. Loud on purpose:
    # it marks the place in the conversation where the assistant had to stop and ask.
    "guard":     (ORANGE,  "⚠ GUARD",   False),
}

def read_json(path, default):
    try:
        with open(path) as f: return json.load(f)
    except Exception:
        return default

def wrap(text, width):
    out = []
    for para in text.replace("\t", "  ").split("\n"):
        line = ""
        for word in para.split(" "):
            if line and len(line) + len(word) + 1 > width:
                out.append(line); line = word
            else:
                line = f"{line} {word}".strip() if line else word
        out.append(line)
    return out or [""]

def render(cols, rows):
    status = read_json(STATUS, {})
    turns  = read_json(TRANSCRIPT, {}).get("turns", [])
    cls    = status.get("class") or []
    phase  = cls[0] if len(cls) > 0 else "off"
    backend= status.get("backend") or (cls[1] if len(cls) > 1 else "")
    # `model`/`effort` are Claude's settings; on a local backend the model is
    # the local one and there is no effort to show. Gemini's is its own (empty
    # when the CLI's default answers): never the local model's.
    if backend == "claude":
        model  = str(status.get("model", "")).title()
        effort = status.get("effort", "")
    elif backend == "gemini":
        model  = status.get("gemini_model", "")
        effort = ""
    else:
        model  = status.get("local_model", "")
        effort = ""
    glyph, label, colour = STATES.get(phase, ("·", phase, WHITE))
    state = label or phase                       # "listening", or "ready"/"off"
    ident = " ".join(p for p in (BACKENDS.get(backend, backend.title()), model) if p)

    left_plain  = f"Assistant · {state}"
    right_plain = ident + (f" · {effort}" if effort else "")
    pad = max(2, (cols - 2) - len(left_plain) - len(right_plain))
    left_col  = f"{B}{MAGENTA}Assistant{R} {D}·{R} {colour}{state}{R}"
    right_col = f"{WHITE}{ident}{R}" + (f" {D}·{R} {YELLOW}{effort}{R}" if effort else "")

    # The judge alarm (voice_assistant.py, JUDGE_ALARM): a standing warning under the header.
    alert = ""
    if status.get("judge") == "down":
        alert = (f"  {ORANGE}{B}⚠ judge down{R} {ORANGE}({status.get('judge_reason', '?')})"
                 f" {D}— turns go through unscreened{R}")
    head = [
        "  " + left_col + " " * pad + right_col,
        alert,
        f"{GREY}  {'─' * (cols - 2)}{R}",
    ]

    body = []
    for t in turns:
        col, name, dim = ROLES.get(t.get("role", ""), (WHITE, t.get("role", ""), False))
        body.append(f"{col}{B if not dim else D}{name}{R}")
        for ln in wrap(t.get("text", ""), cols - 3):
            body.append(f"  {col}{D if dim else ''}{ln}{R}")
        body.append("")

    foot = f"{D}{PLAIN}  SUPER tap: mic   SUPER+M: backend   SUPER+SHIFT+A: new{R}"
    avail = rows - len(head) - 1
    body = body[-avail:] if avail > 0 else []

    out = [HOME]
    for ln in head + body:
        out.append(ln + EOL + "\n")
    # pad to the bottom so stale lines from a longer previous frame are cleared
    for _ in range(rows - 1 - len(head) - len(body)):
        out.append(EOL + "\n")
    out.append(foot + EOL)
    sys.stdout.write("".join(out)); sys.stdout.flush()

SELF = os.path.realpath(__file__)

def mt(p):
    try: return os.stat(p).st_mtime
    except OSError: return 0.0

def sig():
    return (mt(TRANSCRIPT), mt(STATUS), shutil.get_terminal_size())

def main():
    sys.stdout.write(HIDE + CLR)
    last = None
    born = mt(SELF)
    try:
        while True:
            # The window lives for days; when this file is updated (git pull,
            # setup.sh), start over with the new code instead of drawing the
            # old layout until someone notices.
            if mt(SELF) != born:
                sys.stdout.write(SHOW + R)
                os.execv(sys.executable, [sys.executable] + sys.argv)
            s = sig()
            if s != last:
                render(s[2].columns, s[2].lines); last = s
            time.sleep(0.2)
    except KeyboardInterrupt:
        pass
    finally:
        sys.stdout.write(SHOW + R + "\n")

if __name__ == "__main__":
    main()
