# Voice Assistant for Linux

**A hands-free voice assistant for the Linux desktop.** Speech recognition,
end-of-turn detection and speech synthesis all run locally on your CPU. The
language model runs on your own GPU, or through Claude, or both — whichever
this machine can manage. Tap a key, talk, and it answers out loud and acts on
your system.

Built for **Wayland**, with key bindings and a status indicator for **Hyprland**
and **GNOME**. No cloud speech services, no wake word listening to the room, no
account required for the parts that hear you.

```
mic ─▶ capture thread ─▶ Silero VAD ─▶ smart-turn v3 (has the user finished?)
                      └▶ Moonshine STT (transcribes while you talk)
                                    │
                                    ▼
   local Qwen3.8-27B  ·or·  a model on the LAN  ·or·  Claude Code CLI
                  (own loop ·or· DeepSeek Harness)
                                    │
                                    ▼
                      Pocket TTS ─▶ one persistent PipeWire stream
```

Tap **SUPER** to start listening. Speak. It answers.

Below, **SUPER** means the toggle key: bare SUPER on Hyprland, the SUPER+ALT
chord on GNOME — see [Desktop](#desktop).

---

## Is this what you are looking for?

**Yes, if you want:** a voice interface to your Linux desktop that can run
shell commands; speech recognition and synthesis that never leave the machine;
a local LLM assistant with a voice; a hands-free front end to Claude Code; or
something to talk to while your hands are busy.

**No, if you want:** a wake word ("hey computer") — this is push-to-talk by
design, so nothing is transcribed until you ask; a phone or smart-speaker
appliance; Windows or macOS support; or X11.

**Partly offline.** Speech in and speech out are always local. The *thinking*
is local only if you have the GPU for it; otherwise it goes to Claude. See
[Privacy](#privacy-and-what-leaves-the-machine) for exactly what crosses the
network in each mode.

## Contents

- [Quick start](#quick-start) · [Requirements](#requirements) · [How it works](#how-it-works) · [Features](#features)
- [Control](#control) · [LLM backends](#llm-backends-claude-or-a-local-qwen38-27b)
- [Speech recognition](#speech-recognition) · [End of turn](#end-of-turn) · [Speech synthesis](#speech-synthesis) · [Making text speakable](#making-text-speakable)
- [Knowing that time passed](#knowing-that-time-passed) · [Turn router](#turn-router) · [Web search](#web-search) · [Weather](#weather) · [Seeing](#seeing-the-look-tool) · [Desktop](#desktop) · [Configuration](#configuration)
- [Privacy](#privacy-and-what-leaves-the-machine) · [Power and GPU passthrough](#power-suspend-and-gpu-passthrough) · [Troubleshooting](#troubleshooting)
- [Addendum: for the next reader, human or model](#addendum-for-the-next-reader-human-or-model)

## Quick start

```bash
git clone https://github.com/fursman/Assistant.git ~/voice-assistant
cd ~/voice-assistant
./setup.sh
systemctl --user start voice-assistant.service
```

`setup.sh` installs the CPU pipeline on any machine and, if it finds an NVIDIA
GPU with enough VRAM, additionally builds llama.cpp with CUDA, downloads the
model and installs the model server. It also sets up whichever desktop it finds
itself on: on GNOME the key bindings and the top-bar indicator are installed
outright (log out and in once to load the indicator); on Hyprland it prints the
one line to add to `hyprland.conf`.

It is idempotent — re-run it whenever something is missing.

```bash
./setup.sh --no-llm         # skip the local model even if the GPU qualifies
./setup.sh --desktop        # redo only the key bindings and indicator
./setup.sh --rebuild-llama  # rebuild llama.cpp
./setup.sh --reinstall      # recreate the Python venv from scratch
./setup.sh --sleep-units    # only the suspend/resume units
```

Verify with `./test_installation.py`.

## Requirements

- **Linux with Wayland.** Hyprland and GNOME get key bindings and a status
  indicator from `setup.sh`; any other compositor works with two commands bound
  by hand.
- **PipeWire**, and a notification server. GNOME and KDE have one built in; on
  Hyprland or Sway run swaync, mako or dunst.
- **Python 3.11+**
- **Either** the [`claude` CLI](https://claude.ai/install.sh) (installed for you
  by `setup.sh`) **or** an NVIDIA GPU with ≥ 16 GB of VRAM for the local model.
  Google's Antigravity CLI (`agy`) is a further option, for Gemini.
- **Disk:** ~1.5 GB for the Python venv, ~700 MB of speech models, a further
  ~14 GB if you install the local LLM.

Neither backend is mandatory at build time — install both and the assistant
picks per query.

## How it works

1. **SUPER** toggles voice mode. The status bar shows the state (a waybar module
   on Hyprland, a top-bar indicator on GNOME); chimes mark the edges.
   **SUPER+M** swaps which model answers, through every one there is: the
   local model, each model server on the LAN, Claude; **SUPER+SHIFT+A** starts a new
   conversation. You can also just type: `assistant <question>` joins the same
   conversation from a terminal.
2. **Silero VAD** watches the mic. Speech has to persist for ~96 ms before a
   turn starts, so a cough does not trigger one.
3. **Moonshine** transcribes *while you are still speaking*, so when you stop
   only the tail is left to decode — about 0.4 s for a short command.
4. **smart-turn v3** decides you have finished, from the sound of the sentence
   rather than a stopwatch. It hears the difference between "turn the lights
   off" and "turn the lights off and…".
5. The transcript goes to **Claude Code** or a **local Qwen3.8-27B**, whichever
   this machine is set up for, and the model can run commands to answer.
6. **Pocket TTS** synthesises the reply clause by clause and plays it through a
   single PipeWire stream, so speech starts as soon as the first few words exist
   and there are no gaps between sentences.
7. **Everything lands in the top-bar transcript as it happens** — what you said,
   the model's reasoning when it reasons, each tool call with the reason and the
   exact command, and the reply clause by clause. Notifications only carry
   status. Left click the robot to read along; right click for the controls.

The same switch is a spoken command: "switch to Claude" (or "hosted"), "switch
to Gemini" (or "antigravity", "argon"), "go back to the local model", "switch to
the network model" (or "the cluster"), "use the harness". The reply names the tier only ("Switched to the network model."). It is handled by the assistant before any model sees
it, with the recogniser's usual misses accepted ("clog", "clawed" and "cloud"
are all Claude). That matters because a model with a shell will otherwise do it
the hard way: the harness once found `voice-llm claude` and ran it from inside
its own tool call, which restarted the service it was running in, mid-sentence.
The shell tool now runs any command that would stop or restart the assistant
detached and a few seconds later, so the reply finishes first.

## Features

- **Semantic end of turn** — an 8.7 MB audio classifier, not a silence timer.
  ~0.45 s of dead air after you stop instead of ~2.7 s, and it holds through a
  mid-sentence pause instead of cutting you off.
- **Three tiers, chosen automatically** — the local model when this machine can
  hold it, else a model elsewhere on the LAN if one is configured, else Claude,
  with a per-query fallback to Claude while a model is down.
- **Two harnesses for a llama-server** — the assistant's own tool loop, or the
  [DeepSeek Harness](https://github.com/deepseek-ai/deepseek-harness) running
  locally against the same server, with the assistant's web tools plugged
  in over MCP.
- **Speech recognition and synthesis on the CPU** — they keep working while the
  dGPU is passed through to a VM.
- **Streaming everywhere** — transcription during speech, synthesis during
  generation, playback during synthesis.
- **Runs commands** — both backends can act on the system, and both are told the
  input is a transcript that might be wrong.
- **Repairs proper nouns** — a vocabulary file fixes names the recogniser cannot
  be expected to know.
- **Abortable** — tap SUPER again; speech stops mid-word without a click and the
  model is interrupted rather than killed.
- **Audible turn-taking** — the same chime that arms voice mode plays again when
  the microphone goes live after a reply.
- **Ask by voice or by keyboard**, in one conversation.
- **A live transcript in the top bar** — you, the model's thinking, every tool
  call headed by its reason with the exact command beneath, and the reply as it
  streams. Select across it with the mouse and Ctrl+C; click a code block to
  copy it; one button copies the whole thing.
- **Change the Claude model or effort out loud** — "switch to fable", "set the
  effort to high". The session is resumed, so nothing said so far is lost.
- **Knows when time passed** — after a long gap, a restart or a reboot, the
  model is told so, and only then, so it stops describing last night's browser
  windows as though they were still open.
- **Systemd user service**, a **status indicator** whose header says what is
  happening and which model is answering, and **desktop notifications** for
  status only: tool calls, model changes, errors. They dismiss themselves; the
  transcript is the record.

## Control

```bash
voice-assistant-ctl status       # service, voice state, backend, session
voice-assistant-ctl start|stop   # the systemd user unit
voice-assistant-ctl restart      # reload it
voice-assistant-ctl toggle       # same as tapping SUPER
voice-assistant-ctl new-session  # start a fresh conversation
voice-assistant-ctl logs -f      # follow
voice-assistant-ctl test         # installation checks
voice-assistant-ctl backend …    # passes through to voice-llm

voice-llm status                 # what backend is configured, and what it resolves to
voice-llm auto                   # local model if this machine can run it, else network, else Claude
voice-llm qwen                   # force the local model (starts the server)
voice-llm network                # the model at VOICE_ASSISTANT_NETWORK_URL (the swap key's last one)
voice-llm dsh                    # the local model, driven by the DeepSeek Harness
voice-llm claude                 # force Claude and stop the server (frees the GPU)
voice-llm gemini                 # force Gemini: Google's Antigravity CLI (agy), signed in once
voice-llm logs                   # the model server's own log
voice-llm discover               # model servers on the LAN: the swap key's network stops
```

Say **"new conversation"** (or "start over", "forget everything", "fresh start")
to clear the context by voice. Say **"switch to fable"** (or opus, sonnet,
haiku) or **"set the effort to extra high"** (low, medium, high, xhigh, max) to
change what answers; see [Swapping models](#swapping-models). Say **"switch
speech to local"** (or "use network speech") to move recognition and synthesis
off or back onto the LAN boards; see [Speech on the LAN](#speech-on-the-lan).

### Asking from a terminal

`assistant` talks to the running service over a control socket, so a typed
question lands in the **same conversation** as a spoken one — same history, same
session, same tools. Ask out loud, follow up by typing, and either can refer to
what the other said.

```bash
assistant what is using all my disk space
assistant "remind me what we decided about the tomatoes"
echo "summarise this" | assistant          # reads stdin when given no words
assistant --image ~/Downloads/x.png "what is this"   # send a picture with the question
assistant --speak "and read that one out"  # typed questions are silent by default
assistant --status                         # model, servers (network ones too), voice state, speech, session
assistant --new                            # start a fresh conversation
assistant --voice-only on                  # ignore voices but yours (off, toggle)
assistant --speech toggle                  # speech on the LAN boards or this machine (local, network)
assistant --json                           # the raw reply, for scripting
```

### Swapping models

**SUPER+M** cycles through every model that is here right now — the local
one, then each model server on the LAN, then Claude — and shows you which one
you landed on ("Network · qwen3.8-27b · llm-4060"; the server's name, or its
address, appears once there is more than one to tell apart). Local counts when
`auto` would consider this machine able to run it (a server answers, or a
qualifying GPU and an installed unit); Claude when the CLI is installed.

The network stops are the configured server (`VOICE_ASSISTANT_NETWORK_URL`)
first, then whatever the assistant has found on the LAN, by address and port.
It looks in the background — at start, every five minutes
(`VOICE_ASSISTANT_NETWORK_DISCOVER_INTERVAL`) and again after each swap — with
the same scan as `voice-llm discover`, so a server that comes up is a stop
within minutes, without a restart. The key never waits for a scan: it reads the
last list and asks only the server it is about to land on for `/health`
(0.5 s). One that does not answer is skipped; one that is still loading is a
stop, with the "loading, Claude answers meanwhile" note, since it is about to
be useful. Landing on a different server writes its URL and model name back to
the env file, so a restart comes back to it and `voice-llm status` agrees.
With one server it is local, network, Claude as it always was; without a GPU
it goes network, Claude. The same thing from a terminal:

```bash
assistant --swap                 # local -> each network server -> OpenAI -> Claude -> Gemini -> local
assistant --backend network      # or local, openai, claude (hosted), gemini, dsh, auto
assistant --model fable          # or opus, sonnet, haiku
assistant --effort xhigh         # or low, medium, high, max
```

**Claude's model and effort change the same way**, by voice ("switch to fable",
"set the effort to extra high"), from the indicator's Model and Effort submenus
with the current one ticked, or with the flags above. Both are handed to the CLI
at spawn, so the persistent process is replaced when either changes -- but its
session id is kept and passed to `--resume`, so the new model picks the
conversation up where the old one left off. Switching mid-thought costs nothing.

The choice is written to `~/.config/voice-assistant/env`, so it survives a
restart and `voice-llm status` agrees with it. Switching *to* the local model
starts the server if it is not up, and Claude answers the ~35 s it takes to
load. Nothing is ever stopped by the swap: `voice-llm claude` remains the
deliberate way to free the card for GPU passthrough.

Each backend keeps its own thread. Swapping mid-conversation means the model you
switch to has not heard what the other one did. The llama-server tiers share
one: from one network server to another (or to the local model) the new model
gets the same history, tool calls included, as a switch between local and
network always did.

## LLM backends: local, network or Claude

Three tiers, by where the model runs:

- **local** — llama-server on this machine (`VOICE_ASSISTANT_LOCAL_URL` / `_MODEL`).
- **network** — an OpenAI-compatible llama-server elsewhere on the LAN
  (`VOICE_ASSISTANT_NETWORK_URL` / `_MODEL`). No URL, no network tier. Without
  a model name the assistant asks the server (`/v1/models`). It gets the same
  tools, prompt and history handling as the local tier, and is told its own
  model name and address when asked who it is. The URL is the network
  tier's *current* server: the swap key moves it along every server on the
  LAN (see [Swapping models](#swapping-models)). Finding them is
  `voice-llm discover` (`llm_discovery.py`, the same code the assistant runs
  in the background): ports 8080, 8081 and 8082 on this machine's /24
  (`VOICE_LLM_DISCOVER_PORTS` to change), 0.3 s connect timeouts in
  parallel, so about two seconds; a host counts when its `/v1/models` names a
  model, and this machine and its configured local server are left out. A
  server that is still loading answers 503 to everything, so it turns up on
  the scan after it is ready. When none is configured, `setup.sh` runs it,
  lists what it found and, at a terminal, asks before adding the first (or
  another by number) to the env file; otherwise it prints the lines to add.
  A URL already set is never replaced.
- **openai** — OpenAI's own API, driven by the same tool loop as the two
  llama-server tiers. It exists only when `VOICE_ASSISTANT_OPENAI_API_KEY` and
  `VOICE_ASSISTANT_OPENAI_MODEL` are both in the env file; then it is a stop on
  the swap key, after the LAN servers. The key goes to that API and nowhere
  else, and choosing it leaves `VOICE_ASSISTANT_NETWORK_URL` alone. The stop is
  skipped when the API does not answer for that key and model (no internet, a
  refused key, an unknown model). Its request carries none of llama.cpp's
  extras and no sampling settings. Built against a stand-in: no real OpenAI
  reply has been tried yet.
- **hosted** — the Claude Code CLI (`claude`; "hosted" is accepted as a name).
- **gemini** — Google's [Antigravity CLI](https://antigravity.google/docs/getting-started?tab=cli)
  (`agy`), a hosted agent like Claude with its own shell, files and web, on
  the Google account it is signed in with (a paid Google AI Pro plan carries
  Gemini 4 Argon). Install with `curl -fsSL https://antigravity.google/cli/install.sh | bash`,
  run `agy` once in a terminal to sign in, and it is a stop on the swap key.
  `VOICE_ASSISTANT_GEMINI_MODEL` picks a model slug from `agy models`; unset,
  the CLI's default answers. The CLI takes no system prompt, so the voice
  persona is written to `AGENTS.md` in `~/.local/state/voice-assistant/gemini`,
  where it runs. It is never a fallback: that stays Claude.

The backend is `auto` by default:

1. A model server that already answers at the local URL wins.
2. Otherwise, an NVIDIA GPU with ≥ 15000 MiB and an installed `qwen38.service`
   means **local**.
3. Otherwise **network**, when `VOICE_ASSISTANT_NETWORK_URL` is set -- even if
   it is not answering right now: that costs only the per-query fallback.
4. Otherwise **Claude**.

Under `auto`, a local server that comes up later takes over from network or
Claude on its own.

A llama-server tier is driven by its harness: `VOICE_ASSISTANT_LOCAL_HARNESS`
and `VOICE_ASSISTANT_NETWORK_HARNESS`, `native` (the assistant's own tool loop,
the default) or `dsh` (the DeepSeek Harness). `dsh` as a backend
(`voice-llm dsh`, `assistant --backend dsh`, "switch to the harness") is kept
from before tiers and means the local tier under the DeepSeek Harness,
whatever `_LOCAL_HARNESS` says.

While the local or network server is loading or down — 5 s warm, ~35 s from cold, so most of one
boot — individual questions go to Claude with a distinct chime and a
notification saying so (`VOICE_ASSISTANT_LLM_FALLBACK`), and the assistant
switches over on its own the moment the model is ready. No restart, and no dead assistant during boot.

| | Claude Code CLI | local Qwen3.8-27B | Qwen3.8-27B under the DeepSeek Harness |
|---|---|---|---|
| first token | ~0.9 s (persistent process) | 0.45–0.71 s | ~0.15 s warm, 3–4 s on a fresh runtime |
| shell / filesystem | yes | yes (`run_shell`) | yes (persistent `bash`, `str_replace_editor`) |
| web access | yes | `web_search` / `fetch_page` / `weather` | the same three, over MCP |
| images | reads image files | `look`, on a server with vision ([Seeing](#seeing-the-look-tool)) | no |
| network required | yes | no (search excepted) | no (search excepted) |
| VRAM while running | 0 | ~15.3 GB of 16 GB | ~15.3 GB of 16 GB |

**The local model has shell access too.** A `run_shell` tool gives it the same
reach as the Claude backend, which already runs with
`--dangerously-skip-permissions`. Every command is logged:

```bash
grep run_shell ~/.local/state/voice-assistant/voice-assistant.log
```

(`journalctl -p warning` does *not* filter these: systemd tags everything the
service writes to stdout as `info`, so the Python level is only text in the
line.) Set `VOICE_ASSISTANT_LOCAL_TOOLS=0` for an answer-only assistant.

Both backends are told that their input is an automatic transcript that can
contain recognition errors, and to confirm before anything irreversible.

### The DeepSeek Harness (`dsh`)

`voice-llm dsh` (or `assistant --backend dsh`) drives the **same
local llama-server** through the
[DeepSeek Harness](https://github.com/deepseek-ai/deepseek-harness), DeepSeek's
open-source agent runtime, instead of the assistant's own tool loop. Same model,
different harness: its agent loop, a persistent `bash`, a file editor, and the
assistant's `web_search` / `fetch_page` / `weather` served to it as an MCP server
(`dsh_web_mcp.py`). Nothing leaves the machine except the searches.

`setup.sh` installs it with `pip install deepseek-harness-sdk`; the wheel bundles
the `dsh` runtime (~260 MB unpacked), so no Node.js is needed. The assistant
launches `dsh --profile sdk-minimal` as a subprocess speaking JSON-RPC on stdio,
points the stock DeepSeek adapter at the active tier's server (`http://127.0.0.1:8081`
for local; it speaks
OpenAI-style chat completions, which is what llama-server serves) and overlays a
patch it writes into `~/.local/state/voice-assistant/dsh/` at every start.
Measured here: the runtime boots in ~1 s; the first prompt on a fresh runtime
(~2K tokens of tool schemas and persona, nothing cached) takes 3–4 s to first
token; warm turns ~0.15 s.

Four properties of the runtime shape how it is driven:

- **No cancel in the SDK protocol.** The only way to stop a turn is to close the
  runtime, so an abort (tap SUPER) costs a respawn on the next question.
- **A new runtime does not resume its session.** The session log is written, but
  a fresh process given the same id starts from nothing (measured). So the
  assistant keeps the transcript itself (`dsh_transcript.json`) and seeds every
  new runtime with a recap of the recent exchanges. That also covers the minimal
  profile's lack of compaction: past `VOICE_ASSISTANT_DSH_ROTATE_TOKENS` (24000)
  of prompt, the harness gets a fresh session with a recap rather than running
  into the 32K context.
- **No tool-call cap of its own.** Two runaways were measured: the same Wikipedia
  URL fetched 25 times until the prompt outgrew the context, and the same
  Gutenberg search run 21 times for a book that is not on Gutenberg. So an
  identical call may now run twice in a turn and the third ends it, with
  `VOICE_ASSISTANT_DSH_MAX_TOOL_CALLS` (500) as the backstop for loops that vary
  their wording. The assistant says why it stopped, and the exchange goes into
  the transcript so the respawned runtime does not start over.
- **A context overflow used to be permanent.** Rotation only ran after a
  *successful* turn, so one overflow left every later turn failing until the
  service was restarted. An overflow now rotates the session and retries once.

Every command it runs is logged like the native loop's: `grep 'dsh tool'` in the
log. The harness's minimal profile runs with full access, the same stance as the
other two backends.

### Why this model and these flags

- **`unsloth/Qwen3.8-27B-GGUF`, `UD-IQ4_XS` (13.27 GiB).** The largest quant that
  still fits in 16 GB. Measured against `UD-Q3_K_XL` (12.24 GiB) it is both
  *better quality and faster* — 35.2 vs 32.9 tok/s — because the i-quant kernels
  unpack faster than Q3_K on Ampere. `UD-Q4_K_S` (14.30 GiB) leaves no room for
  the KV cache.
- **MTP speculative decoding is worth ~900 MB of VRAM**: 24.4 → 35.2 tok/s
  (+48%), draft acceptance ~0.56. The draft head is embedded in the Unsloth GGUF
  (`blk.64.nextn.*`), so no separate draft model is needed.
- **`--spec-draft-n-max 2`, not 3.** Depth 3 *lowers* throughput to 31.2 tok/s as
  acceptance falls to 0.40.
- **Only 16 of 64 layers hold KV** (`full_attention_interval=4`; the other 48 are
  Gated DeltaNet with a context-independent state), so 32K context costs only
  ~1.1 GB at `q8_0`.
- **`--ctx-checkpoints 0`.** This is a hybrid recurrent model, so llama-server
  snapshots ~150 MB of recurrent state at fixed points of every prompt pass —
  measured ~195 ms each, twice per turn, which was most of what a warm turn spent
  before its first token. Turning them off drops the prompt phase from 0.4–0.9 s
  to ~0.1 s. The cost is re-processing the ~590-token prefix when a conversation
  starts, which it already did in practice.
- **Thinking is off by default.** Qwen3.8 reasons by default and for voice that is
  pure latency. `/no_think` in the prompt does *not* work on this model; the
  `enable_thinking` jinja kwarg is what gates it
  (`VOICE_ASSISTANT_LOCAL_THINK=1` to turn it back on).

## Speech recognition

[Moonshine](https://github.com/usefulsensors/moonshine), `medium_streaming` by
default. Two reasons it beats Whisper here: its encoder is variable-length
(Whisper zero-pads every clip to 30 s, so a 2-second command costs the same as a
30-second one), and its streaming models transcribe *during* speech, leaving
only a flush when you stop.

Measured on **real human speech** (24 LibriSpeech utterances) and on command
audio synthesised with a different TTS than this project's own:

| model | LibriSpeech WER | command WER | flush after speech |
|---|---|---|---|
| tiny_streaming | 16.1% | 9.8% | 0.02 s |
| small_streaming | 11.5% | 9.2% | 0.17 s |
| **medium_streaming** | **7.8%** | **5.7%** | 0.76 s |

An earlier round of testing concluded medium bought nothing over small. That was
an artifact: the test audio came from Kokoro, this project's own TTS, and it is
clean and uniform enough that even *tiny* nearly matches *small* on it.
**Do not rank ASR models on audio produced by your own synthesiser.**

Because the model runs while you talk, its size is nearly free in perceived
latency. Those decoding passes are not optional bookkeeping — they *are* the
transcription. Suppressing them and asking for the text at the end returns an
empty string, because the decoder is incremental. What
`VOICE_ASSISTANT_MOONSHINE_UPDATE_INTERVAL` (0.25 s) controls is how much is left
to decode when you stop talking:

| interval | wait after the last word (2 s / 10.4 s utterance) |
|---|---|
| 0.50 s | 0.65 s / 2.04 s |
| **0.25 s** | **0.46 s / 1.71 s** |

for the same total CPU. The library raises the interval on its own when a pass
costs more than it, so a slow machine degrades to batch behaviour rather than
falling further behind on every pass.

### Names the recogniser cannot know

Moonshine takes no hotword list and no initial prompt, so proper nouns come back
as whatever ordinary words they sound like. In one session it produced
"Communication and Securities Establishment" for the Communications Security
Establishment. Those are close misses, and close misses are repairable after the
fact.

Put one term per line in `~/.config/voice-assistant/vocabulary.txt` (`#` for
comments) — people, places, products, jargon, your own surname:

```
Hyprland
PipeWire
Moonshine
```

Matching is deliberately timid, because a wrong correction is worse than the
original. Only near-misses are touched, an exact word is left alone, and a
window that is already correct is never rewritten. Terms are matched against
windows of one to four words, not just their own length, because the recogniser
splits and joins words as readily as it mishears them — "Moonshine" arrives as
"moon shine". `VOICE_ASSISTANT_VOCABULARY_RATIO` (0.80) is how close a near-miss
has to be; lower starts rewriting ordinary words that merely rhyme with
something on the list. It cannot help with a miss that is not phonetically
close.

### The Whisper fallback

If Moonshine fails to load, the assistant falls back to
[faster-whisper](https://github.com/SYSTRAN/faster-whisper) (`small` by default)
without stopping. The device is decided at runtime: CUDA when the dGPU is
actually usable, CPU otherwise. A hardcoded `cuda` would abort the whole
assistant the moment the card was handed to a VM. Set
`VOICE_ASSISTANT_STT_ENGINE=whisper` to use it deliberately, which is also the
better choice for long-form dictation.

## End of turn

`smart-turn v3.2` from [pipecat](https://github.com/pipecat-ai/smart-turn)
(BSD-2-Clause): a Whisper-tiny encoder and a classifier head, 8.7 MB, int8. It is
asked "did that sound finished?" at a schedule of checkpoints, and **the bar
comes down as the pause lengthens**:

| silence so far | probability needed to end the turn |
|---|---|
| 0.45 s | 0.90 |
| 0.70 s | 0.70 |
| 1.10 s | 0.40 |
| 1.60 s | 0.20 |
| 2.00 s | ends regardless |

That shape is the point. A mid-sentence breath is short, so early on the model
has to be nearly certain before it cuts you off; a pause that keeps going is
itself evidence the turn is over. A flat threshold at 0.2 s ended turns on
ordinary pauses in natural speech. A finished sentence scores 0.98–0.99, so it
still ends at the first checkpoint.

Measured on 650 real human utterances from the project's own test set: **92.9%
accurate** (7.9% false-complete, 6.3% false-incomplete), 60–120 ms per call on
this CPU. v3.0 scores 82.5% on the same data — v3.2 is the one to use.

The effect on a turn: **~2.7 s of dead air after the last word becomes ~0.45 s**,
while mid-sentence pauses of 0.3, 0.5 and 0.8 s all survive (measured). A false
trigger, which used to cost a full silence timeout, resolves in about the same
0.4 s, because silence scores 0.99 "complete" and the empty transcript is
discarded.

Silence is timed from the end of the last 32 ms speech window, in samples,
so a checkpoint fires within one 64 ms read of the time it names. It used to be
counted in 0.2 s chunks, where one speech window anywhere in a chunk made the
whole chunk speech: the nominal 0.35 s checkpoint really came 0.4–0.57 s after
the last word, and adding up 0.2 s floats moved the 1.6 s checkpoint to 1.8 s
and the 2.5 s timeout to 2.6 s. Each smart-turn call is also started 0.12 s
before its checkpoint (`VOICE_ASSISTANT_SMART_TURN_LEAD`), on the audio heard
so far, so its 60–120 ms is spent waiting anyway; its score hardly moves with a
few more tenths of silence (measured on 538 real clips with 0–1.8 s of trailing
silence or fan-like noise).

**How the schedule was chosen (2026-09-22).** In 354 logged turns, 59% ended
at the first checkpoint, but **20% sat through every checkpoint to the
timeout**, and those were finished sentences ("Cool.", "It is damp out
today."). smart-turn scored p≈0.01 on them all the way down. Why is not known
yet (see saved turns below). So the later bars come down and the timeout moves
to 2.0 s: replayed on the log, 22 more turns end early, and 3 of the 45 pauses
you went on from would have been cut.

The first checkpoint is where cut-offs happen, and it did not move. A pause
*between* two sentences scores as high as the end of a turn (0.98+), so no
probability bar tells them apart; only time does. Replayed with real Silero
and smart-turn on 150 multi-sentence clips from pipecat's test set:

| first checkpoint | clips ended at a pause between sentences |
|---|---|
| old code, "0.35 s" | 59% |
| 0.30 s | 69% |
| 0.40 s | 64% |
| **0.45 s** | **59%** |

So 0.45 s cuts you off no more often than before. If you would rather have
snappier turns and more cut-offs, start the schedule at 0.30:
`VOICE_ASSISTANT_SMART_TURN_CHECKPOINTS="0.30:0.90,0.70:0.70,1.10:0.40,1.60:0.20"`.
If it cuts you off, raise the early bars:
`VOICE_ASSISTANT_SMART_TURN_CHECKPOINTS="0.6:0.95,0.9:0.8,1.4:0.6,1.9:0.5"`.
A false "unfinished" only costs the wait to the next checkpoint.

**Saved turns.** `VOICE_ASSISTANT_SAVE_TURNS=1` keeps every recorded turn as a
16 kHz WAV in `~/.local/state/voice-assistant/turns/`, plus one line in
`turns.jsonl` with what smart-turn said at each checkpoint, what ended the turn
and the transcript. Only the newest 300 are kept (`_SAVE_TURNS_KEEP`). It is off
by default because it is a recording of everything you say to the assistant;
it is the way to find out why some finished turns score "unfinished".

Set `VOICE_ASSISTANT_SMART_TURN=0` to go back to the timeout alone.

**Voice unlock.** On by default (`VOICE_ASSISTANT_VOICE_UNLOCK=0` turns it
off), it lets you unlock hyprlock by voice (`voiceprint.py`). The lock screen shows a random four-word phrase. Saying
it unlocks the screen only if the words match and the voice matches yours. The
voiceprint is learned from your ordinary turns while the screen is unlocked:
speaker embeddings from a 26 MB WeSpeaker model, downloaded on first use. It
stores the numbers in `~/.local/state/voice-assistant/voiceprint.npz` and
never the audio. A turn that sounds like someone else is left out. Voice unlock
is ready after 8 turns and stops learning at 20. Every attempt gets a new
phrase, so a recording of an earlier unlock does not work, and an attempt is
the phrase and little else (at most 3 more words, under 10 s), so a recording
of your voice cannot carry someone else reading it. After 5 tries in a
voice that isn't yours, voice unlock is off until that lock ends. Every attempt
is logged with its score. While the screen is locked, nothing else gets
through: anything that isn't close to the phrase on screen (saying "unlock"
alone is not) is dropped without a sound and never reaches a model, and that
holds even if the voiceprint model fails to load. While the screen is locked
and dark, or covered by something drawn over the lock, saying anything in your
own voice wakes it so you can read the phrase; another voice leaves it dark.
`setup.sh` installs `contrib/voice-unlock/voice-unlock-phrase` in
`~/.local/bin`; the lock screen shows it with a hyprlock label,
`text = cmd[update:1000] ~/.local/bin/voice-unlock-phrase` (the Ubuntu
desktop setup's `hyprlock.conf` has one). Treat
it as a convenience at home, not security: a convincing clone of your voice
reading the phrase would pass. To start the voiceprint over, delete
`voiceprint.npz`.

**Voice-only.** For a laptop in a shared room, or a TV that talks: with
voice-only on, a turn in a voice that isn't yours is dropped without a sound,
like a locked screen's, and never reaches a model. Turn it on and off with
**SUPER+CTRL+V**, `assistant --voice-only on|off|toggle`, the indicator menus,
or by saying **"only listen to me"** / **"listen to everyone"** (with it on,
only you can turn it off). It starts from `VOICE_ASSISTANT_VOICE_ONLY` (default
`0`) and each toggle writes its choice back to the env file, so it survives a
restart. It uses the same voiceprint as voice unlock and loads it whenever
either is on, but it does not need voice unlock, which has its own setting.
Until the voiceprint is ready (8 turns), voice-only lets everything
through and keeps learning, and says so when you turn it on; after that only
turns that pass are learned from. A turn passes at a score of 0.45
(`VOICE_ASSISTANT_VOICE_ONLY_THRESHOLD`), lower than the unlock's 0.6 because
a mistake costs a repeated sentence, not an open screen: your own turns have
scored 0.54–0.91, other people 0.1–0.2, TTS voices through a speaker about 0.
A turn under 1.5 s ("yes", "stop") scores lower even in your voice, so it is
held to 0.35 instead and only a clearly different voice is dropped. Only the
first 8 s are judged, alongside transcription, so the check adds no delay.
Every decision is logged (`Voice-only: voice 0.71 vs 0.45 ok`). The status
file carries `"voice_only": true` and a `voice-only` class for the bar.

## Speech synthesis

**[Pocket TTS](https://github.com/kyutai-labs/pocket-tts)** (kyutai, ~100M) is
the default, because it is the one engine that stays comfortably faster than
realtime on a thermally capped laptop CPU. Measured on the same four sentences
with the CPU held at ~1.4 GHz:

| engine | real-time factor | verdict |
|---|---|---|
| **Pocket** | **0.48** | default |
| Kokoro v1.0 (fp32) | 1.23 | slower than speech itself |
| Supertonic 3 | 1.90 | optional, `pip install supertonic` |

Anything at or above 1.0 drains the playback queue at every sentence boundary,
and no amount of buffering or thread splitting fixes a synthesiser slower than
the speaker. Below 1.0 the same machine sounds fluent. Weights (~440 MB)
download from Hugging Face on first load.

Output goes through **one persistent PipeWire stream** rather than a `pw-play`
per sentence: measured 85 ms of silence at every sentence boundary before, 0 ms
now, first word at ~30 ms instead of ~150 ms, and aborting fades out in 5 ms
instead of cutting the waveform mid-cycle.

**Speech is streamed.** Pocket's audio is played as it is decoded, 80 ms at a
time, instead of after the whole sentence has been made: from the moment a
sentence is handed to the synthesiser to the first sound went from 1.4 s
(median of 210 turns, 2.8 s at p90) to ~0.17 s plus the prebuffer. Pocket
cannot be cancelled mid-sentence, so a sentence cut short by a barge-in is
finished in the background, and the next one waits for it rather than running
beside it (`VOICE_ASSISTANT_TTS_STREAM=0` synthesises whole sentences again).

The first unit of a reply is allowed to end at the first comma with four
words before it, because waiting for a full stop put seconds between the
model's first token and the first sound. A short prebuffer
(`VOICE_ASSISTANT_TTS_PREBUFFER`, 0.35 s, bounded by a 1.2 s deadline) absorbs
a thermal dip without stalling the reply. Every spoken reply logs
`Playback: N gaps mid-reply, M device underruns`; a gap is the queue running
dry because synthesis fell behind.

After playback the mic is held shut for `VOICE_ASSISTANT_TTS_TAIL_GATE` (0.35 s)
to swallow the room's tail rather than transcribe the assistant's own voice.
This used to be "wait for three quiet chunks", which threw away your reply
whenever you answered promptly — exactly when the assistant had asked a
question.

### Voices, and cloning one

The default voice is **Kokoro's `af_heart`, cloned into Pocket**: 16.5 s of
Kokoro speech run through Pocket's audio-prompt encoder and exported as
`voices/af_heart.safetensors`. A saved state loads in ~0 s and does **not**
require the gated voice-cloning weights — only *making* a new one does — so it
works on a machine that never logged in to Hugging Face.
`voices/af_heart_reference.wav` is the clip it came from, for regenerating it.

`VOICE_ASSISTANT_POCKET_VOICE` takes any of three things: a name matching a
`.safetensors` file in `voices/`, one of Pocket's presets (`alba`, `azelma`, …),
or a path to an audio clip to clone on the spot.

### The other two engines

`VOICE_ASSISTANT_TTS_ENGINE=kokoro` selects
[Kokoro](https://github.com/thewh1teagle/kokoro-onnx) v1.0 ONNX at **full
precision, deliberately**. The onnx-community quantized builds (q8f16 ~83 MB,
quantized ~89 MB) load and run but benchmarked **4.6× slower** on this CPU
(3.4 s vs 0.74 s per utterance): int8 needs hardware acceleration to pay off,
and this chip has AVX2 but no VNNI. They also name their token input
`input_ids` where kokoro-onnx feeds `tokens`, so they are not drop-in anyway.

ONNX Runtime is pinned to *physical* cores, not hyperthreads. Measured on 6.2 s
of audio: 16 logical threads RTF 2.41, 8 physical RTF 1.18.

`VOICE_ASSISTANT_TTS_ENGINE=supertonic` selects Supertonic 3 (~99M, ONNX, 31
languages), an extra install. Whichever engine is chosen, Kokoro is the
fallback if it fails to load, and espeak is the fallback after that.

### Speech on the LAN

Recognition and synthesis can run on other machines, leaving this one's CPU
alone while you talk and while it answers. `remote_speech.py` speaks to two
servers: a Moonshine recogniser over plain TCP (port 8772,
[moonshine-rknn](https://github.com/fursman/moonshine-rknn)) and a Kokoro
synthesiser over chunked HTTP (port 8771, `POST /tts`, `GET /health`). Here
they run on the RK1 boards of a Turing Pi, with the work on the NPU:

```bash
# ~/.config/voice-assistant/env
VOICE_ASSISTANT_REMOTE_STT=192.168.1.200:8772,192.168.1.201:8772,192.168.1.202:8772,192.168.1.203:8772
VOICE_ASSISTANT_REMOTE_TTS=http://192.168.1.200:8771,http://192.168.1.201:8771,http://192.168.1.202:8771,http://192.168.1.203:8771
```

A list is a pool: each request goes to an idle board answering its health
checks, least recently used first, and synthesis prefers a board that is not
transcribing you at that moment. Only the network and Claude tiers use them
(`VOICE_ASSISTANT_REMOTE_SPEECH_TIERS`); the local tier stays on the machine so
it keeps working with the network down.

**Without the lists, the boards are found on the LAN.** A board set up with
[rk1-speech](https://github.com/fursman/rk1-speech) announces its recogniser
as `_speech-stt._tcp` and its synthesiser as `_speech-tts._tcp` over mDNS, with
TXT records naming the protocol (`proto=moonshine-tcp/1`, `proto=kokoro-http/1`),
engine, version and board. `speech_discovery.py` looks for them the way
`llm_discovery.py` looks for model servers: in a background thread at start,
every `VOICE_ASSISTANT_SPEECH_DISCOVER_INTERVAL` seconds (300; every minute
while none has been found; 0 turns it off) and right after you switch speech to
the network. A turn never waits for it: it uses whatever the pools hold. A
board found joins the pool at once and takes requests as soon as it answers its
health check; one that goes away is marked down like any other. Only the two
protocols above are taken, so a board running something else is left alone.
Standard library only, and no avahi on this machine: it sends one-shot mDNS
queries from an ephemeral port, which the boards' avahi answers by unicast.

**A list in the env file always wins**, kind by kind: with
`VOICE_ASSISTANT_REMOTE_STT` set, recognition uses exactly that list and only
synthesis is looked for. `python3 speech_discovery.py` prints what it finds:

```
stt rk1-1 <address>:8772 moonshine-rknn d1822a562426
tts rk1-1 <address>:8771 kokoro-rknn e32630f9f33b
```

**SUPER+SHIFT+M** switches speech between the boards and this machine, both
recognition and synthesis together, and says which in a notification:
**"Speech: network"** or **"Speech: local"**. Local never uses the boards,
whatever the tier; network uses them as above, so the local tier still stays
here. It takes effect from the next utterance and the next sentence, with no
restart; a sentence a board is already speaking finishes there. The same from
a terminal or by voice:

```bash
assistant --speech toggle        # or local, network; prints "Speech: local"
assistant --status               # speech     network  (stt ...; tts ...; claude/network tiers)
```

With boards found on the LAN, `--status` counts them on the speech line and
lists them under it, each with whether its servers answer:

```
speech     network  (stt 4 found on the LAN; tts 4 found on the LAN; claude/network tiers)
           rk1-1      <address>       stt up  tts up
           rk1-2      <address>       stt up  tts down
           ...
           (looked just now)
```

or say "switch speech to local", "use network speech". The choice is written
to the env file as `VOICE_ASSISTANT_SPEECH`, so a restart comes back to it,
and goes into the transcript and the status file (`speech`). With no boards
configured and discovery off there is nothing to switch to: network answers
**"Speech: local (no network speech configured)"** and stays local, writing
nothing. With discovery on and no board found yet, network is kept (**"Speech:
network (no boards found yet)"**) and this machine speaks until one turns up.

This machine's engines stay loaded as the fallback. A board that refuses, goes
quiet or fails its health check is marked down, probed in the background, and
the next board or this machine takes the turn. A recogniser that drops
mid-utterance hands the recording back for a local transcription; a
synthesiser that drops mid-sentence does not repeat what was already heard.

The boards speak Kokoro's own `af_heart`, the voice Pocket's default was cloned
from. They are faster than realtime (RTF ~0.45 over Wi-Fi) but send audio in
bursts ~0.6 s apart, the first holding only ~0.37 s, so the 0.35 s prebuffer
started playback on it and ran dry before the second: a gap in nearly every
reply, heard as choppy speech. A sentence from a board therefore waits for
`VOICE_ASSISTANT_REMOTE_TTS_PREBUFFER` (0.8 s) instead, about half a second
more before the first word; this machine's own sentences keep 0.35 s.

A board synthesises each sentence whole, which is where Kokoro's phrasing
comes from, so a sentence's first word waits for all of it. Two things keep
that from costing time. The units of a reply are synthesised ahead, each on a
board with nothing in flight (`VOICE_ASSISTANT_REMOTE_TTS_AHEAD`, one per board
answering), and played strictly in order: one at a time, a long sentence after
a short one left a gap of up to 1.9 s while it was made. And a long first
sentence (over 60 characters) is cut once at its first natural pause with at
least four words before it, as long as the rest is no more than 2.5 times the
first part, so it can be ready before the first part has played
(`VOICE_ASSISTANT_TTS_SPLIT_FIRST`). Both halves are still whole units, and
every later sentence stays whole. Measured against the four RK1s (2026-11-02,
three runs per reply): first audio 4.4-5.3 s became 2.1-2.3 s for a first
sentence of ~115 characters, and no reply had a gap, against gaps of up to
1.7 s before.

## Making text speakable

A language model writes for the eye. Before anything reaches the synthesiser it
is rewritten for the ear:

- **Markdown is stripped** — headers, bold, links, list markers. A code block
  becomes the words "code block" rather than being read out symbol by symbol.
- **Numbers become words**, with the specific patterns first so they do not eat
  their own operands: currency with a scale word, times, percentages, years,
  decimals, ordinals, then plain integers.
- **Bare URLs and emoji are dropped**, because both are noise aloud.
- **`input/output` becomes "input or output"**, but not inside a path.

There is also a **tool-markup gate**. A model several tool calls deep will
sometimes emit the next one as plain prose, imitating the transcript it can see,
and llama-server only parses tool syntax while the request carried a tool
schema — so on a request that withheld one, the markup arrives as ordinary
content and heads for the speaker. That is how the assistant came to read a curl
pipeline out loud, one sentence at a time. Deltas are a few characters wide, so
anything that could still grow into a tool-call opener is held back until the
next delta settles it, and released untouched if it does not.

## Knowing that time passed

A conversation resumes seamlessly across a restart, and across days. The session
id is reused, so the model sees an unbroken exchange and answers as though the
last turn were seconds ago. Measured here: one conversation ran through two
service restarts and a thirteen-hour overnight shutdown with nothing in the
prompt saying so, and the assistant kept describing browser windows it had
opened the night before as though they were still on screen.

So the joins get marked, and only the joins:

```
[context: 13h 18m since the last exchange, now Wed 09 Sep 12:29 PDT; the machine rebooted since then]
```

A timestamp on *every* turn would be worse than none. Anything sitting next to
the user's words invites acknowledgement, and you would get "good evening" and
"still at it, I see" on turns where nothing had changed. A marker that appears
only on a change has nothing to acknowledge on an ordinary turn, and means
something when it does appear.

Three things can put one there:

| trigger | why it matters |
|---|---|
| more than `VOICE_ASSISTANT_CONTEXT_GAP` since the last turn | what the model called current may be stale |
| the assistant restarted, or the machine rebooted | windows it opened are gone, background work died, the mic was reopened |
| the timezone changed | the user travelled |

The reboot and the restart are told apart by `/proc/sys/kernel/random/boot_id`,
and the restart is the more useful of the two: the clock only says time passed,
a restart says what stopped being true.

The system prompt tells every backend that the line is generated rather than
spoken, and not to greet the user about it. State lives in
`~/.local/state/voice-assistant/turn_context.json`; a missing or corrupt file
means no marker rather than a wrong one, and the first turn after an install is
always silent.

## Turn router

The questions are answered by a `/judge` route that lives inside the same llama-server
process as the local model (`contrib/llama.cpp/`: a small patch against a pinned upstream
commit plus one header, applied by `setup.sh`). One batched forward pass reads the answer
logits for every question; nothing is generated. The unit runs with `--judge-slots 2
--kv-unified --ubatch-size 256`, a 16k context and the MTP draft (`--spec-type draft-mtp`,
decode 21 -> 32 tok/s). Speculative decoding keeps three copies of every sequence's
recurrent state (150 MiB each on this hybrid model). With the default 512 ubatch a second
judge slot left 427 MiB free and died of a CUDA out-of-memory on the first real turn; the
smaller batch buffer pays for it (15.9 GB peak, ~500 MiB free, survived the stress runs).
Three slots with MTP still run out of memory.

The patch is v3 (November 2026, on llama.cpp master `9f0e509`). It pads each round of
questions to one forward pass, keeps the cached prefix at the end of the context so a
longer transcript or new questions reuse it (a hybrid model cannot rewind), and tokenizes
the shared prompt once. Measured on an RTX 4060 Ti against the September build: a router
turn on a fresh utterance 868 -> 668 ms, on a cached context 630 -> 434 ms, the call after
a prefetch 690 -> 496 ms, and new questions on a cached 500-token context 674 -> 96 ms.
Chat speed and accuracy are unchanged. Its tuning knobs are `LLAMA_JUDGE_*` environment
variables (set in the unit) or a per-request `"judge_opts"`; `"debug": true` returns
per-decode timings. `setup.sh --rebuild-llama` replaces an older judge build.

Each question costs ~0.1 s on the server (measured with the September build: six 740 ms, three 425 ms). The
DeepSeek Harness only acts on the junk and risky/caution decisions (no tool gating, hard
lane or routing), so on that backend only `addressed`, `intelligible` and `risky` are
asked (`VOICE_ASSISTANT_ROUTER_DSH_QUESTIONS`; empty asks all six, for collecting full
labels). Each question is scored on its own, so the three keep their calibration.

The router runs for the local model's turns (`VOICE_ASSISTANT_ROUTER_BACKENDS`,
default `local,dsh`). When Claude has been chosen it answers everything with its
own judgment and the judge is not consulted at all: no extra wait, no misroute.

**Screening for Claude.** `VOICE_ASSISTANT_ROUTER_SCREEN_BACKENDS=claude` puts the judge in
front of Claude's turns in a narrower role: the whole rubric is asked and every answer is
written to `router.jsonl` with how the turn went, but the only decision acted on is the junk
drop (not addressed to the assistant, or not intelligible). Nothing is rerouted, no tools are
gated and no risky marker is added. A dropped turn leaves a "Not for me, ignored" line in the
conversation view so a wrong drop is easy to spot, and the judge still fails open. A machine
that runs no local model uses a judge elsewhere on the LAN, [found by itself](#finding-the-judge)
(about 0.6 s for the six questions over the LAN to an RTX 4060 Ti, mostly hidden by the
prefetch). Because Claude answers these turns, its handling of them (did it
act, did it ask first, did it treat the words as meant for it) is ground truth for grading
the judge's other answers without hand-labelling. A backend that is also listed in
`VOICE_ASSISTANT_ROUTER_BACKENDS` gets the full router instead.

**Speech from other programs.** A program that transcribes speech itself and hands the words
to the control socket (a watch app's gateway, a phone) adds `"spoken": true` to its `ask`
request. Those words are then judged as speech, like the microphone's: junk is dropped and
the reply is `{"ok": true, "dropped": true, "junk": 0.87, "reply": ""}`, so the caller can
say so instead of waiting for an answer. Without the flag an `ask` is typed input, which is
never dropped. A leading `[context: ...]` line the caller put in front of the words is kept
for the model but not shown to the judge. With no judge configured, or one that does not
answer within `VOICE_ASSISTANT_ROUTER_TIMEOUT`, the turn goes ahead unscreened.

Before a local turn goes to the model, the llama-server is asked six yes/no
questions about it in one forward pass -- no generation, just the
log-probabilities of "yes" and "no" after each question (`POST /judge`, about
0.4 s on the 27B). Is the speaker talking to the assistant? Is it clear what
they want? Would acting on it need the web, or a command on this machine?
Could it change or disrupt something? Is it simple enough for a small model
with no tools? A follow-up? A question? The questions are asked with the
previous exchange in front of them, so "yes, go ahead" inherits the meaning of
what was just proposed.

The raw answers are calibrated per question (`router_calibration.json`, a
Platt fit on 331 hand-labelled utterances from this laptop's logs) and the
calibrated probabilities make the decisions, each switchable on its own:

| decision | rule | effect |
|---|---|---|
| **drop** | `1 - min(addressed, intelligible) >= 0.8`, spoken input only | the turn is ignored like any other rejected transcript: no reply, no chime |
| **tools** | `web >= 0.2`, `shell >= 0.2` | the local model is offered only `web_search`/`fetch_page`, only `run_shell`, both, or no tool schema at all |
| **route** | `risky >= 0.3` | the turn goes to Claude when the CLI is installed; everything else stays local, tool calls included. The local model has the same tools, and a Claude round trip is 25-75 s. Escalating confident tool tasks (not simple, and `shell`/`web` past a bar) is available with `VOICE_ASSISTANT_ROUTER_THR_ESCALATE_SHELL` / `_WEB` and off by default |
| **hard** | stays local, no tool wanted, `reasoning >= 0.5` | thinking on demand: the model's reasoning is switched on for this turn only under `VOICE_ASSISTANT_LOCAL_THINK_BUDGET` tokens (8192), after a spoken "Let me think about that." and a desktop note that thinking came on; the reasoning then streams into the transcript. `reasoning` is one more question, asked after the fitted six and read raw ("Does answering this well require careful step-by-step reasoning?"): a proof or a word problem needs no tool, so the judge calls it `simple`, and `simple` alone never made a turn hard. A verdict without the question reads `simple <= 0.3` as before. When `VOICE_ASSISTANT_HARD_URL` names a bigger model elsewhere and its `/health` answers, the turn goes there instead, with the last few exchanges and no tools; if it fails before answering, the local model takes the turn |
| **caution** | stays local, `0.1 <= risky < 0.3` | a softer marker asks the model to confirm before changing anything |

A turn the router calls **risky** (`>= 0.3`) also gets a marker in front of the
user's words, in the same style as the context marker, so the standing rule
about confirming before anything irreversible is salient on exactly the turns
where it matters:

```
[router: this request may change or disrupt the machine or the user's data; confirm before acting]
[router: this may touch the machine or the user's data; if acting on it would change or disrupt anything, confirm before acting]
```

On the 331 labelled utterances the local lane is 88% of turns under this policy
(25% under the old "simple and nothing else" rule); 12 of the 41 turns labelled
risky sit below the risky bar and stay local, 10 of them with the caution marker.

After a local turn, the same engine is asked three more questions about the
exchange it just produced -- did the reply answer the question, does it state
something likely wrong, should a tool have been used -- and the raw answers are
recorded with the verdict. They decide nothing yet: there are no labels behind
them. `apps/router_review.py` in the System One repo lists the recorded turns
(near-threshold ones first), takes labels, and `scripts/recalibrate_router.sh`
judges the new rows on the live server and refits the calibration.

Routing respects what can actually answer: "local" needs a server that is
ready, "claude" needs the `claude` CLI, a `dsh` preference is never overridden,
and a verdict that agrees with the backend already chosen changes nothing. A
routed turn is noted once in the log and the transcript; no chime, since this
can happen on any turn.

Every verdict is one line in the log:

```
Router: addressed=0.99 intelligible=0.97 web=0.05 shell=0.91 risky=0.12 simple=0.08 followup=0.80 question=0.30 -> route=claude tools=shell (412 ms)
Router: ignored (junk p=0.93) : and then she said the thing about the
```

and one JSON line in `~/.local/state/voice-assistant/router.jsonl` -- the
utterance, the exact context the judge saw, the raw and calibrated
probabilities, the decisions, the latency, and which backend actually
answered -- so the turns can be relabelled and the calibration refitted.

For spoken turns the call overlaps the end-of-turn wait instead of following
it: at the first smart-turn checkpoint (0.45 s of silence) the streaming
transcript so far goes to the judge in the background, and when the final
transcript turns out to be the same words the verdict is already in
(`Router: verdict prefetched during end-of-turn (640 ms early)`), so the
router adds nothing to the reply's latency; a final transcript that differs
is judged again after the flush, exactly as before. `VOICE_ASSISTANT_ROUTER_PREFETCH=0`
turns the overlap off and judges every turn after its transcript.

The router **fails open**. No `/judge` endpoint, a server that is loading or
down, a slow answer (`VOICE_ASSISTANT_ROUTER_TIMEOUT`, 1.5 s), a missing
calibration file: the verdict is "no opinion" and the turn runs exactly as it
did before the router existed. Typed input is never dropped. To switch it off
entirely, `VOICE_ASSISTANT_ROUTER=0`; to keep the verdicts in the log but act
on none of them, set `_ROUTE`, `_TOOLS` and `_DROP` to `0`. A calibration of
your own goes in `~/.config/voice-assistant/router_calibration.json` and takes
precedence over the repo's; the thresholds in it can be overridden one at a
time with `VOICE_ASSISTANT_ROUTER_THR_*`.

### Finding the judge

Nothing has to say where the judge is. With `VOICE_ASSISTANT_ROUTER_URL` unset (or `auto`)
the assistant asks this machine's own model server first and, when that has no `/judge`,
the model servers the [LAN scan](#swapping-models) finds, in address order with
the ones serving the model the calibration was fitted on (`"model"` in the calibration
file) ahead of the rest: another model answers too, but its answers are scored on the wrong
curve. A server counts when it answers one small `/judge` question, so a llama-server
without the patch (404) or still loading (503) is passed over. The search runs at start,
after every scan (every `VOICE_ASSISTANT_NETWORK_DISCOVER_INTERVAL` seconds, which is also
when a machine goes back to its own judge once that is up), and, with a fresh scan but at
most once every `VOICE_ASSISTANT_JUDGE_SEARCH_SECONDS` (60), whenever the judge in use stops
answering. So one always-on judge serves every machine on the network, and moving it to
another machine needs no change anywhere: the log says `Turn judge: <url> (<model>), found
on the LAN`. The judge alarm sounds only when no judge is found at all, and the turns go
through unscreened as before. A URL in `VOICE_ASSISTANT_ROUTER_URL` is a decision: that
server is asked and no other. `VOICE_ASSISTANT_ROUTER_DISCOVER=0` keeps to this machine's own.

## Web search

The local backends get two tools, `web_search` and `fetch_page`, shared by the
native loop and the DeepSeek Harness (over MCP) so there is one implementation
and one set of tuned thresholds. A third, [`weather`](#weather), answers the
question search was worst at.

They exist because the model kept trying to search by hand and could not. In one
session 18 of its 30 shell commands were curl-and-grep against Bing, DuckDuckGo
and Google, and they produced almost nothing: the DuckDuckGo endpoints answer a
bot challenge, and Bing returns real results in markup no one-shot regex is
going to match. It burned every tool call guessing and then told the user a
real, well-covered company did not exist.

Searches are the one thing that leaves the machine in local mode. Claude, being
a hosted model, has its own web access.

### SearXNG

Without help, `web_search` has three keyless sources: Bing's RSS feed (often
blocked), Wikipedia and Google News. They are fine for a company or a person and
thin for anything live. Asked "current temperature Victoria British Columbia",
they returned 17 loose matches topping out at 0.26, and the model said it could
not find it.

[SearXNG](https://docs.searxng.org/) is a self-hosted metasearch engine: it asks
Google, Bing, Brave, DuckDuckGo, Wikipedia and others on your behalf and merges
what they say. Point `VOICE_ASSISTANT_SEARXNG_URL` at one and it becomes the
primary source. Asked the same question through SearXNG, the first two results
were The Weather Network and Environment Canada with the temperature in the
snippet.

| | how it is used |
|---|---|
| **answers** and **infobox** | first, as `[answer]` and `[infobox]` lines: SearXNG's direct answer when an engine has one, and Wikidata's summary of the thing named |
| **results** | next, in SearXNG's own order. That order comes from several real engines agreeing, and it is better than word overlap at telling a live weather page from an article about the climate. Word overlap still drops results that share no word with the query, and still decides the "weak matches only" warning |
| **Wikipedia, Google News** | asked at the same time, and up to two results added below SearXNG's when they match the query strongly (score 0.6 or more) |
| **Bing** | a fallback only: used when SearXNG is not set, errors, times out (`VOICE_ASSISTANT_SEARXNG_TIMEOUT`, 6 s) or returns nothing that matches. SearXNG already asks Bing properly |

Every source is asked in parallel, so a search takes as long as the slowest
source it uses, not the sum. A dated result leads with its date, which helps
with "who won" questions. Unset, nothing changes: the three keyless sources,
ranked as before.

Docker is the easy way to run one. SearXNG serves only HTML until JSON is
allowed in its `settings.yml`; without it, the assistant's requests get 403
Forbidden (the log says what to change):

```yaml
# searxng/settings.yml
use_default_settings: true
server:
  secret_key: "change-me"       # openssl rand -hex 32
  limiter: false                # a private LAN instance needs no bot protection
search:
  formats: [html, json]
```

```bash
docker run -d --name searxng --restart unless-stopped -p 8080:8080 \
  -v "$PWD/searxng:/etc/searxng" searxng/searxng
curl 'http://localhost:8080/search?q=test&format=json' | head -c 300
```

Then add `VOICE_ASSISTANT_SEARXNG_URL=http://<host>:8080` to
`~/.config/voice-assistant/env` and restart the service. The DeepSeek Harness's
MCP sidecar is handed this setting along with the other web and weather ones:
the harness starts an MCP server with only `HOME`, `PATH` and a few others of
its environment, so they are written into the patch that starts it.

## Weather

`weather` gives the current conditions and a short forecast for a place, from
[Open-Meteo](https://open-meteo.com/). No key is needed and it answers in about
a second. Asked for Victoria, it returns:

```
Weather for Victoria, British Columbia, Canada, as of 14:15 local time:
Now 11°C (feels like 9°C), light drizzle, humidity 81%, wind 10 km/h from the southwest, gusts 24 km/h, 0.1 mm of precipitation in the last hour.
Today: light drizzle, high 11°C, low 6°C, 42% chance of precipitation (0.4 mm).
Tomorrow (Wednesday): heavy drizzle, high 10°C, low 5°C, 32% chance of precipitation (1.9 mm).
Thursday: light drizzle, high 9°C, low 5°C, 41% chance of precipitation (0.7 mm).
```

The model turns that into one sentence. Its arguments are `place` and,
optionally, `days` (today included, 1 to 7, default 3). An empty `place`, or
"here", is `VOICE_ASSISTANT_WEATHER_PLACE`, this machine's home. The place goes
to Open-Meteo's geocoder, which matches names only, so a qualifier is checked
locally: "Victoria, BC" and "Victoria, Texas" each find their own Victoria, and
an exact name beats a bigger near one ("Victoria" alone is Vitória, Brazil, to
the geocoder). Units are metric unless `VOICE_ASSISTANT_WEATHER_UNITS=imperial`.
A place that cannot be found, or a service that does not answer, comes back as
a sentence telling the model what to say.

The prompt sends weather questions to `weather` rather than `web_search`. It is
in the native loop and in the DeepSeek Harness (as `mcp__web__weather`). The
router's web question already names the weather, but a turn whose words ask
about it ("weather", "forecast", "will it rain", "how cold is it", "temperature
outside", ...) keeps its tools even when the verdict wanted none, and stays off
the hard lane, whose backend has no tools. Unlike `look`, the first step is not
forced to call a tool; if a model turns out to answer the weather from memory,
forcing can be added the same way.

## Seeing: the look tool

A llama-server model that takes images gets a fourth tool in the native loop,
`look`, with one argument, `source`:

| source | what it sends |
|---|---|
| `screen` | a screenshot: `grim` on Hyprland and Sway (the focused monitor), the xdg-desktop-portal on GNOME |
| `camera` | one frame from the first webcam, by `ffmpeg` (MJPEG 1280x720, else the camera's defaults) |
| `file` | an image file, with `path`; `~` expands and a relative path starts at home |

**When it is offered:** only while the model answering advertises vision.
llama-server says so at `GET /props` (`"modalities": {"vision": true}`, when it
was started with `--mmproj`); the answer is cached per server and asked again on
every swap (SUPER+M, `assistant --backend`, "switch to ..."). No answer, or
anything but a literal `true`, is no: offering images to a model that cannot
take them fails the whole turn. Claude needs nothing new (it opens image files
itself; on Hyprland and Sway it is told that `grim` takes the screenshot), and
the DeepSeek Harness has tools of its own and does not get `look`.

"What's on my screen", "what am I holding", "look at this" and "describe the
picture in Downloads" are what it is for, and the prompt says so. Saying so was
not enough: asked "what's on my screen" under the voice prompt, Nemotron 3.5
Super VL twice described a screen it had invented without calling `look`. So a
turn whose words ask to look (screen, camera, image, picture, photo, "look at
this", "what am I holding", ...) has to call a tool on its first step
(`tool_choice: required`, `VOICE_ASSISTANT_LOOK_FORCE=0` to stop it), and any
words written before that call are dropped rather than spoken: forced, the same
model first wrote another invented description, then looked. The router's rubric
asks about the web and the shell but not about seeing, so such a turn also keeps
its tools when the verdict wanted none, and stays off the hard lane, whose
backend gets no tools.

The image is downscaled before it is sent (longest side 1280 px, JPEG), and it
rides inside the tool result as an OpenAI `image_url` part, which llama-server
accepts in a `tool` message. It is kept for the turn only: in the saved history
it becomes a note, `[image of the screen, 20:15]`, so later turns do not resend
hundreds of tokens of picture, and the model knows to look again. Nothing is
written to disk; the capture lives in a temporary directory until it is encoded.
Measured on the network Nemotron 3.5 Super VL (one slot, ~23 ms per prompt
token): a 1280x720 screenshot is ~1,000 prompt tokens and 28 s to an answer,
768 px ~400 tokens and 14 s; a whole "what's on my screen" turn, the call and
then the answer, took 41 s, of which the capture was 0.14 s. On a slow server
`VOICE_ASSISTANT_LOOK_MAX_SIDE=768` halves the wait at the cost of small text.

`assistant --image FILE "question"` attaches a picture to a typed question:
a model that sees gets the image itself, Claude gets the path and opens it, and
a model that cannot see is told one was attached.

## Desktop

The assistant does not care which desktop it is on: it talks to the screen
through `notify-send`, takes SIGUSR1 (toggle) and SIGUSR2 (new conversation) on
its pid file, and publishes its phase to a JSON status file. What differs is how
the keys are bound and what draws the phase. The model is told which desktop it
is on, so it reaches for `hyprctl` or `gsettings` as appropriate;
`VOICE_ASSISTANT_DESKTOP` overrides the detection.

| | Hyprland | GNOME |
|---|---|---|
| Toggle voice mode | **SUPER** (tap alone) | **SUPER+ALT** (either order) |
| New conversation | **SUPER+SHIFT+A** | **SUPER+SHIFT+A** |
| Swap backend | **SUPER+M** | **SUPER+M** |
| Voice-only on/off | **SUPER+CTRL+V** | **SUPER+CTRL+V** |
| Speech local/network | **SUPER+SHIFT+M** | **SUPER+SHIFT+M** |
| Status | waybar module | top-bar indicator (Shell extension) |
| Installed by | `contrib/hyprland/hyprland-voice-assistant.conf` | `setup.sh` (gsettings + `contrib/gnome/`) |

Bare SUPER is GNOME's activities key, which is why the toggle is a two-modifier
chord there, bound in both orders as `<Super>Alt_L` and `<Alt>Super_L`; GNOME's
own SUPER+M (the notification list) is moved off, and stays on SUPER+V.
On Ubuntu, `setup.sh` also takes the dock off the screen edge: it auto-hides
(intellihide off, so it hides even over an empty desktop) and slides up when
the pointer presses against the bottom edge. Skipped where dash-to-dock is not
installed.

**Any other desktop:** bind `voice-assistant-ctl toggle` and
`voice-assistant-ctl new-session` to whatever you like. That is the whole
integration.

### Notifications

GNOME shows **one banner at a time** and queues the rest, and it treats the two
ways a notification ends very differently. One that times out stays in the
message list. One the app closes is erased from it. Both measured here.

That decided the design twice. The first pass closed nothing and let
everything expire, so the whole turn stayed in the message list. Then the
transcript took over the conversation *and* the commands, and a popup repeating
what the transcript already records became noise that GNOME never dismisses on
its own. So now **every notification closes itself after a few seconds**
(`VOICE_ASSISTANT_NOTIFY_TRANSIENT`), with one exception: errors, which nothing
else records, stay until you dismiss them. The message list is not the history
any more. The transcript is.

GNOME is a poor display, so it is used only for glances. **The conversation is
not in the notifications at all** -- it lives in the indicator (see below).
Notifications carry only status: tool calls, voice mode on and off, model
changes, errors.

Three findings forced that split, all measured on GNOME 50:

| finding | consequence |
|---|---|
| banners are **strictly queued**; a new one never preempts | the screen falls behind during a busy turn |
| GNOME largely **ignores the expiry** an app asks for | the one lever for pacing them does not exist |
| an expired notification stays in the message list, a **closed one is erased** | the only way to clear a banner early also deletes the history |

Together those make "always show the newest thing" and "keep everything"
mutually exclusive on that surface. Tuning cannot reconcile them; attempts at
5 s, 4 s, 2 s and 1 s each failed from a different direction.

`--replace-id` is not used, and this is why: it updates a notification *in
place in the tray* without raising a banner again. Once GNOME had retired the
first banner, a replacement was simply invisible.

Stacked banners, several on screen at once, are not possible on GNOME at all.
mako, dunst and swaync all do it, which is one thing the Hyprland side gets for
free.

### Status file

`~/.local/state/voice-assistant/status` is rewritten atomically on every phase
change, in waybar's custom-module format so it can be used verbatim:

```json
{"text": "◉", "class": ["listening", "claude"], "tooltip": "Voice Assistant — listening (claude)"}
```

States are `off ◯`, `ready ●`, `listening ◉`, `thinking ◈`, `speaking ◆`, and the
second class is `claude`, `gemini`, `local`, `network` or `dsh` (the network tier is
`network` under either harness). The payload also carries `tier` and `label`
("Network · qwen3.8-flash-next", with the server's name when several are
known), which the indicator and panel show, and
`voice_only` (true adds a third class, `voice-only`) and `speech` (`local` or
`network`, where speech runs). (`waybar-status` is a symlink to the
same file, for configs written against the old name.)

### GNOME indicator

`contrib/gnome/voice-assistant-indicator@fursman.com` puts a robot in the top
bar: dimmed when off, white when ready, and recoloured red, blue or green with
the word *listening*, *thinking* or *speaking* beside it. The button is a fixed
width, so the word appearing and disappearing never nudges it sideways.

**Left click opens the conversation.** A header line says what is happening
and who is answering -- `Listening · Claude · fable · xhigh` -- with three
buttons beside it: copy the whole transcript to the clipboard, new
conversation, and voice mode on or off. Under that the transcript fills the
rest of the screen; nothing sits below it. **Right click is the quick menu**
with the full set of controls: toggle, new conversation, swap backend, and on
the Claude backend the Model and Effort submenus with the current choice
marked. The mute chord works while either is
open, even though an open menu holds the keyboard grab, because the menu itself
watches for it. It watches the state directory with a file monitor, so it
changes the moment the assistant does.

**The conversation lives here.** The menu holds a scrolling transcript, oldest
at the top so it reads downwards, scrolled to the newest automatically. The
assistant writes `transcript.json` atomically on every turn, and the extension
re-renders only when the content actually changed, so it never fights your
scrolling. This is a surface the project owns, which is the whole point: no
queue, no expiry policy, no history semantics to work around, so it can simply
show the newest thing.

**Tool entries lead with the reason.** The popup for a command shows the
human-written description of why it is being run; the transcript entry is
headed by that same description, with the exact command beneath it. So the
phrase you glimpse in a bubble is the line you scroll to, and what actually
ran is directly under it.

**Thinking is in there too.** When the model is one that reasons first, its
reasoning streams into the transcript at the same sentence boundaries the
popup uses, in the tool lines' grey but the normal typeface, since it is prose.
It interleaves with speech and tool calls in the order it happened.

**You can select it with the mouse and Ctrl+C.** Consecutive entries are
rendered into one text actor, with each role's colour and face carried as
Pango markup rather than as separate labels. That is what makes a selection
run across entries and across changes of font: a selection lives inside a
single text object, so separate labels could never be selected together. A
code block is the one thing that breaks a run, because it is a button.

**Code blocks are rows you can click.** A fenced block cannot be spoken -- the
speech layer says only "code block" -- so in the transcript it renders as a
boxed, monospaced row that copies itself when clicked. It uses `St.Clipboard`,
the Shell's own, which matters: a Wayland clipboard is served by the process that
set it, and anything the assistant spawns dies with the command, which is why an
earlier attempt at copying from the assistant kept losing the selection. The
Shell outlives everything.

`setup.sh` installs and enables it; **GNOME on Wayland loads new extensions only
at login**, so log out and back in once.

### Waybar

```jsonc
"custom/voice": {
    "exec": "cat ~/.local/state/voice-assistant/status",
    "return-type": "json",
    "interval": 1,
    "on-click": "~/.local/bin/assistant-panel-toggle",
    "on-click-middle": "kill -USR1 $(cat ~/.local/state/voice-assistant/voice-assistant.pid)",
    "on-click-right": "~/.local/bin/assistant-menu"
}
```

Both classes can be styled, e.g. `#custom-voice.listening { color: #e01b24; }`.

### Hyprland panel

Hyprland has no Shell extension, so the conversation lives in a small terminal
app instead: `contrib/hyprland/assistant-panel.py`, installed as
`~/.local/bin/assistant-panel`. **SUPER+A**, or a left click on the waybar
module, opens it as a normal tiled window that snaps in beside whatever you have
open and closes on the next press. It reads the same `transcript.json` and
`status` files the GNOME pane does and redraws the instant either changes: a
justified header -- `Assistant · listening` on the left, `Claude Opus · max` on
the right -- then the conversation, with your words, the replies, thinking in
grey and tool calls beneath.

**Right click the module** for the options menu (`assistant-menu`, a rofi
front-end to the control socket): toggle voice, new conversation, swap backend,
and pick the Claude model or effort -- the same set the GNOME menu offers.
**Middle click** mutes the microphone. All three are pure shell over rofi and
kitty; `setup.sh` installs them, and the SUPER+A binding ships in
`contrib/hyprland/hyprland-voice-assistant.conf`.

### Jabra call buttons

With a Jabra speakerphone plugged in over USB, its call buttons switch voice
mode: **green** turns it on, **red** turns it off, **mute** toggles. The Jabra
shows the state -- its green lights while voice mode is on, blinking while it
hears you speak, flashing red while it thinks and answers, the red ring while
it is off, which also mutes its
microphone -- and goes back to its own idle light whenever the assistant is not
running. The green blink is the Jabra's own incoming-call flash, without the
ringtone; the red flash is timed by the helper. The volume buttons are untouched.

A separate little helper does it: `contrib/jabra/jabra-buttons.py`, installed
as `~/.local/bin/voice-assistant-jabra` and run by
`voice-assistant-jabra.service`. It toggles voice mode with the same SIGUSR1 as
the hotkey and follows the status file, so the lights stay right however voice
mode is switched. Two things about the hardware shape it:

- **The buttons are raw HID.** The kernel makes no key events of them -- Jabra
  declares the telephony fields constant -- so the helper reads `/dev/hidraw*`,
  and `contrib/jabra/70-jabra-hidraw.rules` lets the logged-in user open a
  Jabra's (USB vendor `0b0e`). `setup.sh` installs the rule when a Jabra is
  plugged in; by hand:
  ```bash
  sudo install -m 644 contrib/jabra/70-jabra-hidraw.rules /etc/udev/rules.d/
  sudo udevadm control --reload && sudo udevadm trigger -s hidraw -c change
  ```
- **The Jabra is kept "in a call".** Out of a call a Speak 510 reports none of
  its call buttons: green does nothing, and mute only mutes its own microphone.
  So the helper holds it off-hook the whole time and shows "off" as a muted
  call. Red hangs up, and the helper puts it straight back in.

Report layouts come from the device's own HID descriptor rather than a table,
but only the Speak 510 has been tried.

## Configuration

`~/.config/voice-assistant/env` is read by the service. Everything below is
optional.

### Backend

| variable | default | meaning |
|---|---|---|
| `VOICE_ASSISTANT_LLM_BACKEND` | `auto` | `auto`, `local`, `network`, `openai`, `claude` (or `hosted`), `gemini` (the Antigravity CLI), or `dsh` (the local tier under the DeepSeek Harness) |
| `VOICE_ASSISTANT_SWAP_SIGNED_IN` | `0` | `1`: the swap key stops at Claude only when the CLI has credentials (a token in the environment, or `~/.claude/.credentials.json`), and at Gemini only when `agy login --status` says it is signed in (asked at most once a minute). Asking for either by name is not affected. Leave off on macOS, where the sign-in is in the Keychain |
| `VOICE_ASSISTANT_LOCAL_HARNESS` | `native` | what drives the local model: `native` or `dsh` |
| `VOICE_ASSISTANT_LLM_FALLBACK` | `1` | answer with Claude while the local or network model is down |
| `VOICE_ASSISTANT_LOCAL_MIN_VRAM_MIB` | `15000` | VRAM needed to pick the local model |
| `VOICE_ASSISTANT_MODEL` | `opus` | `opus`, `sonnet`, `haiku` or `fable`; changeable at runtime |
| `VOICE_ASSISTANT_EFFORT` | `max` | `low`, `medium`, `high`, `xhigh` or `max`; changeable at runtime |
| `VOICE_ASSISTANT_CLAUDE_PERSISTENT` | `1` | keep one `claude` process alive across turns |
| `VOICE_ASSISTANT_CLI_TIMEOUT` | | seconds a `claude` turn may take |
| `VOICE_ASSISTANT_GEMINI_MODEL` | (unset) | a model slug from `agy models` for the gemini backend; unset = the CLI's default |
| `VOICE_ASSISTANT_GEMINI_EFFORT` | (unset) | `low`, `medium`, `high`, `xhigh` or `max`, as the model allows |
| `VOICE_ASSISTANT_GEMINI_HOME` | `~/.local/state/voice-assistant/gemini` | where `agy` runs and reads its `AGENTS.md` persona |
| `VOICE_ASSISTANT_CONTEXT_MARKERS` | `1` | tell the model when time passed or the machine restarted |
| `VOICE_ASSISTANT_CONTEXT_GAP` | `900` | seconds of silence before a gap is worth mentioning |

### Network model

| variable | default | meaning |
|---|---|---|
| `VOICE_ASSISTANT_NETWORK_URL` | (unset) | OpenAI-compatible llama-server on another machine, e.g. `http://llm.lan:8080/v1`; first of the swap key's network stops, and rewritten when the swap lands on another; unset = only what discovery finds |
| `VOICE_ASSISTANT_NETWORK_MODEL` | (asked of the server) | model name sent to that endpoint; rewritten with the URL |
| `VOICE_ASSISTANT_NETWORK_DISCOVER_INTERVAL` | `300` | seconds between background looks for model servers on the LAN (also at start and after a swap); `0` = never look |
| `VOICE_ASSISTANT_NETWORK_DISCOVER_PORTS` | `VOICE_LLM_DISCOVER_PORTS`, else `8080 8081 8082` | ports those looks try |
| `VOICE_ASSISTANT_NETWORK_SWAP_TIMEOUT` | `0.5` | seconds the swap key waits for a server's `/health` before skipping it |
| `VOICE_ASSISTANT_NETWORK_HARNESS` | `native` | what drives it: `native` or `dsh` |
| `VOICE_ASSISTANT_NETWORK_API_KEY` | `none` | if the endpoint wants one |
| `VOICE_ASSISTANT_NETWORK_TIMEOUT` | `_LOCAL_TIMEOUT` | seconds one completion may take |
| `VOICE_ASSISTANT_NETWORK_THINK` | `_LOCAL_THINK` | let the network model reason first |
| `VOICE_ASSISTANT_NETWORK_SAMPLING` | `server` | `server`: send no sampling, so each server uses the settings it was started with for its own model (Nemotron rambles on Qwen's); `client`: send the local tier's `_TEMP`/`_TOP_P`/`_TOP_K`/`_PRESENCE_PENALTY` |

Sampling, history, tools and thinking budget are the `_LOCAL_` settings below;
the key, harness, timeout and thinking above apply to every network server.
Nothing here starts or stops the remote server.

### OpenAI

| variable | default | meaning |
|---|---|---|
| `VOICE_ASSISTANT_OPENAI_API_KEY` | (unset) | an OpenAI API key; with the model below it makes the `openai` tier and its stop on the swap key. Sent only to the URL below, never logged |
| `VOICE_ASSISTANT_OPENAI_MODEL` | (unset) | the model to ask for, as OpenAI names it. There is no default: without it there is no tier |
| `VOICE_ASSISTANT_OPENAI_URL` | `https://api.openai.com/v1` | where that API is |
| `VOICE_ASSISTANT_OPENAI_TIMEOUT` | `_NETWORK_TIMEOUT` | seconds one completion may take |
| `VOICE_ASSISTANT_OPENAI_HEALTH_TIMEOUT` | `3` | seconds to wait for the API to say it knows the model, before the swap key skips it |

History, tools and the reply cap are the `_LOCAL_` settings, as for a network server.

### Local model

| variable | default | meaning |
|---|---|---|
| `VOICE_ASSISTANT_LOCAL_URL` | `http://127.0.0.1:8081/v1` | any OpenAI-compatible endpoint |
| `VOICE_ASSISTANT_LOCAL_MODEL` | `qwen3.8-27b` | model name sent to that endpoint |
| `VOICE_ASSISTANT_LOCAL_API_KEY` | `none` | if your endpoint wants one |
| `VOICE_ASSISTANT_LOCAL_UNIT` | `qwen38.service` | the unit to start when switching to local |
| `VOICE_ASSISTANT_LOCAL_MAX_TOKENS` | `2048` | reply cap, per model call; a turn with tools makes several |
| `VOICE_ASSISTANT_LOCAL_TIMEOUT` | `120` | seconds one completion may take |
| `VOICE_ASSISTANT_LOCAL_HISTORY_TURNS` | `12` | conversation turns kept |
| `VOICE_ASSISTANT_LOCAL_HISTORY_CHARS` | `24000` | and the character bound on them |
| `VOICE_ASSISTANT_LOCAL_THINK` | `0` | let the local model reason first |
| `VOICE_ASSISTANT_LOCAL_TEMP` | `0.7` | sampling temperature |
| `VOICE_ASSISTANT_LOCAL_TOP_P` / `_TOP_K` | `0.8` / `20` | nucleus and top-k |
| `VOICE_ASSISTANT_LOCAL_PRESENCE_PENALTY` | `1.5` | presence penalty |

### Local model tools

| variable | default | meaning |
|---|---|---|
| `VOICE_ASSISTANT_LOCAL_TOOLS` | `1` | give the local model a shell |
| `VOICE_ASSISTANT_LOCAL_TOOL_TIMEOUT` | `30` | seconds one command may run |
| `VOICE_ASSISTANT_SELF_RESTART_DELAY` | `6` | a tool command that would stop or restart the assistant's own service runs detached, this many seconds later |
| `VOICE_ASSISTANT_LOCAL_MAX_TOOL_ITERS` | `5` | tool rounds in one turn |
| `VOICE_ASSISTANT_LOCAL_TOOL_MAX_OUTPUT` | `4000` | characters of output the model sees |
| `VOICE_ASSISTANT_LOCAL_TOOL_HISTORY_OUTPUT` | `600` | and what is kept in later turns |
| `VOICE_ASSISTANT_WEB_RESULTS` | `6` | search results returned |
| `VOICE_ASSISTANT_WEB_PAGE_CHARS` | `4000` | characters of a fetched page |
| `VOICE_ASSISTANT_WEB_TIMEOUT` | `12` | seconds for a search or fetch |
| `VOICE_ASSISTANT_SEARXNG_URL` | (none) | a [SearXNG](#searxng) instance with JSON enabled, searched first, e.g. `http://searxng.lan:8080` |
| `VOICE_ASSISTANT_SEARXNG_TIMEOUT` | `6` | seconds to wait for it before the keyless sources answer instead |
| `VOICE_ASSISTANT_WEATHER_PLACE` | (none) | where [`weather`](#weather) looks when no place is named, e.g. `Victoria, BC` |
| `VOICE_ASSISTANT_WEATHER_UNITS` | `metric` | `metric` (°C, km/h, mm) or `imperial` (°F, mph, inches) |
| `VOICE_ASSISTANT_WEATHER_TIMEOUT` | `5` | seconds for each Open-Meteo request |

### Seeing

| variable | default | meaning |
|---|---|---|
| `VOICE_ASSISTANT_LOOK` | `1` | offer `look` to a model that advertises vision |
| `VOICE_ASSISTANT_LOOK_FORCE` | `1` | a turn that asks to look must call a tool first |
| `VOICE_ASSISTANT_LOOK_FORCE_MAX_TOKENS` | `200` | a forced look step that has called nothing by this many tokens is dropped unspoken and re-run unforced (a model made to call can otherwise write until the reply cap) |
| `VOICE_ASSISTANT_LOOK_MAX_SIDE` | `1280` | longest side of the image sent, in pixels |
| `VOICE_ASSISTANT_LOOK_SCREEN` | `focused` | `focused` monitor or `all` of them (Hyprland, Sway) |
| `VOICE_ASSISTANT_LOOK_CAMERA` | (first webcam) | a `/dev/video*` path, or a command that writes one frame to `{file}`, e.g. `cam look {file}` |
| `VOICE_ASSISTANT_LOOK_MAX_FILE_MB` | `40` | image files bigger than this are refused |
| `VOICE_ASSISTANT_LOOK_TIMEOUT` | `20` | seconds one capture or conversion may take |
| `VOICE_ASSISTANT_LOOK_ATTACH` | `tool` | `tool`: the image inside the tool result; `user`: in a user message after it, for a server that will not take images in a tool message |

### Turn router

| variable | default | meaning |
|---|---|---|
| `VOICE_ASSISTANT_ROUTER` | `1` | ask the local server's `/judge` endpoint about every turn |
| `VOICE_ASSISTANT_ROUTER_URL` | `auto` | the server with that endpoint (`/v1` stripped); unset or `auto` = this machine's own, else [one found on the LAN](#finding-the-judge) |
| `VOICE_ASSISTANT_ROUTER_DISCOVER` | `1` | look for a judge on the LAN when no URL is named; `0` = only this machine's own server |
| `VOICE_ASSISTANT_JUDGE_SEARCH_SECONDS` | `60` | while the judge in use is not answering, how often the LAN is searched for another |
| `VOICE_ASSISTANT_GUARD` | `shadow` | the judge as a guard on shell commands and fetched web text (`judge_guard.py`): `shadow` logs and shows what it would do, `enforce` holds a flagged command until a safer way is taken or the user says yes, `off`. One setting for every backend: Claude through a hook, a local model's own tools inside the assistant |
| `VOICE_ASSISTANT_GUARD_EXPECTED` | unset | programs whose use is the point of the machine (a radio's `radio`): a plain run of one, the program and its arguments and nothing the shell would read as more, is not held for being something nobody asked for. A model exploring with such a tool runs it many times on one request. Everything else is held as before, and so is everything in the minutes after flagged web content |
| `VOICE_ASSISTANT_GUARD_PING` | unset | a command run with a one-line message as its last argument when a command is held, to reach a user who is away (a phone notifier); unset or missing = skipped |
| `VOICE_ASSISTANT_ROUTER_ROUTE` | `1` | move a turn between the local model and Claude on the verdict |
| `VOICE_ASSISTANT_ROUTER_TOOLS` | `1` | offer the local model only the tools the verdict asks for |
| `VOICE_ASSISTANT_ROUTER_DROP` | `1` | ignore spoken turns the verdict calls junk |
| `VOICE_ASSISTANT_ROUTER_TIMEOUT` | `1.5` | seconds before the router has no opinion |
| `VOICE_ASSISTANT_ROUTER_PREFETCH` | `1` | judge a spoken turn as soon as it is complete, from the streaming transcript, while the final transcript is produced |
| `VOICE_ASSISTANT_ROUTER_PREFETCH_EARLY` | `0` | also judge at the first silence checkpoint (0.45 s); off because the decoder lagged the last words on every real turn and the call queued behind it |
| `VOICE_ASSISTANT_ROUTER_PREFETCH_TIMEOUT` | `3.0` | seconds a prefetched call may take; the turn itself waits at most `ROUTER_TIMEOUT` for it |
| `VOICE_ASSISTANT_ROUTER_THR_DROP` | `0.8` | junk probability at which a spoken turn is dropped |
| `VOICE_ASSISTANT_ROUTER_THR_WEB` / `_SHELL` | `0.2` / `0.2` | probability at which a tool is offered |
| `VOICE_ASSISTANT_ROUTER_THR_RISKY` | `0.3` | probability at which a turn is risky: Claude, with the risky marker |
| `VOICE_ASSISTANT_ROUTER_THR_SIMPLE` | `0.7` | probability at which a turn counts as simple (stays local whatever it needs) |
| `VOICE_ASSISTANT_ROUTER_THR_ESCALATE_SHELL` / `_WEB` | `1.01` / `1.01` | tool probability past which a non-simple turn goes to Claude; above 1 = never (the default). `0.6` sends confident tool tasks to Claude |
| `VOICE_ASSISTANT_ROUTER_REASONING` | `1` | ask the judge the reasoning question (one more answer a turn); `0` leaves it out |
| `VOICE_ASSISTANT_ROUTER_THR_REASONING` | `0.5` | `reasoning` from here up, with no tool wanted, is a hard question |
| `VOICE_ASSISTANT_ROUTER_THR_HARD` | `0.3` | the same decision when the reasoning question was not asked: `simple` at or below this |
| `VOICE_ASSISTANT_ROUTER_THR_CAUTION` | `0.1` | `risky` from here up (below the risky bar) adds the caution marker on a local turn |
| `VOICE_ASSISTANT_ROUTER_DSH_QUESTIONS` | `addressed,intelligible,risky` | the questions asked when the DeepSeek Harness answers; empty = all six |
| `VOICE_ASSISTANT_ROUTER_BACKENDS` | `local,dsh` | backends the router runs for; add `claude` to route simple turns away from Claude as before |
| `VOICE_ASSISTANT_ROUTER_PREFETCH_MAX_EXTRA_WORDS` | `2` | a prefetch that is a prefix of the final transcript is reused when the final adds at most this many words |
| `VOICE_ASSISTANT_ROUTER_THINK` | `1` | thinking on demand for hard local turns |
| `VOICE_ASSISTANT_LOCAL_THINK_BUDGET` | `8192` | reasoning tokens a hard turn may spend (llama.cpp closes the think block there), on top of `VOICE_ASSISTANT_LOCAL_MAX_TOKENS`, so the answer keeps its full allowance |
| `VOICE_ASSISTANT_LOCAL_THINK_TEMP` / `_TOP_P` | `0.6` / `0.95` | sampling on thinking turns (Qwen's thinking-mode values) |
| `VOICE_ASSISTANT_LOCAL_THINK_FILLER` | `Let me think about that.` | spoken while a hard turn thinks |
| `VOICE_ASSISTANT_LOCAL_THINK_NOTE` | `Thinking this one through. The answer will take a little longer.` | shown on the desktop when thinking comes on for a turn; empty = no note |
| `VOICE_ASSISTANT_LOCAL_THINK_EFFORT` | empty | a level sent as `reasoning_effort` on thinking turns, for a model whose template takes one (DeepSeek V4.1: `low` to `max`, or 1 to 100); empty sends nothing |
| `VOICE_ASSISTANT_ROUTER_REPLY_CHECK` | `1` | judge each local reply (answered / unsupported / needed a tool) and record the raw answers |
| `VOICE_ASSISTANT_HARD_URL` / `_MODEL` | empty | an OpenAI-compatible server for hard questions (llama-server on another machine); empty = off |
| `VOICE_ASSISTANT_HARD_HISTORY_TURNS` | `6` | exchanges sent along as context |
| `VOICE_ASSISTANT_HARD_THINK` | `0` | let the hard backend reason too |

The threshold defaults are the ones in `router_calibration.json`; the file
under `~/.config/voice-assistant/` wins over the repo copy, and the variables
win over both.

### DeepSeek Harness

| variable | default | meaning |
|---|---|---|
| `VOICE_ASSISTANT_DSH_MAX_TOKENS` | `2048` | reply cap under the harness |
| `VOICE_ASSISTANT_DSH_CONTEXT_WINDOW` | the server's `n_ctx` | context declared to the runtime (read from `/props` unless set; `32768` when the server cannot be asked) |
| `VOICE_ASSISTANT_DSH_ROTATE_TOKENS` | `24000` | prompt size at which it gets a fresh, recapped session; capped at 75% of the window |
| `VOICE_ASSISTANT_DSH_RECAP_CHARS` | `6000` | size of that recap |
| `VOICE_ASSISTANT_DSH_TOOL_TIMEOUT` | `45` | seconds one harness `bash` command may run |
| `VOICE_ASSISTANT_DSH_MAX_TOOL_CALLS` | `500` | tool calls in one turn before it is cut short |
| `VOICE_ASSISTANT_DSH_MAX_REPEATS` | `2` | times an identical call may run; one more ends the turn |
| `VOICE_ASSISTANT_DSH_HOME` | `~/.local/state/voice-assistant/dsh` | profile, patch and session logs |

### Listening

| variable | default | meaning |
|---|---|---|
| `VOICE_ASSISTANT_STT_ENGINE` | `moonshine` | `moonshine` or `whisper` |
| `VOICE_ASSISTANT_MOONSHINE_MODEL` | `medium_streaming` | `tiny`, `base`, or a `*_streaming` variant |
| `MOONSHINE_ORT_SINGLE_THREAD` | `1` (set by the assistant) | Moonshine's ONNX Runtime on one thread: on a 32-thread i9 the default spun every core (30 cores average) and was twice as slow; `0` to restore it |
| `VOICE_ASSISTANT_MOONSHINE_UPDATE_INTERVAL` | `0.25` | seconds of audio between decoding passes |
| `VOICE_ASSISTANT_WHISPER_MODEL` | `small` | fallback engine's model |
| `VOICE_ASSISTANT_WHISPER_DEVICE` | `auto` | `auto`, `cuda` or `cpu` |
| `VOICE_ASSISTANT_VOCABULARY` | `~/.config/voice-assistant/vocabulary.txt` | proper nouns to repair |
| `VOICE_ASSISTANT_VOCABULARY_RATIO` | `0.80` | how close a near-miss must be |
| `VOICE_ASSISTANT_VAD_START` / `_STOP` | `0.5` / `0.35` | Silero speech thresholds |
| `VOICE_ASSISTANT_VAD_WINDOWS` | `3` | 32 ms windows before a turn starts |
| `VOICE_ASSISTANT_PRE_ROLL` | `0.6` | seconds of audio kept from before speech is detected, so the first word is not clipped |
| `VOICE_ASSISTANT_SMART_TURN` | `1` | semantic end-of-turn detection |
| `VOICE_ASSISTANT_SMART_TURN_CHECKPOINTS` | `0.45:0.90,0.70:0.70,1.10:0.40,1.60:0.20` | `silence:probability` pairs; raise to be cut off less |
| `VOICE_ASSISTANT_SMART_TURN_LEAD` | `0.12` | seconds before each checkpoint that smart-turn is asked |
| `VOICE_ASSISTANT_SMART_TURN_THREADS` | `4` | ONNX threads for the classifier |
| `VOICE_ASSISTANT_SILENCE_TIMEOUT` | `2.0` | ends the turn regardless |
| `VOICE_ASSISTANT_SAVE_TURNS` | `0` | keep each turn's audio and end-of-turn record (see End of turn) |
| `VOICE_ASSISTANT_SAVE_TURNS_DIR` / `_KEEP` | `~/.local/state/voice-assistant/turns` / `300` | where, and how many |

### Speaking

| variable | default | meaning |
|---|---|---|
| `VOICE_ASSISTANT_TTS_ENGINE` | `pocket` | `pocket`, `kokoro` or `supertonic` |
| `VOICE_ASSISTANT_POCKET_VOICE` | `af_heart` | a voice in `voices/`, a Pocket preset, or a path to a clip |
| `VOICE_ASSISTANT_TTS_VOICE` | `af_heart` | Kokoro voice, when Kokoro is selected |
| `VOICE_ASSISTANT_SUPERTONIC_VOICE` | `M1` | Supertonic voice style |
| `VOICE_ASSISTANT_TTS_SPEED` | `1.0` | Kokoro only; Pocket ignores it |
| `VOICE_ASSISTANT_TTS_THREADS` | physical cores (max 8) | threads for synthesis (Kokoro, Pocket) |
| `VOICE_ASSISTANT_TTS_MAX_THREADS` | `8` | most threads a TTS engine (Kokoro, Pocket) gets; the default count is the physical cores this process may run on, up to this |
| `VOICE_ASSISTANT_TTS_PREBUFFER` | `0.35` | seconds queued before the first word plays |
| `VOICE_ASSISTANT_TTS_PREBUFFER_WAIT` | `1.2` | deadline on that wait |
| `VOICE_ASSISTANT_REMOTE_STT` | (unset) | recognition server(s) on the LAN, `host:port`, comma-separated for a pool (see Speech on the LAN); unset = the boards found on the LAN |
| `VOICE_ASSISTANT_LOCAL_SPEECH` | `1` | `0` = load no recogniser and no voice on this machine: all speech goes to the LAN servers, on every tier. For a machine too small to hold the engines (a 1 GB Raspberry Pi), which is then the microphone, the voice detector and the loudspeaker. With no server answering it hears and says nothing |
| `VOICE_ASSISTANT_VAD_ENGINE` | `torch` | `onnx` = run the voice detector (the same Silero model) on onnxruntime and never load torch, which is about 200 MB of memory on a machine that does nothing else with it. Needs `pip install onnxruntime`. Only worth it together with `VOICE_ASSISTANT_LOCAL_SPEECH=0` and `VOICE_ASSISTANT_VOICE_UNLOCK=0`: the local recogniser and the voiceprint (voice unlock, voice-only) load torch anyway |
| `VOICE_ASSISTANT_START_ON` | `0` | `1` = voice mode is on as soon as the service is ready, for a machine with no key to press; SIGUSR1 still toggles it |
| `VOICE_ASSISTANT_SILENT_WHEN_UNHEARD` | `0` | `1` = a reply is not spoken when nobody would hear it (no output device, the default output muted or at zero, or a jack that reports nothing plugged in); the words still reach the transcript and the microphone is back as soon as the model is done. A jack that cannot tell (a Raspberry Pi's) counts as plugged in |
| `VOICE_ASSISTANT_MACHINE_NOTES` | `~/.config/voice-assistant/machine-notes.md` | the owner's notes about this machine for the local model, added to its instructions: what is attached and the commands that drive it. Read once at start |
| `VOICE_ASSISTANT_REMOTE_TTS` | (unset) | synthesis server(s) on the LAN, URLs, comma-separated for a pool; unset = the boards found on the LAN |
| `VOICE_ASSISTANT_SPEECH_DISCOVER_INTERVAL` | `300` | seconds between looks for speech boards announcing themselves over mDNS (every minute while none is found), for a kind with no list above; `0` = never look |
| `VOICE_ASSISTANT_REMOTE_TTS_VOICE` | `af_heart` | the synthesis server's own voice name |
| `VOICE_ASSISTANT_REMOTE_SPEECH_TIERS` | `network,openai,claude,gemini` | tiers that use the LAN speech servers |
| `VOICE_ASSISTANT_SPEECH` | `network` | `local` keeps recognition and synthesis on this machine whatever the tier; `network` uses the LAN speech servers for the tiers above. Local whenever no server is configured; SUPER+SHIFT+M, `assistant --speech` and "switch speech to local" write it back |
| `VOICE_ASSISTANT_REMOTE_TTS_PREBUFFER` | `0.8` | seconds queued before a board's first word plays |
| `VOICE_ASSISTANT_REMOTE_TTS_AHEAD` | `4` | units of a reply synthesising at once on the board pool, one per board answering, played in order; `1` is one at a time |
| `VOICE_ASSISTANT_TTS_SPLIT_FIRST` | `1` | a reply's first sentence, when longer than 60 characters, is spoken as two units cut once at its first natural pause (comma, semicolon, colon, dash) so the first word comes sooner; `0` keeps it whole |
| `VOICE_ASSISTANT_REMOTE_TTS_TIMEOUT` | `10` | seconds a board may go quiet mid-sentence before this machine's voice takes over; a board running full Kokoro on its CPU sends a long sentence a clause at a time |
| `VOICE_ASSISTANT_TTS_STREAM` | `1` | play audio as it is decoded (Pocket) rather than per sentence |
| `VOICE_ASSISTANT_TTS_TAIL_GATE` | `0.35` | silence held after playback before the mic is trusted |
| `VOICE_ASSISTANT_LISTEN_CHIME` | `1` | chime when the mic goes live again after a reply |
| `VOICE_ASSISTANT_WAKE_SCREEN` | `1` | voice mode coming on and hearing speech end the screensaver and wake the screen, like a mouse nudge (Shift via `wtype` on Hyprland/Sway, Mutter idle reset on GNOME); a lock screen stays locked. With voice-only judging, or locked with voice unlock on, a turn wakes it only once it gets through (locked: once it is in your voice), so a TV cannot keep the machine from locking or the locked screen lit |
| `VOICE_ASSISTANT_VOICE_UNLOCK` | `1` | unlock hyprlock by saying the phrase it shows, in your voice (see Voice unlock) |
| `VOICE_ASSISTANT_VOICE_UNLOCK_THRESHOLD` / `_ATTEMPTS` | `0.6` / `5` | voice score needed (same speaker about 0.7–0.85), tries in a voice that isn't yours before voice unlock turns off for that lock |
| `VOICE_ASSISTANT_VOICEPRINT_MIN` / `_SAMPLES` | `8` / `20` | turns before voice unlock is ready, and before it stops learning |
| `VOICE_ASSISTANT_VOICE_ONLY` | `0` | ignore every voice but yours (see Voice-only); toggles write it back |
| `VOICE_ASSISTANT_VOICE_ONLY_THRESHOLD` | `0.45` | voice score a turn needs with voice-only on; turns under 1.5 s need 0.35 |
| `VOICE_ASSISTANT_WAKE_CMD` | (unset) | extra shell command run on the same wake, e.g. `$HOME/.local/bin/screensaver stop` for a screensaver window the idle daemon has lost track of |

### Desktop

| variable | default | meaning |
|---|---|---|
| `VOICE_ASSISTANT_DESKTOP` | detected | `hyprland`, `gnome`, … |
| `VOICE_ASSISTANT_NOTIFY_EXPIRE` | `1000` on GNOME, `4000` elsewhere | ms a notification stays up. GNOME queues banners, so there it is also the lag before the next one can show and raising it puts the banner behind reality; swaync stacks them, so it is only dwell time |
| `VOICE_ASSISTANT_NOTIFY_TRANSIENT` | `4` | seconds before a status notification closes itself; errors never do |
| `VOICE_ASSISTANT_TRANSCRIPT_TURNS` | `200` | entries kept in the transcript file; every tool call is one, so a tool-heavy turn must not evict the speech around it |
| `VOICE_ASSISTANT_SOCKET` | under `~/.local/state` | control socket `assistant` connects to |

## Privacy and what leaves the machine

| | audio | transcript | commands run |
|---|---|---|---|
| **local backend** | never leaves | never leaves | never leave |
| **dsh backend** | never leaves | never leaves | never leave |
| **network backend** | to the LAN speech servers, if set | to the LAN server | run here, output to the LAN server |
| **Claude backend** | to the LAN speech servers, if set | sent to Anthropic | sent to Anthropic |

Audio is never uploaded to the internet in any mode: VAD, transcription,
end-of-turn detection and synthesis are all local by default. With Speech on
the LAN set, the network and Claude tiers send your recorded speech, and the
text of each reply, to those LAN servers; the local tier never does. In local mode the only outbound traffic is
`web_search` / `fetch_page` / `weather`, and only when the model chooses to use
them: a search goes to your SearXNG, which passes it on to its engines, when one
is set, and `weather` sends Open-Meteo the place name and its coordinates. Model
weights are downloaded once, on first run. A screenshot or camera frame is taken
only when the model calls `look`, and goes where the transcript goes: nowhere on
the local backend, to the LAN server on the network one.

Nothing is recorded until you press the key, and nothing is kept on disk
unless you turn on `VOICE_ASSISTANT_SAVE_TURNS`. With voice unlock or voice-only
on, the disk also keeps a voiceprint: numbers describing your voice, not
recordings. There is no wake word, which is a
deliberate trade: you give up "hey computer" and get a microphone that is
provably idle the rest of the time.

**Both backends run with full shell access** and are told to confirm before
anything irreversible, but that is a prompt, not a sandbox. Every command is
logged. `VOICE_ASSISTANT_LOCAL_TOOLS=0` turns the local model into an
answer-only assistant.

## Power, suspend and GPU passthrough

If the local model is installed, `setup.sh` also installs `qwen38-sleep.service`
and `qwen38-wake.service`, which unload the model before suspend and reload it
after resume. This is not tidiness: the NVIDIA driver runs with
`NVreg_PreserveVideoMemoryAllocations=1`, so it copies *all* of VRAM to disk on
suspend. With the model resident that is 15.2 GB — measured at 84 s inside
`nvidia-suspend.service` plus a 40 s filesystem sync, an `NVRM: Error in service
of callback`, and a black screen on resume.

A `/usr/lib/systemd/system-sleep/` hook does **not** work for this: those run
from `systemd-suspend.service`, and `nvidia-suspend.service` is ordered
`Before=` it, so the dump has already happened. The unit must be ordered
`Before=nvidia-suspend.service`.

Before passing the GPU through to a VM, run `voice-llm claude` (stops the server
now) or `voice-llm claude --disable` (and keeps it from returning at boot). The
assistant keeps working either way, because nothing in the speech pipeline wants
a GPU.

## Troubleshooting

**It cuts me off mid-sentence.** Raise the early checkpoints:
`VOICE_ASSISTANT_SMART_TURN_CHECKPOINTS="0.6:0.95,0.9:0.8,1.4:0.6,1.9:0.5"`. A
false "unfinished" only costs the wait to the next checkpoint.

**It waits too long after I stop.** Lower them (the first one trades speed for
cut-offs between sentences, see End of turn), or check that smart-turn loaded
at all — without it you get the flat `VOICE_ASSISTANT_SILENCE_TIMEOUT` (2.0 s).
`voice-assistant-ctl logs` says which. `VOICE_ASSISTANT_SAVE_TURNS=1` keeps the
turns it got wrong for a closer look.

**Speech is chunky and stop-start.** Synthesis is slower than realtime on this
machine. Confirm the engine is `pocket`, not `kokoro`, and check whether the CPU
is thermally throttling (`Playback: N gaps mid-reply` in the log counts it).
Raising `VOICE_ASSISTANT_TTS_PREBUFFER` buys a little headroom.

**It mishears the same name every time.** Add it to
`~/.config/voice-assistant/vocabulary.txt`. If that does not take, the miss is
not phonetically close enough; try a lower `VOICE_ASSISTANT_VOCABULARY_RATIO`,
carefully.

**It reads tool calls or code out loud.** That is the markup gate missing a
pattern. Open an issue with the log line.

**The GNOME indicator does not appear.** Extensions load only at login on
Wayland. Log out and back in. `./setup.sh --desktop` reinstalls it.

**SUPER does nothing on GNOME.** Bare SUPER is the activities key; the toggle is
SUPER+ALT there. See [Desktop](#desktop).

**No sound, or the mic goes dead after a reply.** Check PipeWire is running and
that the service can see a notification daemon. The assistant reopens the
capture stream when the driver goes silent, and holds the playback stream open
across turns, because closing it froze the microphone.

**The local model never starts.** `voice-llm status` shows whether the server is
serving, loading, or failed, and `voice-llm logs` shows why. Loading from cold
takes ~35 s, during which questions go to Claude if the fallback is on.

**A menu item in the indicator does nothing.** The extension calls the installed
`assistant` command, and if that copy is older than the checkout it rejects the
flag and exits, silently. `./test_installation.py` names any installed copy that
differs from the checkout and how to refresh it; the extension also logs what
the command said to the journal (`journalctl --user -b -S -5min`).

**I edited the extension and nothing changed.** JavaScript loads only at login.
`gnome-extensions disable` then `enable` reloads the *stylesheet* only. Copy it
into place with `./setup.sh --desktop`, then log out and back in.

**The transcript shows no thinking.** Only models that reason first produce any:
Fable, or the local model with `VOICE_ASSISTANT_LOCAL_THINK=1`. Opus at the
default settings answers directly.

**Everything is slow on battery.** Unrelated to this project, but worth knowing:
power-profiles-daemon uses a more power-saving CPU preference when unplugged.

## Files

| File | Description |
|------|-------------|
| `voice_assistant.py` | The assistant |
| `web_tools.py` | Web search (SearXNG first when set, keyless sources otherwise) and page fetch, shared by the local backends |
| `weather_tools.py` | Current weather and forecast from Open-Meteo, shared the same way |
| `look_tools.py` | Screenshot, webcam frame and image file for `look`, downscaled to JPEG |
| `dsh_web_mcp.py` | The same three tools served to the DeepSeek Harness over MCP |
| `turn_router.py` | The turn router: one `/judge` call per turn, calibrated, failing open |
| `llm_discovery.py` | The LAN scan for model servers, shared by `voice-llm discover` and the swap key |
| `router_calibration.json` | Its rubric fit and thresholds (`~/.config/voice-assistant/` copy wins) |
| `remote_speech.py` | Speech on the LAN: recognition and synthesis on other machines, with this one's engines as the fallback |
| `tests/test_turn_router.py` | Router tests; `.venv/bin/python -m pytest tests` |
| `setup.sh` | One-shot installer, including the local LLM stack |
| `voice-assistant-ctl` | start / stop / status / toggle / logs / test |
| `voice-llm` | Switch and inspect the LLM backend |
| `assistant` | Ask from a terminal, in the same conversation as the voice |
| `voice-assistant.service` | Systemd user unit |
| `test_installation.py` | Installation checks |
| `voices/` | Saved Pocket voices and their reference clips |
| `contrib/gnome/` | GNOME Shell indicator extension |
| `contrib/hyprland/` | Hyprland key bindings |
| `contrib/jabra/` | Jabra call buttons as the voice switch: helper, user unit, udev rule |
| `contrib/qwen38.service` | Model server unit (installed when the GPU qualifies) |
| `contrib/qwen38-gpu-ok` | VRAM guard, so one unit file is safe on every machine |
| `contrib/qwen38-sleep*` | Unload/reload the model around suspend |

## Credits

- [Silero VAD](https://github.com/snakers4/silero-vad) — voice activity detection
- [Moonshine](https://github.com/usefulsensors/moonshine) — streaming speech recognition
- [faster-whisper](https://github.com/SYSTRAN/faster-whisper) — fallback recognition
- [smart-turn v3](https://huggingface.co/pipecat-ai/smart-turn-v3) — end-of-turn detection (BSD-2-Clause, © Daily)
- [Pocket TTS](https://github.com/kyutai-labs/pocket-tts) — speech synthesis (kyutai)
- [Kokoro](https://github.com/thewh1teagle/kokoro-onnx) — alternative synthesis
- [llama.cpp](https://github.com/ggml-org/llama.cpp) — local model serving
- [DeepSeek Harness](https://github.com/deepseek-ai/deepseek-harness) — alternative agent runtime

## Addendum: for the next reader, human or model

This is for whoever picks the project up cold: a person deciding whether to
run it, or an assistant asked to change it. It is the shortest true account of
what the thing does, and of the things that are not visible in the code.

### What it is, in one breath

A push-to-talk voice assistant for a Wayland desktop. Voice detection,
streaming recognition, semantic end-of-turn and synthesis all run locally on
the CPU. The thinking is Claude Code, or a local Qwen served by llama.cpp,
either with full shell access. The conversation is shown live in a top-bar
indicator; notifications are only for status. Nothing needs a GPU except the
optional local model.

### Where things are

- **One program**, `voice_assistant.py`. `VoiceAssistant` owns the loop.
  `ClaudeSession` and `DshSession` are the persistent backends. Every question,
  spoken or typed, goes through `_query_and_speak`; `_run_turn` picks the
  backend; `_finish_turn` ends the turn. `_notify` is status popups.
  `_append_transcript` and `_stream_transcript` write the indicator's
  transcript. `_set_status` publishes the status file. `set_claude_setting`
  changes model or effort. `_control_command` is the socket protocol the
  `assistant` command speaks.
- **State**, in `~/.local/state/voice-assistant/`: `status` (phase, backend,
  model, effort), `transcript.json` (the last 200 entries, roles `you`,
  `assistant`, `thinking`, `tool`, `system`), `turn_context.json` (for the
  time-gap marker), `session_id`, `voice-assistant.log`, `voice-assistant.pid`.
  The control socket lives in `$XDG_RUNTIME_DIR`.
- **Config**, in `~/.config/voice-assistant/`: `env` holds every
  `VOICE_ASSISTANT_*` above, and the backend, model and effort are written back
  into it when changed at runtime; `vocabulary.txt` holds names to repair.
- **Copies.** The extension under `contrib/gnome/` is installed as a copy in
  `~/.local/share/gnome-shell/extensions/`, and `assistant`, `voice-llm` and
  `voice-assistant-ctl` as copies in `~/.local/bin`. The service itself runs the
  checkout directly. Editing a copied file's source changes nothing until it is
  copied again; `./test_installation.py` names any copy that has drifted.

### What shows where

| surface | shows |
|---|---|
| indicator header | `Listening · Claude · fable · xhigh`, plus copy, new conversation, on/off |
| left click | the transcript, full height, selectable, code blocks clickable |
| right click | toggle, new conversation, swap backend, voice-only, local or network speech, Model and Effort submenus |
| notifications | status only: tool calls, model changes, speech switches, voice mode; all transient except errors |
| status file | phase and backend for waybar; also model, effort and the valid choices |
| `voice-assistant-ctl status` | service, process, phase, backend, Claude model and effort, session |
| the `[context: …]` line | prepended to a user turn only after a long gap, a restart or a reboot |

### Say it

- **"new conversation"**, "start over", "forget everything", "fresh start".
- **"switch to fable"** -- or opus, sonnet, haiku. Needs a switching verb and a
  short sentence; "use fable to explain the encoder" is a request, not a switch.
- **"set the effort to extra high"** -- or low, medium, high, max. Needs the
  word effort, thinking or reasoning.
- **"only listen to me"** / **"listen to everyone"** -- voice-only on and off.
  The whole sentence has to be the command.
- **"switch speech to local"** / **"use network speech"** -- speech on this
  machine or the LAN boards. Also a whole sentence.
- Tap the toggle key mid-reply to abort it.

### Things the code will not tell you

1. **If you are an assistant running inside this service**, restarting
   `voice-assistant.service` kills the process that is answering, mid-sentence.
   Either let the user do it, or schedule it detached with a delay so the spoken
   reply finishes first: `nohup bash -c 'sleep 12; systemctl --user restart
   voice-assistant.service' &`. The same pattern with `gnome-session-quit
   --logout --no-prompt` logs the user out cleanly, and that restarts *both*
   GNOME Shell and the assistant. A logout done by hand sometimes leaves the
   assistant running, because the new session overlaps the old one.
2. **Extension JavaScript loads only at login.** `gnome-extensions disable`
   then `enable` reloads the stylesheet and nothing else.
3. **`journalctl -S` silently rejects** the timestamp format `ps -o lstart=`
   prints, and with stderr discarded an empty result looks exactly like "no
   errors". Use `-S "-5min"` or `YYYY-MM-DD HH:MM:SS`. Extension `console.log`
   lines appear in `journalctl --user -b` as `gnome-shell[pid]: …`.
4. **`Meta` and `Clutter` cannot be introspected** from a plain `gjs` outside
   the shell process; only GLib and Gio can. Pure functions can be lifted into a
   temporary module and tested with `gjs -m` -- the selection highlight builder
   was.
5. **`timeout` on Ubuntu 26.04 is the uutils rewrite** and it crashed under us.
   Do not wrap commands in it.
6. **`sudo` logs its arguments** to `auth.log`. Never put a secret on a sudo
   command line; pass it on stdin.
7. **The `[context: …]` line** before a user turn is generated, not spoken. It
   means "what you remember may be stale", not "greet the user about the time".
8. **The recogniser hears the room.** Short fragments that make no sense --
   "post mode on", "you're a little" -- are usually the user talking to someone
   else. Ask; do not act on a guess. The user's surname arrives as "Fersman";
   that is what `vocabulary.txt` is for.

### Decisions, and the measurement behind each

- **The conversation lives in the indicator, not in notifications.** GNOME
  queues banners, ignores the expiry an app asks for, and the only way to clear
  one early also deletes it from the history. No tuning satisfies "newest thing
  visible" and "keep everything" at once; 5 s, 4 s, 2 s and 1 s each failed
  from a different direction.
- **Notifications are transient except errors.** Everything else is recorded
  better elsewhere, and GNOME never dismisses them itself.
- **`--replace-id` is never used.** It edits the tray entry in place and never
  raises a banner again; once the first banner has gone the update is invisible.
- **The transcript streams per clause**, and a change of role or a tool call
  closes the entry, so thinking, speech and commands appear in the order they
  happened rather than as a record afterwards.
- **A tool entry is the popup's description over the verbatim command.** The
  phrase glimpsed in a bubble is the line to scroll to.
- **Code blocks are clickable rows, not auto-copied.** Auto-copy clobbered the
  clipboard on every reply, and a Wayland selection dies with the process that
  set it; the Shell's own clipboard outlives everything.
- **Selection is driven from the capture phase and painted by us.** A press
  reaches the text in capture but its own handler never fires, and ClutterText
  paints a selection only while focused, which an open menu takes back. The
  highlight is a background span in the markup the run is already rendered
  with; copy slices the run's own character array.
- **Model and effort changes keep the session id**, so `--resume` carries the
  conversation across the switch. They are refused while an answer is in
  flight, because replacing the process would cut it off.
- **The time-gap marker fires only on a change.** A timestamp on every turn
  gets echoed back as small talk.
- **The transcript keeps 200 entries.** Every tool call is one, and at 40 a
  tool-heavy turn evicted the speech it was serving.
- **Pocket TTS is the default** because it stays faster than realtime on a
  throttled laptop CPU (RTF 0.48 against Kokoro's 1.23, measured at ~1.4 GHz).
- **This MacBook's hardware quirks** -- palm rejection, the lid, the sound card
  -- live in [fursman/Ubuntu](https://github.com/fursman/Ubuntu) under
  `macbook/`, not here.

### How to check a change

- `./test_installation.py`: 42 checks, including whether every installed copy
  matches the checkout.
- Python: bind the methods onto a stub object and call them against a temporary
  `TRANSCRIPT_FILE`. To test chunking, feed `_flush_sentences` a reply in small
  deltas, the way it actually arrives; testing `_prepare_for_speech` on a whole
  reply passes while the real path fails.
- JavaScript: lift pure functions into a temporary module and run `gjs -m`.
  Anything touching St, Clutter or Meta needs a login and the journal.
- When something silently does nothing, put one log line at the point of
  decision and read the journal with a valid timestamp. Do not guess twice.

## License

MIT

---

<sub>Keywords: Linux voice assistant · offline voice assistant · local voice
assistant · self-hosted AI assistant · Wayland · Hyprland · GNOME · Ubuntu ·
speech to text · text to speech · local LLM · llama.cpp · Qwen · Claude Code ·
voice control for Linux · push to talk · privacy-first voice assistant</sub>
