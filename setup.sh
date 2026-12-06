#!/bin/bash
set -e

# Voice Assistant setup (Hyprland or GNOME on Wayland).
#
# Installs the CPU pipeline (VAD, STT, end-of-turn model, TTS) on any machine,
# and additionally builds the local LLM stack when this machine has an NVIDIA
# GPU with enough VRAM to hold Qwen3.8-27B. Without one, the assistant answers
# with the `claude` CLI, and everything else is identical.
#
# Idempotent: re-running skips what is already done and never re-downloads.
#
#   ./setup.sh                 full install
#   ./setup.sh --no-llm        skip the local model even if the GPU qualifies
#   ./setup.sh --rebuild-llama rebuild llama.cpp
#   ./setup.sh --reinstall     recreate the Python venv from scratch
#   ./setup.sh --sleep-units   only (re)install the suspend/resume units
#   ./setup.sh --desktop       only (re)install the desktop integration: key
#                              bindings and the status indicator for this desktop

NO_LLM=0; REBUILD_LLAMA=0; REINSTALL=0; SLEEP_UNITS_ONLY=0; DESKTOP_ONLY=0
for a in "$@"; do
    case "$a" in
        --no-llm) NO_LLM=1 ;;
        --rebuild-llama) REBUILD_LLAMA=1 ;;
        --reinstall) REINSTALL=1 ;;
        --sleep-units) SLEEP_UNITS_ONLY=1 ;;
        --desktop) DESKTOP_ONLY=1 ;;
        -h|--help) sed -n '3,22p' "$0"; exit 0 ;;
        *) echo "unknown option: $a (try --help)"; exit 2 ;;
    esac
done

echo "🎤 Setting up the Voice Assistant..."

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

log_info() { echo -e "${BLUE}[INFO]${NC} $1"; }
log_success() { echo -e "${GREEN}[SUCCESS]${NC} $1"; }
log_warning() { echo -e "${YELLOW}[WARNING]${NC} $1"; }
log_error() { echo -e "${RED}[ERROR]${NC} $1"; }

if [[ ! -f "voice_assistant.py" ]]; then
    log_error "Please run this script from the voice-assistant directory"
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_FILE="$HOME/.config/voice-assistant/env"
UNIT_DIR="$HOME/.config/systemd/user"

# ── Local-LLM constants (used by install_local_llm and the summary) ──────
LLM_MIN_VRAM_MIB=15000        # "16 GB" cards report 16303-16384; the model needs ~15.3 GB
LLAMA_DIR="$HOME/llama.cpp"
MODEL_REPO="unsloth/Qwen3.8-27B-GGUF"
MODEL_FILE="Qwen3.8-27B-UD-IQ4_XS.gguf"
MODEL_DIR="$HOME/models/$MODEL_REPO"
MODEL_MIN_BYTES=14000000000   # the real file is 14,252,845,984 bytes

install_sleep_units() {
    # Only needed when the driver preserves VRAM across suspend: with a 15 GB
    # model resident that is an 84 s suspend and a black screen on resume.
    if ! grep -qs 'PreserveVideoMemoryAllocations: 1' /proc/driver/nvidia/params 2>/dev/null; then
        log_info "Driver does not preserve VRAM across suspend — sleep/wake units not needed"
        return 0
    fi
    log_info "Installing qwen38 sleep/wake units (unload the model around suspend)"
    sudo install -m 0755 contrib/qwen38-sleep /usr/local/sbin/qwen38-sleep
    sudo install -m 0644 contrib/qwen38-sleep.service contrib/qwen38-wake.service \
        /etc/systemd/system/
    sudo systemctl daemon-reload
    sudo systemctl enable qwen38-sleep.service qwen38-wake.service
    log_success "Suspend/resume units installed"
}

if [[ "$SLEEP_UNITS_ONLY" == 1 ]]; then
    install_sleep_units
    exit 0
fi

# ── Desktop integration ──────────────────────────────────────────────────
#
# The assistant itself is desktop-agnostic (notify-send, a status file, two
# signals). What differs per desktop is how the key bindings are declared and
# what draws the status: a waybar module on Hyprland, a Shell extension on
# GNOME. Everything in this section is idempotent and re-runnable on its own
# with `./setup.sh --desktop`.

detect_desktop() {
    local d="${XDG_CURRENT_DESKTOP:-}"
    [[ -z "$d" ]] && d=$(systemctl --user show-environment 2>/dev/null \
                          | sed -n 's/^XDG_CURRENT_DESKTOP=//p')
    local runtime="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
    if [[ -n "${HYPRLAND_INSTANCE_SIGNATURE:-}" || "${d,,}" == *hyprland* ]] \
        || compgen -G "$runtime/hypr/*/.socket.sock" >/dev/null; then
        echo hyprland
    elif [[ "${d,,}" == *gnome* ]]; then
        echo gnome
    else
        echo "${d:-unknown}"
    fi
}

# gsettings arrays are typed text; appending one element by hand is the only
# way to do it without pulling in Python for a one-liner.
gsettings_list_add() { # <schema> <key> <element>
    local cur
    cur=$(gsettings get "$1" "$2")
    [[ "$cur" == *"'$3'"* ]] && return 0
    if [[ "$cur" == "@as []" || "$cur" == "[]" ]]; then
        gsettings set "$1" "$2" "['$3']"
    else
        gsettings set "$1" "$2" "${cur%]}, '$3']"
    fi
}

gnome_keybinding() { # <slug> <name> <binding> <command>
    local path="/org/gnome/settings-daemon/plugins/media-keys/custom-keybindings/$1/"
    local schema="org.gnome.settings-daemon.plugins.media-keys.custom-keybinding:$path"
    gsettings set "$schema" name "$2"
    gsettings set "$schema" binding "$3"
    gsettings set "$schema" command "$4"
    gsettings_list_add org.gnome.settings-daemon.plugins.media-keys custom-keybindings "$path"
}

install_gnome_integration() {
    local uuid="voice-assistant-indicator@fursman.com"
    local src="$SCRIPT_DIR/contrib/gnome/$uuid"
    local dst="$HOME/.local/share/gnome-shell/extensions/$uuid"
    local changed=0

    log_info "Installing the GNOME Shell indicator ($uuid)..."
    mkdir -p "$dst"
    while IFS= read -r -d '' f; do
        rel="${f#"$src"/}"
        if ! cmp -s "$f" "$dst/$rel"; then
            install -D -m 0644 "$f" "$dst/$rel"
            changed=1
        fi
    done < <(find "$src" -type f -print0)
    # Enabled through the setting rather than `gnome-extensions enable`: the
    # CLI refuses an extension the running Shell has not loaded yet, and on
    # Wayland it will not load a new one until the next login.
    gsettings_list_add org.gnome.shell enabled-extensions "$uuid"

    log_info "Installing GNOME key bindings..."
    # Bare SUPER is GNOME's activities key, so the toggle is the SUPER+ALT
    # chord (Command+Option on a Mac keyboard). A modifier can be the key of a
    # binding as long as it is named as a keysym, and the chord is bound in
    # both orders so it does not matter which one goes down first. SUPER+M
    # swaps the model, as on Hyprland; GNOME binds that to the notification
    # list by default and keeps SUPER+V for it. SUPER+CTRL+V toggles
    # voice-only and SUPER+SHIFT+M where speech runs, as on Hyprland.
    local tray
    tray=$(gsettings get org.gnome.shell.keybindings toggle-message-tray)
    if [[ "$tray" == *"<Super>m"* ]]; then
        gsettings set org.gnome.shell.keybindings toggle-message-tray "['<Super>v']"
        log_info "  freed SUPER+M from the notification list (still on SUPER+V)"
    fi
    gnome_keybinding voice-toggle "Voice assistant: toggle" "<Super>Alt_L" \
        "$HOME/.local/bin/voice-assistant-ctl toggle"
    gnome_keybinding voice-toggle-alt "Voice assistant: toggle (Alt first)" "<Alt>Super_L" \
        "$HOME/.local/bin/voice-assistant-ctl toggle"
    gnome_keybinding voice-new-session "Voice assistant: new conversation" "<Shift><Super>a" \
        "$HOME/.local/bin/voice-assistant-ctl new-session"
    gnome_keybinding voice-swap-model "Voice assistant: swap model" "<Super>m" \
        "$HOME/.local/bin/assistant --swap"
    gnome_keybinding voice-only "Voice assistant: only my voice" "<Primary><Super>v" \
        "$HOME/.local/bin/assistant --voice-only toggle"
    gnome_keybinding voice-speech "Voice assistant: speech local or network" "<Shift><Super>m" \
        "$HOME/.local/bin/assistant --speech toggle"

    # Ubuntu's dock (dash-to-dock) is a fixed strip by default and steals a
    # row of every screen. Make it hide itself and slide up only when the
    # pointer presses against the bottom edge. Intellihide off so it hides
    # even on an empty desktop. Skipped quietly where the schema is absent
    # (stock GNOME without the extension).
    local dock=org.gnome.shell.extensions.dash-to-dock
    if gsettings list-schemas | grep -qx "$dock"; then
        log_info "Hiding the dock until the pointer hits the bottom edge..."
        gsettings set "$dock" dock-fixed false
        gsettings set "$dock" intellihide false
        gsettings set "$dock" autohide true
        gsettings set "$dock" require-pressure-to-show true
    fi

    DESKTOP_NOTES=(
        "Keys: SUPER+ALT toggles voice mode, SUPER+SHIFT+A starts a new"
        "      conversation, SUPER+M swaps the model, SUPER+CTRL+V turns"
        "      voice-only on or off, SUPER+SHIFT+M switches speech between"
        "      local and network (all active now)."
        "Dock: auto-hidden; push the pointer into the bottom edge to show it."
    )
    if [[ "$changed" == 1 ]]; then
        DESKTOP_NOTES+=(
            "Top-bar indicator: installed. GNOME on Wayland only loads new or"
            "      changed extensions at login, so log out and back in to see it."
        )
    else
        DESKTOP_NOTES+=("Top-bar indicator: already installed and up to date.")
    fi
}

install_hyprland_integration() {
    local conf="$SCRIPT_DIR/contrib/hyprland/hyprland-voice-assistant.conf"
    local hypr="$HOME/.config/hypr/hyprland.conf"
    if [[ -f "$hypr" ]] && grep -q 'voice-assistant' "$hypr"; then
        DESKTOP_NOTES=("Hyprland: hyprland.conf already references the assistant; nothing to do.")
    else
        DESKTOP_NOTES=(
            "Hyprland: add the key bindings with ONE of"
            "      echo 'source = $conf' >> $hypr"
            "      cat $conf >> $hypr"
            "      then reload Hyprland. Waybar module: see README.md."
        )
    fi
}

DESKTOP_NOTES=()
DESKTOP_KIND=$(detect_desktop)
case "$DESKTOP_KIND" in
    gnome)    install_gnome_integration ;;
    hyprland) install_hyprland_integration ;;
    *)
        DESKTOP_NOTES=(
            "Desktop '$DESKTOP_KIND' has no integration here. Bind two commands:"
            "      voice-assistant-ctl toggle        (voice mode on/off)"
            "      voice-assistant-ctl new-session   (fresh conversation)"
            "      and read ~/.local/state/voice-assistant/status for the phase."
        )
        ;;
esac

if [[ "$DESKTOP_ONLY" == 1 ]]; then
    log_success "Desktop integration ($DESKTOP_KIND) done"
    printf '   %s\n' "${DESKTOP_NOTES[@]}"
    exit 0
fi

# ── System Requirements ──────────────────────────────────────────────────

log_info "Checking system requirements..."

if ! python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)'; then
    log_error "Python 3.11+ is required (found $(python3 --version))"
    exit 1
fi

if ! systemctl --user is-active pipewire &>/dev/null; then
    log_warning "PipeWire is not running. Starting it..."
    systemctl --user start pipewire || log_warning "could not start pipewire"
fi

# libnotify-bin and a notification daemon are not optional extras: the
# assistant's entire visual channel is notify-send, and a missing binary used
# to surface as an unexplained crash in the toggle handler.
REQUIRED_PACKAGES=(
    "python3-venv"
    "python3-dev"
    "portaudio19-dev"
    "libportaudio2"
    "espeak"
    "pipewire-bin"
    "pipewire-pulse"
    "libnotify-bin"
    "libglib2.0-bin"
    "pkg-config"
    "build-essential"
    "curl"
)

MISSING_PACKAGES=()
for pkg in "${REQUIRED_PACKAGES[@]}"; do
    dpkg -s "$pkg" &>/dev/null || MISSING_PACKAGES+=("$pkg")
done

if [ ${#MISSING_PACKAGES[@]} -ne 0 ]; then
    log_warning "Installing missing system packages: ${MISSING_PACKAGES[*]}"
    sudo apt-get update
    sudo apt-get install -y "${MISSING_PACKAGES[@]}"
fi

# Something has to own org.freedesktop.Notifications for anything to be
# visible. GNOME Shell and KDE serve it themselves; on Hyprland or Sway that is
# swaync, mako or dunst.
if ! gdbus call --session --dest org.freedesktop.Notifications \
        --object-path /org/freedesktop/Notifications \
        --method org.freedesktop.Notifications.GetServerInformation &>/dev/null; then
    log_warning "No notification server is running — the assistant will still"
    log_warning "  speak, but nothing will be shown on screen. On Hyprland/Sway"
    log_warning "  start swaync, mako or dunst; GNOME and KDE provide their own."
fi

# ── Directories ──────────────────────────────────────────────────────────

log_info "Creating directories..."
mkdir -p ~/.local/bin ~/.local/state/voice-assistant ~/.cache/voice-assistant "$UNIT_DIR"

# ── Python Virtual Environment ───────────────────────────────────────────

if [[ -x ".venv/bin/python" && "$REINSTALL" != 1 ]]; then
    log_info "Reusing existing virtual environment (--reinstall to rebuild)"
else
    [[ -d ".venv" ]] && { log_warning "Recreating virtual environment"; rm -rf .venv; }
    log_info "Creating Python virtual environment..."
    python3 -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate

log_info "Upgrading pip..."
pip install --upgrade pip wheel setuptools

# ── Install Dependencies ─────────────────────────────────────────────────

# CPU-only, deliberately. torch is here purely for Silero VAD, so the CUDA
# build would be ~3.7GB of dead weight (it took the venv from 1.5GB to 5.2GB),
# and it is exactly the dependency that broke this app while the dGPU was
# passed through to the Windows VM.
log_info "Installing CPU-only PyTorch (for Silero VAD)..."
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu

log_info "Installing Python dependencies..."
pip install -r requirements.txt

log_info "Installing voice-assistant package..."
pip install -e . --no-deps

# The `claude` CLI is not an optional extra: it is one of the two LLM backends
# and the only one on a machine with no big GPU. A fresh install has no reason
# to already have it.
if command -v claude &>/dev/null; then
    log_info "claude CLI: $(command -v claude)"
else
    log_info "Installing claude CLI (native installer)..."
    if curl -fsSL https://claude.ai/install.sh | bash; then
        export PATH="$HOME/.local/bin:$PATH"
        command -v claude &>/dev/null \
            && log_success "claude CLI installed: $(claude --version 2>&1 | head -1)" \
            || log_warning "claude installed but not on PATH — add ~/.local/bin to PATH"
    else
        log_error "claude CLI install failed — install it manually from https://claude.ai/install.sh"
    fi
fi

# ── Runtime configuration (never clobbered once it exists) ───────────────

mkdir -p "$(dirname "$ENV_FILE")"
if [[ -s "$ENV_FILE" ]]; then
    log_info "Keeping existing $ENV_FILE"
else
    log_info "Writing $ENV_FILE (backend=auto)"
    cat > "$ENV_FILE" << 'ENVEOF'
# Voice assistant runtime configuration (read by voice-assistant.service).
# Switch backends with:  voice-llm auto | claude | qwen | network | dsh   (or the swap key)
#
# auto    = local llama-server when this machine has a >= 16 GB NVIDIA GPU and
#           qwen38.service is installed, else the network model if one is
#           configured below, else the Claude Code CLI
# claude  = Claude Code CLI, hosted (tools, filesystem, web; needs network)
# local   = llama-server on this machine (Qwen3.8-27B + run_shell tool, offline)
# network = a llama-server elsewhere on the LAN (VOICE_ASSISTANT_NETWORK_URL)
# dsh     = the local llama-server, driven by the DeepSeek Harness (DeepSeek's
#           open-source agent runtime, run locally): bash, editor, web tools
VOICE_ASSISTANT_LLM_BACKEND=auto
# Which harness drives the local model: native (the assistant's own tool
# loop) or dsh (the DeepSeek Harness).
VOICE_ASSISTANT_LOCAL_HARNESS=native
# Answer with Claude for a single query while the local or network model is
# loading or down, instead of telling the user the model did not answer.
VOICE_ASSISTANT_LLM_FALLBACK=1

# --- local backend (ignored when the backend resolves to claude) ---
VOICE_ASSISTANT_LOCAL_URL=http://127.0.0.1:8081/v1
VOICE_ASSISTANT_LOCAL_MODEL=qwen3.8-27b
VOICE_ASSISTANT_LOCAL_MAX_TOKENS=2048
VOICE_ASSISTANT_LOCAL_HISTORY_TURNS=12
# Qwen3.8 reasons by default; for voice that is pure latency, so it is off.
VOICE_ASSISTANT_LOCAL_THINK=0
# Reasoning tokens a turn the router calls hard may spend, on top of the reply cap.
# About 35 tok/s, so the full budget is a wait of roughly four minutes.
VOICE_ASSISTANT_LOCAL_THINK_BUDGET=8192

# --- network backend (a llama-server on another machine; unset = none) ---
# The swap key cycles local -> each network server -> Claude, skipping what is
# not here or not answering. The servers are this one plus any the assistant
# finds on the LAN (ports 8080-8082, every 5 minutes; 0 = never look), and the
# swap writes the one it lands on back here. The model name is asked of the
# server when not given.
#VOICE_ASSISTANT_NETWORK_URL=http://llm.lan:8080/v1
#VOICE_ASSISTANT_NETWORK_MODEL=
#VOICE_ASSISTANT_NETWORK_HARNESS=native
#VOICE_ASSISTANT_NETWORK_DISCOVER_INTERVAL=300

# --- tool access for the local model ---
# 1 = the model can run arbitrary shell commands (parity with the Claude
# backend, which runs with --dangerously-skip-permissions). 0 = answer only.
VOICE_ASSISTANT_LOCAL_TOOLS=1
VOICE_ASSISTANT_LOCAL_TOOL_TIMEOUT=30
VOICE_ASSISTANT_LOCAL_MAX_TOOL_ITERS=5

# --- web search and weather (the local models' web_search and weather tools) ---
# A SearXNG instance, with the JSON format enabled in its settings.yml, asked
# first; unset = Bing, Wikipedia and Google News alone, which are thin on
# anything live.
#VOICE_ASSISTANT_SEARXNG_URL=http://searxng.lan:8080
# Where "what's the weather" means when no place is named, and the units.
#VOICE_ASSISTANT_WEATHER_PLACE=Victoria, BC
#VOICE_ASSISTANT_WEATHER_UNITS=metric

# --- DeepSeek Harness (backend dsh) ---
# Its minimal profile has no compaction: past this many prompt tokens the
# harness gets a fresh session seeded with a recap of the recent exchanges.
VOICE_ASSISTANT_DSH_ROTATE_TOKENS=24000
VOICE_ASSISTANT_DSH_MAX_TOKENS=1024

# --- speech recognition ---
# medium_streaming, not small: on REAL speech (LibriSpeech) it cuts word error
# rate from 11.5% to 7.8%, and on command audio from 9.2% to 5.7%. Because it
# transcribes while you talk, the extra size costs nothing after you stop.
VOICE_ASSISTANT_MOONSHINE_MODEL=medium_streaming

# --- end of turn ---
# smart-turn v3 decides when you have finished speaking, instead of waiting a
# fixed timeout. Set to 0 to go back to the silence timeout alone.
VOICE_ASSISTANT_SMART_TURN=1
# "<silence seconds>:<probability needed to end the turn>". The bar comes down
# as the pause lengthens, so a mid-sentence breath does not end your turn but a
# pause that keeps going does. Raise the early numbers if it still cuts you off;
# a false "unfinished" only costs the wait to the next checkpoint. Left to the
# code's defaults (shown) so a retuned schedule reaches existing installs.
#VOICE_ASSISTANT_SMART_TURN_CHECKPOINTS=0.45:0.90,0.70:0.70,1.10:0.40,1.60:0.20
# Ends the turn regardless, when smart-turn keeps saying "unfinished".
#VOICE_ASSISTANT_SILENCE_TIMEOUT=2.0
# Keep each turn's audio and what the end-of-turn logic made of it, to see
# why a turn was cut off or waited (~/.local/state/voice-assistant/turns).
#VOICE_ASSISTANT_SAVE_TURNS=1

# --- whose voice ---
# Ignore turns in any voice but yours (SUPER+CTRL+V toggles it and writes it
# here). Unlocking the screen by voice is separate, and on: 0 turns it off.
#VOICE_ASSISTANT_VOICE_ONLY=1
#VOICE_ASSISTANT_VOICE_UNLOCK=0
ENVEOF
fi

# A model server elsewhere on the LAN, offered when none is configured. Only
# asked about at a terminal; otherwise the line to add is printed. A setting
# already in the env file is never replaced.
if grep -qE '^VOICE_ASSISTANT_NETWORK_URL=.+' "$ENV_FILE"; then
    log_info "Network model: $(grep -E '^VOICE_ASSISTANT_NETWORK_URL=' "$ENV_FILE" | tail -1 | cut -d= -f2-)"
else
    log_info "Looking for a model server on the LAN (ports ${VOICE_LLM_DISCOVER_PORTS:-8080 8081 8082})..."
    mapfile -t FOUND < <("$SCRIPT_DIR/voice-llm" discover 2>/dev/null || true)
    if (( ${#FOUND[@]} == 0 )); then
        log_info "  none found (set VOICE_ASSISTANT_NETWORK_URL in $ENV_FILE to add one)"
    else
        for i in "${!FOUND[@]}"; do
            read -r url model host <<< "${FOUND[$i]}"
            [[ "$host" == "-" ]] && host=""     # no reverse DNS for it
            log_info "  $((i + 1))) $url  $model${host:+  ($host)}"
        done
        pick=""
        if [[ -t 0 ]]; then
            read -r -p "Use 1 as the network model? [y/N, or another number] " ans || ans=""
            [[ "$ans" =~ ^[Yy] ]] && pick=1
            [[ "$ans" =~ ^[0-9]+$ ]] && (( ans >= 1 && ans <= ${#FOUND[@]} )) && pick=$ans
        fi
        read -r url model host <<< "${FOUND[$(( ${pick:-1} - 1 ))]}"
        if [[ -n "$pick" ]]; then
            {
                echo
                echo "# Found on the LAN by setup.sh (voice-llm discover)."
                echo "VOICE_ASSISTANT_NETWORK_URL=$url"
                grep -qE '^VOICE_ASSISTANT_NETWORK_MODEL=.+' "$ENV_FILE" \
                    || echo "VOICE_ASSISTANT_NETWORK_MODEL=$model"
            } >> "$ENV_FILE"
            log_success "Network model: $model at $url"
        else
            log_info "  to use it, add to $ENV_FILE:"
            log_info "    VOICE_ASSISTANT_NETWORK_URL=$url"
            log_info "    VOICE_ASSISTANT_NETWORK_MODEL=$model"
        fi
    fi
fi

# ── Models ───────────────────────────────────────────────────────────────

# Pre-download exactly the STT model the env file selects. Getting this wrong
# means the first run downloads ~291 MB inside the service with no progress
# indicator, or fails outright on a machine that is offline.
STT_ARCH=$(grep -E '^VOICE_ASSISTANT_MOONSHINE_MODEL=' "$ENV_FILE" 2>/dev/null | tail -1 | cut -d= -f2)
STT_ARCH=${STT_ARCH:-medium_streaming}
log_info "Pre-downloading Moonshine STT model: $STT_ARCH"
if ! python3 - "$STT_ARCH" << 'PYEOF'
import sys
import moonshine_voice as mv
name = sys.argv[1].strip().upper().replace("-", "_")
arch = getattr(mv.ModelArch, name, None)
if arch is None:
    sys.exit(f"{name}: not a Moonshine architecture; "
             f"try one of {[a.name.lower() for a in mv.ModelArch]}")
path, _ = mv.get_model_for_language("en", arch)
print(f"cached at {path}")
PYEOF
then
    log_error "Moonshine $STT_ARCH could not be fetched"
    log_error "  (BASE_STREAMING is in the enum but has no published English model)"
    log_error "  The first run will retry, or fall back to Whisper."
fi

# smart-turn v3.2: 8.7 MB, decides when the user has stopped talking.
SMART_TURN_FILE="$HOME/.cache/voice-assistant/smart-turn-v3.2-cpu.onnx"
if [[ -s "$SMART_TURN_FILE" ]]; then
    log_info "smart-turn model already present"
else
    log_info "Downloading smart-turn v3.2 end-of-turn model (8.7 MB)..."
    if curl -fL --retry 3 -o "$SMART_TURN_FILE.part" \
        "https://huggingface.co/pipecat-ai/smart-turn-v3/resolve/main/smart-turn-v3.2-cpu.onnx"
    then
        mv "$SMART_TURN_FILE.part" "$SMART_TURN_FILE"
        log_success "smart-turn model downloaded"
    else
        rm -f "$SMART_TURN_FILE.part"
        log_warning "smart-turn download failed — the assistant will fall back to a"
        log_warning "  fixed silence timeout (slower, but it works). It retries at startup."
    fi
fi

# Kokoro TTS weights: ~340 MB of binary that are NOT in this repo, so a fresh
# clone has no voice at all until they are fetched.
KOKORO_RELEASE="https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0"
for f in kokoro-v1.0.onnx voices-v1.0.bin; do
    if [[ -s "$f" ]]; then
        log_info "$f already present"
    else
        log_info "Downloading $f ..."
        if ! curl -fL --retry 3 -o "$f.part" "$KOKORO_RELEASE/$f"; then
            rm -f "$f.part"
            log_error "Failed to download $f — TTS will fall back to espeak"
            log_error "  fetch manually from $KOKORO_RELEASE/$f"
        else
            mv "$f.part" "$f"      # only rename once complete, so a killed
        fi                          # download never looks like a good file
    fi
done

# ── Local LLM (needs an NVIDIA GPU with >= 16 GB) ────────────────────────

install_local_llm() {
    if ! command -v nvidia-smi &>/dev/null; then
        if lspci 2>/dev/null | grep -qi 'nvidia'; then
            log_warning "NVIDIA GPU present but no driver (nvidia-smi missing)."
            log_warning "  Install it first (sudo ubuntu-drivers install; reboot; enrol the"
            log_warning "  MOK if Secure Boot asks), then re-run ./setup.sh"
        else
            log_info "No NVIDIA GPU — the assistant will answer with the claude CLI"
        fi
        return 0
    fi

    local row name total used cc
    row=$(nvidia-smi --query-gpu=name,memory.total,memory.used,compute_cap \
            --format=csv,noheader,nounits 2>/dev/null | sort -t, -k2 -nr | head -1) || row=""
    if [[ -z "$row" ]]; then
        log_warning "nvidia-smi found no device (driver not loaded, or the card is"
        log_warning "  passed through to a VM) — skipping the local model"
        return 0
    fi
    IFS=, read -r name total used cc <<< "$row"
    name="${name#"${name%%[![:space:]]*}"}"
    total=${total// /}; used=${used// /}; cc=${cc// /}
    if (( total < LLM_MIN_VRAM_MIB )); then
        log_info "$name has ${total} MiB VRAM (< ${LLM_MIN_VRAM_MIB})."
        log_info "  Qwen3.8-27B UD-IQ4_XS needs ~15.3 GB; using the claude CLI instead."
        return 0
    fi
    log_success "$name: ${total} MiB VRAM, compute capability $cc — installing the local model"

    # --- CUDA toolkit and a host compiler nvcc will accept ---
    # Ubuntu 26.04 ships nvidia-cuda-toolkit 12.4. nvcc 12.4 refuses gcc > 13
    # (crt/host_config.h) while the distro default is gcc 15, so pull
    # nvidia-cuda-toolkit-gcc, which depends on the matching g++-13.
    if ! command -v nvcc &>/dev/null || ! command -v g++-13 &>/dev/null; then
        log_info "Installing CUDA toolkit + g++-13 ..."
        sudo apt-get install -y nvidia-cuda-toolkit-gcc libcurl4-openssl-dev cmake git \
            || { log_error "CUDA toolkit install failed"; return 1; }
    fi
    local nvcc_ver arch
    nvcc_ver=$(nvcc --version | sed -n 's/.*release \([0-9.]*\).*/\1/p')
    arch=${cc/./}                       # 8.6 -> 86, 12.0 -> 120
    log_info "nvcc $nvcc_ver, host compiler $(g++-13 --version | head -1), target sm_$arch"
    # Blackwell (cc 12.x) needs CUDA >= 12.8, which Ubuntu's package is not.
    if (( arch >= 120 )) && [[ "$(printf '%s\n12.8\n' "$nvcc_ver" | sort -V | head -1)" != "12.8" ]]; then
        log_error "compute capability $cc needs CUDA >= 12.8, but this is $nvcc_ver."
        log_error "  Install cuda-toolkit from NVIDIA's apt repo, then ./setup.sh --rebuild-llama"
        return 1
    fi

    # --- llama.cpp with CUDA ---
    if [[ -x "$LLAMA_DIR/build/bin/llama-server" && "$REBUILD_LLAMA" != 1 ]]; then
        log_info "llama-server already built ($("$LLAMA_DIR/build/bin/llama-server" --version 2>&1 | head -1))"
        log_info "  use --rebuild-llama to rebuild"
    else
        if [[ -d "$LLAMA_DIR/.git" ]]; then
            log_info "Updating $LLAMA_DIR"
            git -C "$LLAMA_DIR" pull --ff-only || log_warning "git pull failed — building what is there"
        else
            log_info "Cloning llama.cpp"
            git clone --depth 1 https://github.com/ggml-org/llama.cpp "$LLAMA_DIR"
        fi
        # --- the turn router's /judge route (contrib/llama.cpp) ---
        # The patch is against a pinned upstream commit: the server code it touches churns,
        # so a fresh clone is moved to that commit before the patch is applied. Without the
        # route the assistant still works; the router just fails open.
        local llama_pin="9f0e5098a5d5d8adb8dd5c59036ae2a38ab07db9"
        local judge_patch="$(pwd)/contrib/llama.cpp/judge.patch"
        local judge_header="$(pwd)/contrib/llama.cpp/server-judge.h"
        if [[ -f "$judge_patch" ]]; then
            if cmp -s "$judge_header" "$LLAMA_DIR/tools/server/server-judge.h"; then
                log_info "llama.cpp already carries this /judge route"
            else
                # An older /judge build: drop it so the current patch goes onto a clean pin.
                if git -C "$LLAMA_DIR" grep -q 'judge_slots' -- common/common.h 2>/dev/null; then
                    log_info "Replacing the older /judge patch"
                    git -C "$LLAMA_DIR" checkout -q -- . \
                        && rm -f "$LLAMA_DIR/tools/server/server-judge.h"
                fi
                log_info "Pinning llama.cpp to ${llama_pin:0:7} and applying the /judge patch"
                git -C "$LLAMA_DIR" fetch --depth 1 origin "$llama_pin" \
                    && git -C "$LLAMA_DIR" checkout -q FETCH_HEAD \
                    || log_warning "could not pin llama.cpp; applying the patch to what is there"
                if git -C "$LLAMA_DIR" apply --check "$judge_patch" 2>/dev/null; then
                    git -C "$LLAMA_DIR" apply "$judge_patch"
                    cp contrib/llama.cpp/server-judge.h "$LLAMA_DIR/tools/server/server-judge.h"
                    log_success "/judge patch applied"
                else
                    log_warning "the /judge patch does not apply to this llama.cpp; the turn router will fail open"
                fi
            fi
        fi
        # LLAMA_USE_PREBUILT_UI=OFF: the pin is fetched shallow, so the build number is 1 and
        # the prebuilt web UI "b1" does not exist; the fallback "latest" UI then fails the
        # pinned tree's asset check and the whole build with it (Blade17, 2026-11-29). The
        # assistant only uses the API, so the server is built without the web UI.
        # CMAKE_CUDA_HOST_COMPILER is passed explicitly: without it CMake omits
        # -ccbin and nvcc picks whichever g++ the PATH shim finds first.
        cmake -S "$LLAMA_DIR" -B "$LLAMA_DIR/build" \
            -DCMAKE_BUILD_TYPE=Release \
            -DGGML_CUDA=ON -DGGML_NATIVE=ON \
            -DCMAKE_CUDA_ARCHITECTURES="$arch" \
            -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-13 \
            -DLLAMA_CURL=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
            -DLLAMA_USE_PREBUILT_UI=OFF \
            || { log_error "cmake configure failed"; return 1; }
        # -j8 rather than nproc: this class of laptop throttles to ~1.1 GHz at
        # 100 C with 16 jobs, and builds slower than with 8.
        log_info "Building llama-server (10-30 minutes) ..."
        cmake --build "$LLAMA_DIR/build" --config Release -j"${LLAMA_JOBS:-8}" --target llama-server \
            || { log_error "llama-server build failed"; return 1; }
        log_success "$("$LLAMA_DIR/build/bin/llama-server" --version 2>&1 | head -1)"
    fi

    # --- model weights ---
    local size avail
    size=$(stat -c %s "$MODEL_DIR/$MODEL_FILE" 2>/dev/null || echo 0)
    if (( size >= MODEL_MIN_BYTES )); then
        log_info "$MODEL_FILE already present ($((size / 1073741824)) GiB)"
    else
        avail=$(df --output=avail -B1 "$HOME" | tail -1)
        if (( avail < 16000000000 )); then
            log_error "Need ~15 GB free under $HOME, have $((avail / 1073741824)) GiB — skipping"
            return 1
        fi
        log_info "Downloading $MODEL_REPO/$MODEL_FILE (13.3 GiB, resumable) ..."
        # `hf` is huggingface_hub 1.x's CLI (huggingface-cli is gone). A
        # complete file is a no-op and a partial one resumes, so re-running
        # setup.sh after an interrupted download is the recovery path.
        if ! hf download "$MODEL_REPO" "$MODEL_FILE" --local-dir "$MODEL_DIR"; then
            log_error "Download failed — re-run ./setup.sh to resume"
            return 1
        fi
        size=$(stat -c %s "$MODEL_DIR/$MODEL_FILE" 2>/dev/null || echo 0)
        (( size >= MODEL_MIN_BYTES )) || { log_error "$MODEL_FILE is only $size bytes"; return 1; }
        log_success "Model downloaded"
    fi

    # --- unit + VRAM guard ---
    install -m 0755 contrib/qwen38-gpu-ok "$HOME/.local/bin/qwen38-gpu-ok"
    install -m 0644 contrib/qwen38.service "$UNIT_DIR/qwen38.service"
    systemctl --user daemon-reload
    systemctl --user enable qwen38.service &>/dev/null
    log_info "qwen38.service installed and enabled"

    install_sleep_units || log_warning "sleep/wake units not installed (sudo needed)"

    if systemctl --user is-active qwen38.service &>/dev/null; then
        log_info "qwen38.service already running"
    else
        log_info "Starting qwen38.service (model load: ~5 s warm, ~35 s cold)"
        systemctl --user start qwen38.service \
            || log_warning "start failed: journalctl --user -u qwen38 -n 40"
    fi
    return 0
}

if [[ "$NO_LLM" == 1 ]]; then
    log_info "--no-llm: skipping the local model (the backend resolves to claude)"
elif install_local_llm; then
    :
else
    log_warning "Local model install incomplete — the assistant uses claude until"
    log_warning "  ./setup.sh is run again"
fi

# ── Executables ──────────────────────────────────────────────────────────

log_info "Installing voice-assistant executable..."
cat > ~/.local/bin/voice-assistant << EXECEOF
#!/bin/bash
cd "$SCRIPT_DIR"
source .venv/bin/activate
exec python3 voice_assistant.py "\$@"
EXECEOF
chmod +x ~/.local/bin/voice-assistant

# A development machine may have some of these symlinked into the checkout already:
# `install` refuses to copy a file onto itself and, under set -e, ended the script here.
put() { [[ "$1" -ef "$2" ]] || install -m 0755 "$1" "$2"; }
put voice-llm ~/.local/bin/voice-llm
put voice-assistant-ctl ~/.local/bin/voice-assistant-ctl
put assistant ~/.local/bin/assistant
put contrib/hyprland/assistant-panel.py     ~/.local/bin/assistant-panel
put contrib/hyprland/assistant-panel-toggle ~/.local/bin/assistant-panel-toggle
put contrib/hyprland/assistant-menu         ~/.local/bin/assistant-menu
put contrib/jabra/jabra-buttons.py          ~/.local/bin/voice-assistant-jabra
# The lock screen's phrase for voice unlock (hyprlock.conf runs it in a label).
put contrib/voice-unlock/voice-unlock-phrase ~/.local/bin/voice-unlock-phrase

# ── Systemd Service ──────────────────────────────────────────────────────

log_info "Installing systemd user service..."
cp voice-assistant.service "$UNIT_DIR/"
systemctl --user daemon-reload
systemctl --user enable voice-assistant.service

# A Jabra's call buttons as the voice switch -- only with one plugged in by
# USB (bus 0003; the udev rule matches USB only), as the rule that lets the
# helper read its buttons needs sudo.
if grep -qsi '^HID_ID=0003:0*b0e:' /sys/class/hidraw/hidraw*/device/uevent; then
    log_info "Jabra found: its call buttons will switch voice mode"
    sudo install -m 0644 contrib/jabra/70-jabra-hidraw.rules /etc/udev/rules.d/ \
        && sudo udevadm control --reload && sudo udevadm trigger -s hidraw -c change \
        || log_warning "Jabra udev rule not installed (sudo needed)"
    cp contrib/jabra/voice-assistant-jabra.service "$UNIT_DIR/"
    systemctl --user daemon-reload
    systemctl --user enable voice-assistant-jabra.service
    systemctl --user restart voice-assistant-jabra.service
fi

# ── Summary ──────────────────────────────────────────────────────────────

log_success "🎉 Voice Assistant setup complete!"
echo
echo "Backend: $(cd "$SCRIPT_DIR" && ./voice-llm status 2>/dev/null | grep -E '^Resolved' || echo 'run: voice-llm status')"
echo
echo "Desktop ($DESKTOP_KIND):"
printf '   %s\n' "${DESKTOP_NOTES[@]}"
echo
echo "Start it:  systemctl --user start voice-assistant.service"
echo
echo "Verify:  ./test_installation.py"
echo "Backend: voice-llm status"
echo "Logs:    journalctl --user -u voice-assistant -f"
