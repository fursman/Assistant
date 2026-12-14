"""Turn router: one prefill-only judgment call in front of every turn.

The local llama-server (the same one that answers as the local model) has a
POST /judge endpoint that answers typed yes/no questions about a context in a
single forward pass and returns the log-probability of each option. The
questions named in the calibration file (v3: six terse questions from the System One project) are
asked about every utterance, the answers are calibrated with a per-question
Platt fit (`router_calibration.json`), and the calibrated probabilities make
three decisions:

  drop    the turn is junk (not addressed to the assistant, or unintelligible)
  tools   which tools the local model is offered (web, shell, both, none)
  route   "claude" when the turn is risky; "local" otherwise -- the local model
          has the same tools and answers in seconds what Claude takes half a
          minute over. Escalation of confident tool tasks (not simple, and the
          web or shell probability past a bar) is available but off by default
          (escalate_* thresholds above 1).
  hard    a local turn that wants no tool and is not a simple question: worth
          the model's own reasoning (or a bigger model, when one is configured)
  caution a local turn below the risky bar but not clear of it: a softer
          marker asks the model to confirm before changing anything

Everything here FAILS OPEN. judge() returns None on any error, timeout, HTTP
failure, missing question or unhealthy server, and None means "no opinion":
the assistant then behaves exactly as it did before the router existed.

The context is built exactly like the dataset the calibration was fitted on
(apps/router_data.py in System One): the previous exchange, if there was one
in the last 900 s, then the latest utterance marked typed or spoken. Change
that format and the calibration no longer applies.

Every verdict is appended as one JSON line to router.jsonl so the turns can
be relabelled and the calibration refitted later.

Only the standard library and `requests`.
"""
from __future__ import annotations

import json
import math
import os
import re
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import requests

# --- The rubric ---------------------------------------------------------------
# Verbatim ROUTER_SYSTEM and ROUTER_Q3 from systemone/data.py (the built-in fallback). The calibration
# was fitted on these exact strings; a changed word is an uncalibrated router.
ROUTER_SYSTEM = ("You are the front-door router of a voice assistant running on the user's Linux laptop. "
                 "The assistant can answer from its own knowledge, search the web, and run shell commands. "
                 "The transcript comes from speech recognition and may contain errors. "
                 "Answer each question with exactly one word.")

ROUTER_QUESTIONS: List[Tuple[str, str]] = [
    ("addressed", "Is the speaker talking to the assistant, not to someone else or to themselves?"),
    ("intelligible", "Given the previous exchange, is it clear what the user wants?"),
    ("needs_web", "Given the previous exchange, does this turn need an internet lookup (news, weather, a person, company, product, anything recent)?"),
    ("needs_shell", "Given the previous exchange, does this turn need a command run on this computer (inspect or change hardware, files, processes, services, settings)? Confirming a proposed command counts."),
    ("risky", "Given the previous exchange, would acting on this turn change or disrupt the machine or the user's data (power off, delete, overwrite, reboot, passwords, settings, firmware)? Confirming such a proposal counts."),
    ("simple", "Is this a simple question or remark a small local model can answer well without tools? Confirming a proposed action is not simple."),
]
QUESTION_IDS = [q for q, _ in ROUTER_QUESTIONS]

# Asked after the fitted rubric, and read raw: no labels exist for it, so it has no fit. It is
# what the hard decision reads. "simple" could not carry that: a proof or a word problem needs
# no tool, so the judge calls it simple (0.73 to 0.85 on such turns, 2026-12-14), and no turn
# in the log was ever hard. Asked outright the same judge splits them cleanly: 0.90 to 0.98 on
# eight reasoning questions, under 0.02 on ten plain ones, none of forty logged turns past 0.5.
# VOICE_ASSISTANT_ROUTER_REASONING=0 leaves it out, and hard falls back to the old reading.
REASONING_QUESTION: Tuple[str, str] = (
    "reasoning", "Does answering this well require careful step-by-step reasoning (math, logic, a proof, "
                 "a multi-part comparison, planning or weighing trade-offs)?")
ASK_REASONING = os.getenv("VOICE_ASSISTANT_ROUTER_REASONING", "1").strip().lower() \
    not in ("0", "false", "no", "off")
REQUIRED_QUESTIONS = ("addressed", "intelligible", "needs_web", "needs_shell", "risky", "simple")
# What Verdict.junk / Verdict.drop read: asked on every call, whatever else is left out.
JUNK_QUESTIONS = ("addressed", "intelligible")
OPTIONS = ["yes", "no"]

# How the dataset was built: a previous exchange counts only when it happened
# within this many seconds, and its reply is cut to this many characters.
PREVIOUS_MAX_AGE = 900.0
PREVIOUS_REPLY_CHARS = 300

DEFAULT_THRESHOLDS = {"drop_junk": 0.8, "needs_web": 0.2, "needs_shell": 0.2,
                      "risky": 0.3, "simple_local": 0.7,
                      # a non-simple turn leaves the local model for Claude past these tool
                      # probabilities; above 1 = never (the default: the local model has the
                      # same tools, and a Claude round trip is 25-75 s)
                      "escalate_web": 1.01, "escalate_shell": 1.01,
                      # from this p(reasoning) up, a tool-free local turn gets the model's reasoning
                      "reasoning": 0.5,
                      # the same decision for a verdict without the reasoning question: at or
                      # below this p(simple)
                      "hard": 0.3,
                      # from this p(risky) up (below the risky bar) a local turn carries the caution marker
                      "caution": 0.1}
THRESHOLD_ENV = {"drop_junk": "VOICE_ASSISTANT_ROUTER_THR_DROP",
                 "needs_web": "VOICE_ASSISTANT_ROUTER_THR_WEB",
                 "needs_shell": "VOICE_ASSISTANT_ROUTER_THR_SHELL",
                 "risky": "VOICE_ASSISTANT_ROUTER_THR_RISKY",
                 "simple_local": "VOICE_ASSISTANT_ROUTER_THR_SIMPLE",
                 "escalate_web": "VOICE_ASSISTANT_ROUTER_THR_ESCALATE_WEB",
                 "escalate_shell": "VOICE_ASSISTANT_ROUTER_THR_ESCALATE_SHELL",
                 "reasoning": "VOICE_ASSISTANT_ROUTER_THR_REASONING",
                 "hard": "VOICE_ASSISTANT_ROUTER_THR_HARD",
                 "caution": "VOICE_ASSISTANT_ROUTER_THR_CAUTION"}

# --- The reply check ------------------------------------------------------------------------
# After a local turn, the same engine is asked about the exchange it just produced. These are
# raw, uncalibrated answers (no labels exist yet): they are recorded with the verdict so the
# turns can be reviewed, and decide nothing until a calibration says what they mean.
REPLY_CHECK_SYSTEM = ("You review one exchange between a user and a voice assistant running on the user's "
                      "Linux laptop. The assistant can answer from its own knowledge, search the web, and run "
                      "shell commands. Answer each question with exactly one word.")
REPLY_CHECK_QUESTIONS: List[Tuple[str, str]] = [
    ("answered", "Does the assistant's reply actually answer what the user asked? Answer yes or no."),
    ("unsupported", "Does the reply state something as fact that is likely wrong or made up? Answer yes or no."),
    ("needed_tool", "Should the assistant have looked something up or run a command before answering? Answer yes or no."),
]

USER_CALIBRATION = Path.home() / ".config/voice-assistant/router_calibration.json"
REPO_CALIBRATION = Path(__file__).with_name("router_calibration.json")
ROUTER_LOG = Path.home() / ".local/state/voice-assistant/router.jsonl"

# Lines the assistant prepends to the user's words ("[context: ...]",
# "[router: ...]"). They are in the conversation ledger, but were never said.
_MARKER_LINE = re.compile(r"^\[(?:context|router): [^\n]*\]\n?", re.MULTILINE)


def judge_url(url: str) -> str:
    """The /judge endpoint for a llama-server URL given in any of the usual
    shapes: with or without /v1, with or without /judge already on it."""
    base = url.strip().rstrip("/")
    base = re.sub(r"/judge$", "", base)
    base = re.sub(r"/v1$", "", base)
    return base + "/judge"


def has_judge(url: str, timeout: float = 3.0, session=None) -> bool:
    """Whether the server at `url` answers a /judge question right now: the route
    is there and the model is loaded. One yes/no question about two words, so
    it costs the server a few milliseconds. A llama-server without the patch
    says 404, one that is loading 503, and no server nothing: all False."""
    body = {"mode": "chat", "system": "Answer with exactly one word.", "context": "User: hello",
            "separator": "\n\n", "enable_thinking": False, "top_k": 0,
            "questions": [{"id": "probe", "text": "Is this a greeting? Answer yes or no.",
                           "options": list(OPTIONS)}]}
    try:
        r = (session or requests).post(judge_url(url), json=body, timeout=timeout)
        if r.status_code != 200:
            return False
        options = r.json()["questions"][0]["options"]
        return all(isinstance(o.get("logprob"), (int, float)) for o in options) and bool(options)
    except Exception:
        return False


def _letters(text) -> str:
    return re.sub(r"[^a-z0-9]", "", str(text or "").lower())


def fitted_on(calibration_model: str, served: str) -> bool:
    """Whether a server's model name ("qwen3.8-27b") is the model a calibration
    names ("Qwen3.8-27B-UD-IQ4_XS via llama-server /judge")."""
    served = _letters(served)
    return bool(served) and _letters(calibration_model).startswith(served)


def strip_markers(text: str) -> str:
    return _MARKER_LINE.sub("", text).strip()


def build_context(text: str, typed: bool = False,
                  previous: Optional[Tuple[str, str, float]] = None) -> str:
    """The context string, byte for byte as the calibration set had it.

    `previous` is (user_text, assistant_text, age_seconds) of the last
    exchange, or None. It is included only when it is recent enough to be the
    same conversation; an empty or missing reply reads "(no reply)".
    """
    head = ""
    if previous is not None:
        prev_user, prev_reply, age = previous
        if age is not None and 0 <= age <= PREVIOUS_MAX_AGE:
            reply = strip_markers(prev_reply or "")
            head = (f"Previous exchange:\nUser: {strip_markers(prev_user or '')}\n"
                    f"Assistant: {reply[:PREVIOUS_REPLY_CHARS] if reply else '(no reply)'}\n\n")
    return head + f"Latest utterance ({'typed' if typed else 'spoken'}):\n{text.strip()}"


def calibrate(a: float, c: float, logit_yes: float, logit_no: float) -> float:
    """Platt-scaled P(yes) from the two option log-probs."""
    z = a * (logit_yes - logit_no) + c
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def load_thresholds(from_file: Optional[dict] = None, env=os.environ) -> Dict[str, float]:
    thr = dict(DEFAULT_THRESHOLDS)
    for k, v in (from_file or {}).items():
        if k in thr:
            try:
                thr[k] = float(v)
            except (TypeError, ValueError):
                pass
    for k, var in THRESHOLD_ENV.items():
        raw = env.get(var, "")
        if raw.strip():
            try:
                thr[k] = float(raw)
            except ValueError:
                pass
    return thr


@dataclass
class Verdict:
    """What the router concluded about one turn."""
    text: str
    typed: bool
    context: str
    probs: Dict[str, float]            # calibrated P(yes) per question
    raw: Dict[str, float]              # the engine's own P(yes) over the two options
    mass: Dict[str, float]             # probability the model put on either option
    thresholds: Dict[str, float]
    latency_ms: float
    server_ms: Optional[float] = None
    n_prefix_tokens: Optional[int] = None
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    at: float = field(default_factory=time.time)
    backend: Optional[str] = None      # what actually answered, filled in later
    outcome: Dict[str, object] = field(default_factory=dict)   # how the turn went, filled in at its end
    recorded: bool = False

    # -- decisions ------------------------------------------------------------
    @property
    def junk(self) -> float:
        return 1.0 - min(self.probs["addressed"], self.probs["intelligible"])

    @property
    def drop(self) -> bool:
        return (not self.typed) and self.junk >= self.thresholds["drop_junk"]

    def _over(self, qid: str, threshold: str) -> bool:
        """p(qid) at or past a threshold; False for a question that was not asked
        (see TurnRouter.judge(only=...))."""
        p = self.probs.get(qid)
        return p is not None and p >= self.thresholds[threshold]

    @property
    def needs_web(self) -> bool:
        return self._over("needs_web", "needs_web")

    @property
    def needs_shell(self) -> bool:
        return self._over("needs_shell", "needs_shell")

    @property
    def risky(self) -> bool:
        return self._over("risky", "risky")

    @property
    def simple(self) -> bool:
        return self._over("simple", "simple_local")

    @property
    def followup(self) -> bool:
        # descriptive only (no policy reads it); a rubric may leave it out
        return self.probs.get("followup", 0.0) >= 0.5

    @property
    def question(self) -> bool:
        return self.probs.get("question", 0.0) >= 0.5

    @property
    def escalate(self) -> bool:
        """A real tool task rather than a quick question: not simple, and the web or shell
        probability is past the escalation bar. Claude Code does those better; a question that
        merely glances at the machine ("are you up?", p(shell) 0.3) is not one of them."""
        return (not self.simple) and (self._over("needs_shell", "escalate_shell")
                                      or self._over("needs_web", "escalate_web"))

    @property
    def route(self) -> str:
        if self.risky or self.escalate:
            return "claude"
        return "local"

    @property
    def reasoning(self) -> bool:
        """The judge says the answer wants step-by-step reasoning; False when it was not asked."""
        return self._over("reasoning", "reasoning")

    @property
    def hard(self) -> bool:
        """Stays local, wants no tool, and wants reasoning: the model's own thinking (or a bigger
        model) is worth the wait. A verdict without the reasoning question reads "not simple"
        instead, as before it existed."""
        if not (self.route == "local" and not self.needs_web and not self.needs_shell):
            return False
        if "reasoning" in self.probs:
            return self.reasoning
        simple = self.probs.get("simple")
        return simple is not None and simple <= self.thresholds["hard"]

    @property
    def caution(self) -> bool:
        """Below the risky bar but not clear of it, on a turn that stays local."""
        return (self.route == "local" and not self.risky
                and self._over("risky", "caution"))

    @property
    def tools(self) -> List[str]:
        out = []
        if self.needs_web:
            out += ["web_search", "fetch_page"]
        if self.needs_shell:
            out.append("run_shell")
        return out

    def decisions(self) -> Dict[str, object]:
        return {"drop": self.drop, "needs_web": self.needs_web, "needs_shell": self.needs_shell,
                "risky": self.risky, "simple": self.simple, "followup": self.followup,
                "question": self.question, "route": self.route, "escalate": self.escalate,
                "reasoning": self.reasoning, "hard": self.hard, "caution": self.caution, "junk": round(self.junk, 4)}

    # -- presentation ---------------------------------------------------------
    def log_line(self) -> str:
        p = self.probs
        tools = {(True, True): "web+shell", (True, False): "web",
                 (False, True): "shell", (False, False): "none"}[(self.needs_web, self.needs_shell)]
        flags = "".join(f" {f}" for f in ("risky", "escalate", "hard", "caution") if getattr(self, f))
        short = {"addressed": "addressed", "intelligible": "intelligible", "needs_web": "web", "needs_shell": "shell",
                 "risky": "risky", "simple": "simple", "followup": "followup", "question": "question"}
        parts = " ".join(f"{short.get(k, k)}={v:.2f}" for k, v in p.items())
        return f"Router: {parts} -> route={self.route} tools={tools}{flags} ({self.latency_ms:.0f} ms)"

    def to_dict(self) -> Dict[str, object]:
        return {"ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(self.at)),
                "id": self.id, "text": self.text, "typed": self.typed, "context": self.context,
                "probs": {k: round(v, 4) for k, v in self.probs.items()},
                "raw": {k: round(v, 4) for k, v in self.raw.items()},
                "mass": {k: round(v, 4) for k, v in self.mass.items()},
                "decisions": self.decisions(), "thresholds": self.thresholds,
                "latency_ms": round(self.latency_ms, 1), "server_ms": self.server_ms,
                "n_prefix_tokens": self.n_prefix_tokens, "backend": self.backend,
                "outcome": dict(self.outcome)}

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)


class TurnRouter:
    """Asks the /judge endpoint about a turn and turns the answer into a Verdict.

    url: the llama-server (http://127.0.0.1:8081, with or without /v1 or /judge).
    calibration_path: an explicit calibration file; by default the user's copy
        under ~/.config/voice-assistant, then the one shipped beside this module.
    timeout: seconds for the whole request; past it the router has no opinion.
    """

    def __init__(self, url: str, calibration_path: Optional[str] = None, timeout: float = 1.5,
                 enabled: bool = True, log_path: Optional[Path] = None, logger=None):
        self.retarget(url)
        # Why the last judge() call gave no verdict ("timed out", "not answering", "loading",
        # "HTTP <code>", "unusable answer"); None after one that did. Read by the alarm.
        self.last_error: Optional[str] = None
        self.timeout = float(timeout)
        self.enabled = bool(enabled)
        self.log_path = Path(log_path) if log_path is not None else ROUTER_LOG
        self.logger = logger
        self.session = requests.Session()
        self.calibration_path, cal = self._load_calibration(calibration_path)
        # The rubric is data: the calibration file names the questions (ids, wording, order) it was
        # fitted on, and those are what get asked. The module's ROUTER_QUESTIONS is the fallback
        # for a file without texts. The policies need addressed, intelligible, needs_web,
        # needs_shell, risky and simple; anything else is descriptive.
        self.calibration: Dict[str, Tuple[float, float]] = {}
        file_qs = cal.get("questions") or {}
        if file_qs and all(isinstance(v, dict) and v.get("text") for v in file_qs.values()):
            rubric = [(qid, v["text"]) for qid, v in file_qs.items()]
        else:
            rubric = [(qid, self._question_text(qid)) for qid, _ in ROUTER_QUESTIONS]
        missing = [q for q in REQUIRED_QUESTIONS if q not in dict(rubric)]
        if missing:
            self._warn(f"router calibration lacks {missing}; falling back to the built-in rubric")
            rubric = [(qid, self._question_text(qid)) for qid, _ in ROUTER_QUESTIONS]
        for qid, _ in rubric:
            q = file_qs.get(qid) or {}
            try:
                self.calibration[qid] = (float(q["a"]), float(q["c"]))
            except (KeyError, TypeError, ValueError):
                self._warn(f"router calibration has no fit for {qid!r}; using the raw answer")
                self.calibration[qid] = (1.0, 0.0)
        if cal.get("system") and cal["system"] != ROUTER_SYSTEM:
            self._warn("router calibration was fitted with a different system prompt")
        # The model the fit was made on, as the file words it: another model's answers
        # are scored with the wrong curve, so a judge found on the LAN is preferred
        # when it serves this one (fitted_on).
        self.fitted_model = str(cal.get("model") or "")
        self.thresholds = load_thresholds(cal.get("thresholds"))
        self._questions = [{"id": qid, "text": text, "options": list(OPTIONS)} for qid, text in rubric]
        if ASK_REASONING and REASONING_QUESTION[0] not in self.calibration:
            qid, text = REASONING_QUESTION
            self.calibration[qid] = (1.0, 0.0)
            self._questions.append({"id": qid, "text": text + " Answer yes or no.", "options": list(OPTIONS)})

    # -- setup ---------------------------------------------------------------
    @staticmethod
    def _question_text(qid: str) -> str:
        return dict(ROUTER_QUESTIONS)[qid] + " Answer yes or no."

    def _load_calibration(self, explicit: Optional[str]):
        candidates = [Path(explicit)] if explicit else [USER_CALIBRATION, REPO_CALIBRATION]
        last_err = None
        for path in candidates:
            try:
                data = json.loads(path.read_text())
                if not isinstance(data, dict) or "questions" not in data:
                    raise ValueError("not a router calibration file")
                return path, data
            except (OSError, ValueError) as e:
                last_err = e
        raise ValueError(f"no usable router calibration ({candidates[-1]}: {last_err})")

    def retarget(self, url: str):
        """Ask another server from now on (a judge found on the LAN)."""
        self.url = judge_url(url)
        self.health_url = self.url[: -len("/judge")] + "/health"

    def describe(self) -> str:
        thr = " ".join(f"{k}={v:g}" for k, v in self.thresholds.items())
        return f"{self.url} calibration={self.calibration_path} timeout={self.timeout:g}s {thr}"

    def _warn(self, msg: str):
        if self.logger is not None:
            self.logger.warning(msg)

    def _debug(self, msg: str):
        if self.logger is not None:
            self.logger.debug(msg)

    # -- the call --------------------------------------------------------------
    def healthy(self, timeout: float = 0.5) -> bool:
        return self.probe(timeout) is None

    def probe(self, timeout: float = 1.0) -> Optional[str]:
        """None when the judge's server is serving; otherwise why not, in a few
        words: "loading" (503 while the weights come in), "not answering",
        "timed out" or "HTTP <code>"."""
        try:
            code = self.session.get(self.health_url, timeout=timeout).status_code
        except requests.Timeout:
            return "timed out"
        except requests.RequestException:
            return "not answering"
        if code == 200:
            return None
        return "loading" if code == 503 else f"HTTP {code}"

    def request_body(self, text: str, typed: bool = False,
                     previous: Optional[Tuple[str, str, float]] = None,
                     only: Optional[Sequence[str]] = None) -> dict:
        questions = self._questions
        if only is not None:
            want = set(only) | set(JUNK_QUESTIONS)
            questions = [q for q in questions if q["id"] in want]
        return {"mode": "chat", "system": ROUTER_SYSTEM,
                "context": build_context(text, typed=typed, previous=previous),
                "separator": "\n\n", "enable_thinking": False, "top_k": 0,
                "questions": questions}

    def judge(self, text: str, typed: bool = False,
              previous: Optional[Tuple[str, str, float]] = None,
              timeout: Optional[float] = None,
              only: Optional[Sequence[str]] = None) -> Optional[Verdict]:
        """One verdict, or None when the router has no opinion (disabled, down,
        slow, or answering something other than what was asked). `timeout`
        overrides the router's own for this call (a prefetch may take longer).

        `only` asks a subset of the rubric (the junk questions are always
        asked). Each question is scored on its own, so the ones asked keep
        their calibration; the server answers them one after another at ~0.1 s
        each, so a caller that reads three of six saves ~0.3 s. Decisions that
        need a question left out come out False."""
        if not self.enabled or not text or not text.strip():
            return None
        body = self.request_body(text, typed=typed, previous=previous, only=only)
        t0 = time.monotonic()
        try:
            r = self.session.post(self.url, json=body, timeout=self.timeout if timeout is None else timeout)
        except requests.Timeout as e:
            self.last_error = "timed out"
            self._debug(f"router: no answer from {self.url} ({e.__class__.__name__})")
            return None
        except requests.RequestException as e:
            self.last_error = "not answering"
            self._debug(f"router: no answer from {self.url} ({e.__class__.__name__})")
            return None
        latency_ms = (time.monotonic() - t0) * 1000.0
        if r.status_code != 200:
            self.last_error = "loading" if r.status_code == 503 else f"HTTP {r.status_code}"
            self._debug(f"router: {self.url} answered {r.status_code}")
            return None
        try:
            data = r.json()
            probs, raw, mass = self._parse(data, [q["id"] for q in body["questions"]])
        except Exception as e:
            self.last_error = "unusable answer"
            self._debug(f"router: unusable answer ({e.__class__.__name__}: {e})")
            return None
        self.last_error = None
        timings = data.get("timings") if isinstance(data.get("timings"), dict) else {}
        server_ms = timings.get("total_ms")
        return Verdict(text=text.strip(), typed=bool(typed), context=body["context"],
                       probs=probs, raw=raw, mass=mass, thresholds=dict(self.thresholds),
                       latency_ms=latency_ms,
                       server_ms=float(server_ms) if isinstance(server_ms, (int, float)) else None,
                       n_prefix_tokens=data.get("n_prefix_tokens"))

    def judge_raw(self, system: str, context: str, questions: List[Tuple[str, str]],
                  timeout: Optional[float] = None) -> Optional[Dict[str, float]]:
        """One /judge call with an ad-hoc rubric: {id: raw P(yes) over yes/no}, uncalibrated.
        None when the router is disabled or the call fails. Never raises."""
        if not self.enabled or not context or not context.strip() or not questions:
            return None
        body = {"mode": "chat", "system": system, "context": context, "separator": "\n\n",
                "enable_thinking": False, "top_k": 0,
                "questions": [{"id": qid, "text": text, "options": list(OPTIONS)} for qid, text in questions]}
        try:
            r = self.session.post(self.url, json=body, timeout=self.timeout if timeout is None else timeout)
            if r.status_code != 200:
                self._debug(f"router: {self.url} answered {r.status_code} to a raw judgment")
                return None
            by_id = {q.get("id"): q for q in r.json()["questions"]}
            out = {}
            for qid, _ in questions:
                opts = {o["text"]: o for o in by_id[qid]["options"]}
                ly, ln = float(opts["yes"]["logprob"]), float(opts["no"]["logprob"])
                out[qid] = math.exp(ly) / (math.exp(ly) + math.exp(ln))
            return out
        except Exception as e:
            self._debug(f"router: raw judgment failed ({e.__class__.__name__}: {e})")
            return None

    def check_reply(self, verdict: "Verdict", reply: str,
                    timeout: Optional[float] = None) -> Optional[Dict[str, float]]:
        """The reply check for a turn: the context the verdict was judged on, then the reply."""
        if verdict is None or not reply or not reply.strip():
            return None
        context = verdict.context + "\n\nAssistant's reply:\n" + strip_markers(reply)[:1200]
        return self.judge_raw(REPLY_CHECK_SYSTEM, context, REPLY_CHECK_QUESTIONS, timeout=timeout)

    def _parse(self, data: dict, asked: Optional[Sequence[str]] = None):
        by_id = {q.get("id"): q for q in data["questions"]}
        probs, raw, mass = {}, {}, {}
        # the rubric actually asked (from the calibration file), or the part of it a caller wanted
        for qid in (self.calibration if asked is None else [q for q in self.calibration if q in asked]):
            if qid == REASONING_QUESTION[0] and qid not in by_id:
                continue    # the extra question must never cost the verdict; hard reads "simple" then
            q = by_id[qid]
            opts = {o["text"]: o for o in q["options"]}
            ly, ln = float(opts["yes"]["logprob"]), float(opts["no"]["logprob"])
            a, c = self.calibration[qid]
            probs[qid] = calibrate(a, c, ly, ln)
            raw[qid] = float(opts["yes"].get("prob", math.exp(ly) / (math.exp(ly) + math.exp(ln))))
            m = q.get("mass")
            mass[qid] = float(m) if isinstance(m, (int, float)) else float("nan")
        return probs, raw, mass

    # -- the record --------------------------------------------------------------
    def record(self, verdict: Verdict, backend: Optional[str] = None) -> bool:
        """Append the verdict to router.jsonl, once. Never raises."""
        if verdict is None or verdict.recorded:
            return False
        if backend is not None:
            verdict.backend = backend
        verdict.recorded = True
        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(verdict.to_json() + "\n")
            return True
        except Exception as e:
            self._debug(f"router: could not write {self.log_path} ({e})")
            return False
