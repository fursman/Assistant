"""Echo rejection (voice_assistant._text_similarity): the microphone hearing the
assistant's own reply must not become a turn, and the user answering in the
reply's own words must not be mistaken for an echo. The cases are real: the
2026-12-05 echo was the last 39 s of a one-minute reply.

    .venv/bin/python -m pytest tests
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import voice_assistant as va  # noqa: E402

REPLY = ("Round two is done. All of it ran in performance mode, and the numbers are noisy by about 2 "
         "tokens a second either way. **Threads:** 6 was best at 51 tokens a second. **Bigger cache, "
         "11.5 GB:** about 52 tokens a second, but it fills the card to 15.8 GB. That leaves no room for "
         "the judge slots or the vision encoder, so a cache around 10 GB is the realistic setting. So far "
         "the best setup is 6 threads, a CPU share of 0.7, and the decode head at draft depth one. Speed "
         "has gone from 20 tokens a second at the start to about 51. Then I'd write the service. Qwen 3.8 "
         "is still stopped in the meantime. Shall I carry on?")
HEARD = ("52 tokens a second, but it fills the card to 15.8 gigabytes. That leaves no room for the judge's "
         "knots or the vision encoder, so a cache around 10 gigabytes is the realistic setting. So far, the "
         "best setup is six threads. a CPU share of 0.7, and the Decode had it draft Depth 1. Speed has gone "
         "from 20 tokens a second, at the start to about 51. Then, I'd write the service. QN 3.8 is still "
         "stopped in the meantime. Shall I carry on?")


def test_the_tail_of_a_long_reply_is_an_echo():
    assert va._text_similarity(HEARD, REPLY) > 0.6


def test_a_whole_short_reply_is_an_echo():
    assert va._text_similarity("Switched to opus.", "Switched to opus.") > 0.6


def test_answers_in_the_replys_own_words_are_not():
    for said in ("yes carry on", "Yeah, absolutely. Go ahead and do the entire thing.",
                 "Shall I carry on? Yes please, carry on with the next round.",
                 "What's the realistic setting for the cache now that the judge is loaded?"):
        assert va._text_similarity(said, REPLY) < 0.6, said


def test_punctuation_and_markdown_do_not_hide_a_match():
    assert va._echo_words("**Threads:** 6, it's") == ["threads", "6", "it's"]
