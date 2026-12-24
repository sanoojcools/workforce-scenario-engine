import io
import urllib.error
from datetime import date

import pytest

from src.brief import board_brief
from src.cfo import (
    MAX_QUESTION_CHARS,
    CFOError,
    DailyLimit,
    ask_live,
    facts,
    is_on,
    numbers_not_in_facts,
    read_setting,
    scripted_questions,
)
from src.futures import Uncertainty, bands, draw_worlds, run_futures
from src.plan import PRESETS, World
from src.plan_search import Goal
from src.summary import summarise
from tests.helpers import ROSTER

GOAL = Goal(560, 12, 0.8)
RUNS = run_futures(ROSTER, PRESETS["Cut costs"], draw_worlds(World(), 60, 1, Uncertainty()))
S = summarise(ROSTER, PRESETS["Cut costs"], World(), GOAL, RUNS)


def claude_says(text):
    return lambda url, headers, body: {"content": [{"type": "thinking"}, {"type": "text", "text": text}]}


def test_scripted_questions_work_without_a_key():
    questions = scripted_questions(S)
    assert 2 <= len(questions) <= 5
    assert any("cuts" in q["question"] for q in questions)


def test_only_totals_are_sent():
    seen = {}

    def spy(url, headers, body):
        seen.update(url=url, headers=headers, body=body)
        return {"choices": [{"message": {"content": "Fine."}}]}

    ask_live("Is this affordable?" + "x" * 5000, facts(S), "Kimi", "sk-test", post=spy)
    sent = str(seen["body"])
    assert "EMP_" not in sent and "Engineering" not in sent
    assert "sk-test" not in sent
    assert len(seen["body"]["messages"][1]["content"]) < MAX_QUESTION_CHARS + 2500
    assert "temperature" not in seen["body"]


def test_invented_numbers_are_flagged():
    given = {"Target headcount": "560", "People cost for the year, crore": "152.3"}
    assert numbers_not_in_facts("You want 560 people for 152.3 crore.", given) == []
    assert numbers_not_in_facts("Attrition will be 37% and cost 1,900 crore.", given) == ["37", "1900"]
    out = ask_live("Why?", given, "Claude", "k", post=claude_says("It saves 999 crore."))
    assert out["unsupported"] == ["999"]


@pytest.mark.parametrize("code,words", [(401, "refused"), (404, "model name"), (429, "limit")])
def test_errors_are_plain_and_never_show_the_key(code, words):
    def fail(url, headers, body):
        raise urllib.error.HTTPError(url, code, "secret-key-123", {}, io.BytesIO(b""))

    with pytest.raises(CFOError) as error:
        ask_live("Why?", facts(S), "Claude", "secret-key-123", post=fail)
    assert words in str(error.value)
    assert "secret-key-123" not in str(error.value)


def test_strange_or_empty_replies_are_handled():
    with pytest.raises(CFOError):
        ask_live("Why?", facts(S), "Claude", "k", post=lambda *a: {"oops": 1})
    with pytest.raises(CFOError):
        ask_live("Why?", facts(S), "Claude", "k", post=claude_says("  "))
    with pytest.raises(CFOError):
        ask_live(" ", facts(S), "Claude", "k", post=claude_says("x"))


def test_daily_limit_stops_and_resets():
    limit = DailyLimit(2)
    day = date(2026, 12, 24)
    assert [limit.take(day) for _ in range(3)] == [True, True, False]
    assert limit.take(date(2026, 12, 25))


def test_settings_are_found_in_both_places_and_default_to_off():
    assert read_setting({"KIMI_API_KEY": "a"}, "KIMI_API_KEY") == "a"
    assert read_setting({"secrets": {"KIMI_API_KEY": "b"}}, "KIMI_API_KEY") == "b"
    assert not is_on(read_setting({}, "AI_ENABLED"))
    assert is_on(True) and is_on("true") and not is_on("false")


def test_brief_is_self_contained_and_escaped():
    import pandas as pd

    nasty = pd.DataFrame({"If this changed": ["<script>alert(1)</script>"]})
    html = board_brief(S, bands(RUNS["headcount"]), blockers=nasty)
    assert "<script" not in html
    assert "http" not in html
    assert "made-up company" in html
    assert "nan" not in html.lower()
