"""Runs the real app, headless. Skipped only where Streamlit is not installed."""

import pytest

pytest.importorskip("streamlit")
pytest.importorskip("plotly")

from streamlit.testing.v1 import AppTest  # noqa: E402


VIEWS = [
    "Headcount",
    "What's in the way",
    "Cheapest plan",
    "Compare plans",
    "Where people leave",
    "The CFO's questions",
    "Board brief",
    "How it works",
]


def run_app(view=None):
    app = AppTest.from_file("../app.py", default_timeout=240).run()
    if view:
        app = app.selectbox(key="view").set_value(view).run()
    assert not app.exception, app.exception
    return app


def button(app, key):
    return next(b for b in app.button if b.key == key)


def test_app_opens_with_an_answer():
    app = run_app()
    assert app.title[0].value
    assert len(app.metric) >= 4


@pytest.mark.parametrize("key", ["preset_Hold steady", "preset_Grow", "preset_Cut costs"])
def test_every_preset_runs(key):
    app = button(run_app(), key).click().run()
    assert not app.exception, app.exception


@pytest.mark.parametrize("view", VIEWS)
def test_every_screen_opens(view):
    app = run_app(view)
    assert not app.exception, app.exception
    assert not app.error


def test_the_list_of_screens_is_complete():
    assert run_app().selectbox(key="view").options == VIEWS


def test_find_the_cheapest_plan_and_use_it():
    app = button(run_app("Cheapest plan"), "find_plan").click().run()
    assert not app.exception, app.exception
    assert app.success or app.warning
    recruiters = app.number_input(key="recruiters").value
    app = button(app, "use_plan").click().run()
    assert not app.exception, app.exception
    assert app.number_input(key="recruiters").value != recruiters


def test_extreme_settings_do_not_crash():
    app = run_app()
    app.number_input(key="recruiters").set_value(0)
    app.slider(key="attrition_pct").set_value(60)
    app.slider(key="notice_months").set_value(0)
    app.run()
    assert not app.exception, app.exception


def test_impossible_rates_get_a_message_not_a_crash():
    app = run_app()
    app.slider(key="attrition_pct").set_value(1)
    app.slider(key="first_year_pct").set_value(90)
    app.run()
    assert not app.exception, app.exception
    assert app.error


def test_live_ai_is_off_without_the_switch():
    app = run_app("The CFO's questions")
    assert not [b for b in app.button if b.key == "ask_cfo"]
    assert any("switched off" in c.value for c in app.caption)


def test_live_ai_appears_with_the_switch_and_shows_the_answer(monkeypatch):
    from src import cfo

    reply = {"answer": "Too many empty seats.", "unsupported": ["999"], "model": "x"}
    monkeypatch.setattr(cfo, "ask_live", lambda *a, **k: reply)
    app = AppTest.from_file("../app.py", default_timeout=240)
    app.secrets["AI_ENABLED"] = "true"
    app.secrets["ANTHROPIC_API_KEY"] = "sk-test"
    app = app.run().selectbox(key="view").set_value("The CFO's questions").run()
    app = app.text_input(key="cfo_question").set_value("Is this wise?").run()
    app = button(app, "ask_cfo").click().run()
    assert not app.exception, app.exception
    assert any("Too many empty seats" in m.value for m in app.markdown)
    assert any("999" in w.value for w in app.warning)


def test_no_named_people_and_no_borrowed_science():
    for view in ("Where people leave", "How it works"):
        app = run_app(view)
        words = " ".join(x.value for x in [*app.markdown, *app.caption])
        words += " ".join(d.value.to_string() for d in app.dataframe)
        assert "EMP_" not in words
        assert "Cox" not in words and "Weibull" not in words
