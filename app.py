"""Workforce Scenario Engine: can this hiring plan actually happen? Screens only, no maths here."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import cfo
from src.attrition_model import CalibrationError
from src.brief import board_brief
from src.constants import (
    DEFAULT_SEED,
    GITHUB_REPO_URL,
    LEVELS,
    MAX_UPLOAD_MB,
    MIN_GROUP_SIZE,
    REQUIRED_COLS,
)
from src.data_generator import generate_demo_data
from src.futures import Uncertainty, bands, draw_worlds, run_futures
from src.people_risk import average_months_empty, by_group, retention_case
from src.plan import DEFAULT_PRESET, PRESETS, Plan, World, preset_for
from src.plan_search import Goal, find_cheapest, what_matters_most, whats_blocking
from src.simulator import CUT_BASES, Roster
from src.summary import one_line_why, summarise, verdict
from src.validation import CsvValidationError, validate_csv

BLUE, AMBER, GREY = "#1f6fb5", "#c2410c", "#94a3b8"
ANYONE = "Everyone"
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
state = st.session_state

st.set_page_config(page_title="Workforce Scenario Engine", page_icon="📈", layout="wide")


# ---------- Work that is worth remembering between clicks ----------


@st.cache_data(show_spinner=False)
def demo_roster() -> pd.DataFrame:
    return generate_demo_data(500, DEFAULT_SEED)


def futures_for(people: int) -> int:
    return 300 if people <= 2_000 else 120 if people <= 8_000 else 60


@st.cache_data(show_spinner="Playing out the year…", max_entries=24)
def cached_runs(frame, plan, world, unsure, seed, n):
    return run_futures(Roster.from_frame(frame), plan, draw_worlds(world, n, seed, unsure))


@st.cache_data(show_spinner="Taking away one obstacle at a time…", max_entries=12)
def cached_blockers(frame, plan, world, unsure, goal, seed, n):
    worlds = draw_worlds(world, n, seed, unsure)
    return whats_blocking(Roster.from_frame(frame), plan, world, worlds, goal)


@st.cache_data(show_spinner="Testing each input…", max_entries=12)
def cached_tornado(frame, plan, world, unsure, goal, seed, n):
    return what_matters_most(Roster.from_frame(frame), plan, world, unsure, goal, seed, n)


@st.cache_resource
def daily_limit() -> cfo.DailyLimit:
    return cfo.DailyLimit()


# ---------- Settings ----------


def load_preset(name: str, people: int) -> None:
    plan, target = preset_for(name, people)
    state.update(
        growth_hires=plan.growth_hires_per_month,
        recruiters=plan.recruiters,
        approval_months=plan.backfill_approval_months,
        promotion_pct=int(round(plan.promotion_rate * 100)),
        cut_count=plan.cut_count,
        target=target,
        preset=name,
    )


def use_found_plan() -> None:
    plan = state.found["result"].plan
    state.update(
        growth_hires=plan.growth_hires_per_month,
        recruiters=plan.recruiters,
        approval_months=plan.backfill_approval_months,
        preset="Cheapest plan found",
    )


with st.sidebar:
    st.header("Your people")
    upload = st.file_uploader(
        f"Upload a CSV (up to {MAX_UPLOAD_MB} MB)",
        type=["csv"],
        help="Needs: " + ", ".join(REQUIRED_COLS) + ". Every other column is ignored and dropped.",
    )
    st.download_button(
        "Get a sample CSV",
        demo_roster().head(25).drop(columns="employee_id").to_csv(index=False),
        "sample_roster.csv",
        "text/csv",
        key="sample_csv",
    )

sample, upload_problem, frame = True, None, demo_roster()
if upload is not None:
    try:
        frame, sample = validate_csv(upload), False
    except CsvValidationError as exc:
        upload_problem = str(exc)
people = len(frame)
roster_id = "sample" if sample else f"{upload.name}-{people}"
if state.get("roster_id") != roster_id:
    # New people, so size the plan and target to them.
    load_preset(DEFAULT_PRESET, people)
    state.pipeline = int(round(people * 0.04))
    state.roster_id = roster_id
    state.pop("found", None)

with st.sidebar:
    st.header("Start from")
    for name in PRESETS:
        st.button(
            name, key=f"preset_{name}", width="stretch", on_click=load_preset, args=(name, people)
        )

    st.header("The goal")
    target = st.number_input("Headcount you need", 1, 100_000, step=5, key="target")
    by_month = st.slider("By month", 1, 12, 12, key="by_month")
    confidence = st.slider("How sure you want to be (%)", 50, 95, 80, 5, key="confidence_pct")

    st.header("What you decide")
    growth = st.number_input("New seats a month", 0, 5_000, step=1, key="growth_hires")
    recruiters = st.number_input("Recruiters", 0, 2_000, step=1, key="recruiters")
    approval = st.slider("Months to approve a replacement", 0, 6, key="approval_months")
    with st.expander("Levels to hire, promotions and cuts"):
        mix = {
            level: st.slider(f"{level} share of new seats", 0, 100, share, 5, key=f"mix_{level}")
            for level, share in zip(LEVELS, [40, 30, 20, 10, 0, 0])
        }
        promotion_pct = st.slider(
            "Promoted each round (% of those ready)", 0, 30, key="promotion_pct"
        )
        cut_count = st.number_input("People to cut", 0, 50_000, step=5, key="cut_count")
        cut_basis = st.selectbox("Cut who?", CUT_BASES, key="cut_basis")
        cut_months = st.slider("Spread cuts over (months)", 1, 6, 1, key="cut_months")
        severance = st.slider("Severance (months of pay)", 0, 12, 3, key="severance")

    st.header("What is true of your company")
    attrition_pct = st.slider(
        "Yearly attrition (%)", 0, 80, 18, key="attrition_pct",
        help="People who resigned in the last 12 months ÷ average headcount.",
    )
    first_year_pct = st.slider(
        "New joiners who leave within a year (%)", 0, 90, 25, key="first_year_pct"
    )
    offers = st.slider("Offers per recruiter a month", 0.5, 10.0, 3.0, 0.5, key="offers")
    accept_pct = st.slider("Offers accepted (%)", 10, 100, 75, 5, key="accept_pct")
    notice = st.slider("Notice period (months)", 0, 4, 2, key="notice_months")
    dropout_pct = st.slider("Accept, then never join (%)", 0, 60, 20, 5, key="dropout_pct")
    pipeline = st.number_input(
        "Offers already accepted, not joined yet", 0, 10_000, step=1, key="pipeline"
    )
    with st.expander("Money and other assumptions"):
        inflation = st.slider("Pay rise a year (%)", 0, 20, 6, key="inflation")
        hire_cost = st.number_input("Cost per hire (₹ lakh)", 0.0, 50.0, 2.0, 0.5, key="hire_cost")
        recruiter_cost = st.number_input(
            "Cost of a recruiter (₹ lakh a year)", 0.0, 100.0, 12.0, 1.0, key="recruiter_cost"
        )
        seat_value = st.slider(
            "Worth of a seat (× its pay)", 1.0, 4.0, 1.5, 0.1, key="seat_value",
            help="An assumption. At 1.0, an empty seat costs nothing overall.",
        )
        uplift = st.slider("Extra resignations after cuts (%)", 0, 100, 25, 5, key="uplift")
        groups = st.checkbox("Let risk differ between groups", True, key="groups")
        contagion = st.checkbox("Let a bad month in a team trigger more exits", key="contagion")
        spread = st.slider(
            "How far attrition could move from your figure", 0.0, 0.6, 0.39, 0.01, key="spread",
            help="0.39 is what four Indian IT firms showed from 2021 to 2026. "
            "In the calm years since 2024 it was nearer 0.07.",
        )
        seed = st.number_input("Seed (same seed, same answer)", 0, 1_000_000, DEFAULT_SEED, key="seed")

plan = Plan(
    growth_hires_per_month=int(growth),
    recruiters=int(recruiters),
    backfill_approval_months=int(approval),
    hire_mix=mix,
    promotion_rate=promotion_pct / 100,
    cut_count=int(cut_count),
    cut_basis=cut_basis,
    cut_spread_months=int(cut_months),
    severance_months=float(severance),
)
world = World(
    annual_attrition=attrition_pct / 100,
    first_year_attrition=first_year_pct / 100,
    use_group_differences=groups,
    offers_per_recruiter=float(offers),
    offer_accept_rate=accept_pct / 100,
    notice_months=int(notice),
    offer_dropout_rate=dropout_pct / 100,
    joiners_in_pipeline=int(pipeline),
    salary_inflation_pct=float(inflation),
    cost_per_hire_lakhs=float(hire_cost),
    recruiter_cost_lakhs=float(recruiter_cost),
    seat_value_multiple=float(seat_value),
    survivor_uplift=uplift / 100,
    contagion=contagion,
)
unsure = Uncertainty(attrition_spread=float(spread))
goal = Goal(int(target), int(by_month), confidence / 100)
n_futures = futures_for(people)
seed = int(seed)


# ---------- The answer ----------

st.caption("Workforce Scenario Engine" + (" · sample company, no real people" if sample else ""))
st.title("Can this hiring plan actually happen?")
if upload_problem:
    st.error(f"That file was not used. {upload_problem} Showing the sample company instead.")
if not sample:
    st.info("Your file is used only in this session and is not saved. Please don't upload names or IDs.")

try:
    runs = cached_runs(frame, plan, world, unsure, seed, n_futures)
except (CalibrationError, ValueError) as exc:
    st.error(f"These settings can't all be true. {exc}")
    st.stop()

roster = Roster.from_frame(frame)
s = summarise(roster, plan, world, goal, runs)
st.subheader(verdict(s))
st.write(one_line_why(s))

cards = st.columns(4)
cards[0].metric("Chance of reaching it", f"{s['chance']:.0%}")
cards[1].metric(
    f"Typical headcount, month {s['by_month']}",
    f"{s['headcount_typical']:,.0f}",
    f"{s['headcount_typical'] - s['target']:+,.0f} against target",
)
cards[2].metric("People cost, 12 months", f"₹{s['cost_cr']:,.0f} Cr")
cards[3].metric(
    "Net loss from empty seats",
    f"₹{s['net_lost_cr']:,.1f} Cr",
    help="Output lost while seats are empty, less the pay saved. Depends on what a seat is worth.",
)

view = st.selectbox("Look at", VIEWS, key="view")


def tidy(fig, height=380):
    fig.update_layout(
        height=height,
        margin={"l": 10, "r": 10, "t": 30, "b": 10},
        legend={"orientation": "h", "y": 1.12, "x": 0},
        hovermode="x unified",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    fig.update_xaxes(showgrid=False)
    return fig


def chart(fig, key):
    st.plotly_chart(fig, width="stretch", key=key, config={"displayModeBar": False})


def headcount_chart(b):
    fig = go.Figure()
    fig.add_scatter(x=b["month"], y=b["high"], mode="lines", line={"width": 0},
                    showlegend=False, name="High", hovertemplate="High %{y:,.0f}<extra></extra>")
    fig.add_scatter(x=b["month"], y=b["low"], mode="lines", line={"width": 0}, fill="tonexty",
                    fillcolor="rgba(31,111,181,0.16)", name="8 futures in 10",
                    hovertemplate="Low %{y:,.0f}<extra></extra>")
    fig.add_scatter(x=b["month"], y=b["mid"], mode="lines", line={"color": BLUE, "width": 2},
                    name="Typical", hovertemplate="Typical %{y:,.0f}<extra></extra>")
    fig.add_scatter(x=[goal.by_month], y=[goal.headcount], mode="markers+text",
                    marker={"color": AMBER, "size": 12, "symbol": "diamond"}, name="Target",
                    text=[f"Target {goal.headcount:,}"], textposition="top left",
                    hovertemplate="Target %{y:,.0f}<extra></extra>")
    fig.update_xaxes(title="Month", dtick=1)
    fig.update_yaxes(title="People")
    return tidy(fig)


def blockers_table(t):
    return pd.DataFrame(
        {
            "If this changed": t["If this changed"],
            "People gained": t["extra_people"].map("{:+,.0f}".format),
            "Chance of target": t["chance"].map("{:.0%}".format),
            "Added cost (₹ Cr)": t["extra_cost_cr"].map("{:+,.1f}".format),
        }
    )


def compare_table():
    options = {"Your plan": plan}
    options.update({name: preset_for(name, people)[0] for name in PRESETS})
    rows = []
    for name, option in options.items():
        x = summarise(
            roster, option, world, goal, cached_runs(frame, option, world, unsure, seed, n_futures)
        )
        rows.append(
            {
                "Plan": name,
                "Chance of target": f"{x['chance']:.0%}",
                "Typical headcount": f"{x['headcount_typical']:,.0f}",
                "Bad case (1 in 10)": f"{x['headcount_low']:,.0f}",
                "People cost (₹ Cr)": f"{x['cost_cr']:,.0f}",
                "Average empty seats": f"{x['empty_seats_average']:,.0f}",
                "Resignations": f"{x['resignations']:,.0f}",
            }
        )
    return pd.DataFrame(rows)


def show(df):
    st.dataframe(df, hide_index=True, width="stretch")


if view == "Headcount":
    chart(headcount_chart(bands(runs["headcount"])), "headcount")
    st.caption(f"{s['futures']} possible years. The shaded band leaves out the best and worst 1 in 10.")
    st.markdown("**Where the empty seats are**")
    seats = go.Figure()
    for column, name, colour in [
        ("seats_awaiting_approval", "Waiting for approval", GREY),
        ("seats_open", "Waiting for a recruiter", AMBER),
        ("seats_in_notice", "Accepted, serving notice", BLUE),
    ]:
        seats.add_bar(x=list(range(1, 13)), y=runs[column].mean(axis=0), name=name,
                      marker={"color": colour, "line": {"color": "white", "width": 1}},
                      hovertemplate="%{y:.1f}")
    seats.update_layout(barmode="stack")
    seats.update_xaxes(title="Month", dtick=1)
    seats.update_yaxes(title="Seats, on average")
    chart(tidy(seats, 320), "seats")
    monthly = pd.DataFrame({k: v.mean(axis=0).round(3) for k, v in runs.items()})
    st.download_button("Download the monthly averages (CSV)", monthly.to_csv(index=False),
                       "monthly_averages.csv", "text/csv", key="monthly_csv")

elif view == "What's in the way":
    st.write("Each row takes away one obstacle, in the same futures, and leaves the rest alone.")
    show(blockers_table(cached_blockers(frame, plan, world, unsure, goal, seed, n_futures // 2)))
    st.markdown("**What you know least about**")
    st.write("Headcount at your target month if one input lands at the low or high end of its likely range.")
    tornado = cached_tornado(frame, plan, world, unsure, goal, seed, n_futures // 3).iloc[::-1]
    fig = go.Figure()
    for column, name, colour in [("at_low", "Input is low", BLUE), ("at_high", "Input is high", AMBER)]:
        fig.add_bar(y=tornado["input"], x=tornado[column], orientation="h", name=name,
                    marker={"color": colour}, hovertemplate="%{x:+.0f} people")
    fig.update_layout(barmode="overlay")
    fig = tidy(fig, 340)
    fig.update_layout(hovermode="closest")
    fig.update_xaxes(title="People, against your plan", zeroline=True, zerolinecolor="#475569")
    fig.update_yaxes(automargin=True)
    chart(fig, "tornado")

elif view == "Cheapest plan":
    st.write(
        "Searches new seats, recruiters and approval speed for the cheapest plan that reaches "
        f"**{goal.headcount:,} people by month {goal.by_month}** at least **{goal.confidence:.0%}** of the time. "
        "It does not touch attrition or pay rises, because you can't simply choose those."
    )
    question = repr((roster_id, plan.hire_mix, plan.promotion_rate, plan.cut_count, plan.cut_basis,
                     plan.cut_spread_months, plan.severance_months, world, unsure, goal, seed))
    if st.button("Find it", type="primary", key="find_plan"):
        bar = st.progress(0.0, "Trying plans. This takes up to a minute…")
        n = futures_for(people)
        result = find_cheapest(
            roster, plan, world, unsure, goal, seed,
            max_recruiters=max(30, 3 * plan.recruiters, people // 25),
            n_search=min(80, n), n_check=n, progress=lambda f: bar.progress(min(f, 1.0)),
        )
        bar.empty()
        state.found = {"question": question, "result": result}
    found = state.get("found")
    if found and found["question"] == question:
        r, p = found["result"], found["result"].plan
        plan_words = (
            f"**{p.growth_hires_per_month} new seats a month, {p.recruiters} recruiters, "
            f"{p.backfill_approval_months} month(s) to approve a replacement**"
        )
        if r.reached:
            st.success(f"{plan_words}. It worked in {r.chance:.0%} of fresh futures and costs about "
                       f"₹{r.cost_cr:,.0f} Cr for the year.")
        else:
            st.warning(f"No plan tried is that sure. The best was {plan_words}, which worked "
                       f"{r.chance:.0%} of the time. Look at what's in the way, or move the goal.")
        st.button("Use this plan", key="use_plan", on_click=use_found_plan)
        if len(r.runners_up):
            others = r.runners_up.copy()
            others["Chance of reaching target"] = others["Chance of reaching target"].map("{:.0%}".format)
            others["Cost for the year (Cr)"] = others["Cost for the year (Cr)"].map("₹{:,.1f}".format)
            with st.expander(f"Close alternatives ({r.tried} plans tried)"):
                show(others)

elif view == "Compare plans":
    st.write(f"All four face the same futures and the same goal: {goal.headcount:,} by month {goal.by_month}.")
    show(compare_table())

elif view == "Where people leave":
    by = st.radio("Group by", ["department", "level", "department and level"], horizontal=True, key="by")
    table, hidden = by_group(roster, world, by)
    table["Likely to leave in 12 months"] = table["Likely to leave in 12 months"].map("{:.1f}".format)
    table["Share"] = table["Share"].map("{:.0%}".format)
    table["Median pay (lakhs)"] = table["Median pay (lakhs)"].map("{:,.1f}".format)
    show(table)
    note = "Groups only, never named people. How risk splits between groups is an assumption."
    if hidden:
        note += f" {hidden} people are in groups smaller than {MIN_GROUP_SIZE} and are not shown."
    st.caption(note)
    st.markdown("**Is a retention spend worth it?**")
    c = st.columns(2)
    who = c[0].selectbox("Department", [ANYONE, *roster.dept_names], key="keep_department")
    band = c[1].selectbox("Level", [ANYONE, *LEVELS], key="keep_level")
    spend = c[0].number_input("Spend per person (₹ lakh)", 0.0, 100.0, 1.0, 0.25, key="keep_spend")
    prevented = c[1].slider("Exits you expect it to prevent (%)", 0, 80, 20, 5, key="keep_prevented")
    case = retention_case(
        roster, world, None if who == ANYONE else who, None if band == ANYONE else band,
        float(spend), prevented / 100, average_months_empty(runs),
    )
    if case is None:
        st.info(f"Fewer than {MIN_GROUP_SIZE} people are in that group, so no answer is shown.")
    else:
        worth = "pays for itself" if case["net_cr"] >= 0 else "does not pay for itself"
        need = case["break_even_reduction"]
        st.write(
            f"Spending ₹{case['spend_cr']:.2f} Cr on {case['people']} people {worth}: it saves about "
            f"₹{case['saved_cr']:.2f} Cr. "
            + (f"It would need to prevent **{need:.0%}** of exits to break even."
               if need <= 1 else "Even preventing every exit would not cover the cost.")
        )

elif view == "The CFO's questions":
    st.write("The hardest fair questions about this plan, built from your numbers.")
    for q in cfo.scripted_questions(s):
        st.markdown(f"**{q['question']}**  \n{q['because']}")
    keys = {p: cfo.read_setting(st.secrets, d["key"]) for p, d in cfo.PROVIDERS.items()}
    ready = [p for p, key in keys.items() if key]
    if cfo.is_on(cfo.read_setting(st.secrets, "AI_ENABLED")) and ready:
        st.divider()
        st.markdown("**Ask the CFO your own question**")
        provider = st.radio("Answered by", ready, horizontal=True, key="provider")
        asked = st.text_input("Your question", max_chars=cfo.MAX_QUESTION_CHARS, key="cfo_question")
        st.caption("Only the totals on this page and your question are sent. No rows, no names.")
        if st.button("Ask", key="ask_cfo"):
            if state.get("asked", 0) >= cfo.MAX_PER_SESSION:
                st.warning("That's the limit for one visit.")
            elif not asked.strip():
                st.warning("Type a question first.")
            elif not daily_limit().take():
                st.warning("The daily limit is used up. It resets tomorrow.")
            else:
                state.asked = state.get("asked", 0) + 1
                try:
                    with st.spinner("Thinking…"):
                        reply = cfo.ask_live(
                            asked, cfo.facts(s), provider, keys[provider],
                            cfo.read_setting(st.secrets, cfo.PROVIDERS[provider]["model_key"]) or None,
                        )
                    st.markdown(reply["answer"])
                    if reply["unsupported"]:
                        st.warning("Check these numbers. The engine did not supply them: "
                                   + ", ".join(reply["unsupported"]))
                except cfo.CFOError as exc:
                    st.error(str(exc))
    else:
        st.caption("Live answers from Claude or Kimi are built in but switched off on this copy.")

elif view == "Board brief":
    st.write("One page you can open on any device, print, or save as a PDF from your browser.")
    t = blockers_table(cached_blockers(frame, plan, world, unsure, goal, seed, n_futures // 2))
    page = board_brief(s, bands(runs["headcount"]), t.head(4), compare_table(), sample)
    st.download_button("Download the brief", page, "workforce_plan_brief.html", "text/html",
                       type="primary", key="brief")
    st.markdown(f"**{verdict(s)}**  \n{one_line_why(s)}")
    show(t.head(4))

else:
    here = Path(__file__).parent / "docs"
    st.markdown((here / "METHOD.md").read_text(encoding="utf-8"))
    with st.expander("What was tested against real companies"):
        st.markdown((here / "BACKTEST.md").read_text(encoding="utf-8").replace("](../", f"]({GITHUB_REPO_URL}/blob/main/"))

st.divider()
st.caption(f"A planning aid, not a prediction about any person. [Code and method]({GITHUB_REPO_URL}).")
