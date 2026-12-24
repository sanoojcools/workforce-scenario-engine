# Workforce Scenario Engine

**Can this hiring plan actually happen?** You say how many people you need and by when. The engine plays out the next 12 months hundreds of times and tells you how often your plan gets there, what is in the way, and the cheapest plan that would.

Built by Sanuj Krishnan, an HR leader with 16+ years in the field.

[![CI](https://github.com/sanoojcools/workforce-scenario-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/sanoojcools/workforce-scenario-engine/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)

**[Open the live demo](https://sanoojcools-workforce-scenario-engine-app-2lrssf.streamlit.app)**. It uses a made-up company of 500. If it is asleep, press the wake button and give it a minute.

## Why

Most headcount plans are a number in a spreadsheet. They assume approved seats become people. In practice a seat waits for approval, waits for a recruiter, waits out a notice period, and sometimes the person who accepted never turns up. Meanwhile others resign.

This engine follows every seat through those steps.

## What it answers

| Question | Where |
|---|---|
| Will we reach the number, and how sure are we? | Headcount |
| What is stopping us: recruiters, notice, dropouts, attrition, approvals? | What's in the way |
| What is the cheapest plan that works? | Cheapest plan |
| How do the options compare in the same futures? | Compare plans |
| Which groups are likely to lose people, and is a retention spend worth it? | Where people leave |
| What will the CFO ask me? | The CFO's questions |
| What do I take to the board? | Board brief (one page) |

## Try it in a minute

1. Open the demo. Read the sentence at the top.
2. In the side panel, set recruiters to 2. Watch the chance fall.
3. Choose **What's in the way**. Recruiters should now be at the top.
4. Choose **Cheapest plan** and press **Find it**.

## How far to trust it

- **Tested on real numbers, for one input.** Using last year's attrition to plan next year missed by 4.4 points on average at Infosys, TCS, HCLTech and Wipro. The engine's 80% range held the real figure 13 times out of 17. It missed the 2022 boom and the 2024 slowdown. [Full result](docs/BACKTEST.md).
- **Not tested on real numbers:** the headcount, cost and plan results. The best test is your own history.
- **Assumptions are labelled.** Notice, dropouts, recruiter output and the worth of a seat are starting values to replace. [Method and assumptions](docs/METHOD.md).
- **Groups only.** It never names a person or scores an individual, and never reads gender or age.

## Your own data

Upload a CSV with these columns. Anything else in the file is dropped.

| Column | Values |
|---|---|
| `level` | L3, L4, L5, L6, L7, L8 |
| `department` | any text |
| `tenure_months` | number |
| `performance_rating` | LE (Low), ME (Meets), EE (Exceeds), GE (Greatly Exceeds) |
| `salary_lakhs` | yearly pay in ₹ lakh |
| `promotion_readiness` | Not Ready, Ready Now, Ready 1-2Y, Ready 2+Y |

Please leave out names and IDs. See [SECURITY.md](SECURITY.md).

## Run it yourself

```bash
pip install -r requirements.txt
streamlit run app.py
```

Checks: `pip install -r requirements-dev.txt`, then `python -m pytest -q`.

## Live AI answers (optional, off by default)

The CFO's questions are built from your results and need no AI. If you also want Claude or Kimi to answer typed questions, add this to your Streamlit secrets:

```toml
AI_ENABLED = "true"
ANTHROPIC_API_KEY = "..."   # and/or
KIMI_API_KEY = "..."
```

Every visitor's question is billed to your key. The app allows 8 a visit and 100 a day, and the daily count restarts if the app restarts. Set a spending limit with the provider as well. The AI never calculates: it is given the totals, told to use only those, and any number it invents is flagged.

## The code

```
app.py                  screens
src/simulator.py        one possible year, seat by seat
src/futures.py          many possible years
src/plan_search.py      cheapest plan, obstacles, tornado
src/attrition_model.py  risk pinned to the rate you enter
src/people_risk.py      group risk and retention spend
src/cfo.py              sceptical CFO
src/brief.py            board brief
src/backtest.py         test on published company figures
```

MIT licence.
