"""Which plan reaches the target, how likely is it, and what is in the way?

Only things leadership can decide are searched: growth seats, recruiters, approval speed.
Attrition and pay inflation are never treated as choices.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from src.futures import Uncertainty, chance_of_reaching, draw_worlds, run_futures
from src.plan import Plan, World
from src.simulator import Roster


@dataclass(frozen=True)
class Goal:
    headcount: int
    by_month: int
    confidence: float = 0.80


@dataclass
class Found:
    plan: Plan
    chance: float
    cost_cr: float
    reached: bool
    tried: int
    runners_up: pd.DataFrame


def score(roster, plan, worlds, goal) -> tuple[float, float, float]:
    """(chance of reaching the goal, average yearly cost, typical headcount at the goal month)."""
    runs = run_futures(roster, plan, worlds)
    chance = chance_of_reaching(runs["headcount"], goal.headcount, goal.by_month)
    typical = float(np.median(runs["headcount"][:, goal.by_month - 1]))
    return chance, float(runs["total_cost_cr"].sum(axis=1).mean()), typical


def growth_options(roster: Roster, goal: Goal, current: Plan, steps: int = 6) -> list[int]:
    gap = max(0, goal.headcount - roster.n)
    top = int(np.ceil(2.5 * gap / goal.by_month)) + 4
    options = {int(round(x)) for x in np.linspace(0, top, steps)}
    options.add(int(current.growth_hires_per_month))
    return sorted(options)


def find_cheapest(
    roster: Roster,
    current: Plan,
    world: World,
    unsure: Uncertainty,
    goal: Goal,
    seed: int = 0,
    max_recruiters: int = 30,
    n_search: int = 80,
    n_check: int = 400,
    progress=None,
) -> Found:
    """Search on one set of futures, confirm on a second, report the score from a third.

    Reporting the score that won the search would flatter the winner, so it is never done.
    """
    search = draw_worlds(world, n_search, seed + 1, unsure)
    check = draw_worlds(world, n_check, seed + 2, unsure)
    final = draw_worlds(world, n_check, seed + 3, unsure)
    tried: dict[tuple, tuple] = {}

    def attempt(growth, approval, recruiters):
        key = (int(growth), int(approval), int(recruiters))
        if key not in tried:
            plan = replace(
                current,
                growth_hires_per_month=key[0],
                backfill_approval_months=key[1],
                recruiters=key[2],
            )
            tried[key] = (*score(roster, plan, search, goal), plan)
        return tried[key]

    def fewest_recruiters(growth, approval):
        if attempt(growth, approval, max_recruiters)[0] < goal.confidence:
            return None
        low, high = 0, max_recruiters
        while low < high:
            middle = (low + high) // 2
            if attempt(growth, approval, middle)[0] >= goal.confidence:
                high = middle
            else:
                low = middle + 1
        for extra in (1, 2, 4):
            if low + extra <= max_recruiters:
                attempt(growth, approval, low + extra)
        return low

    approvals = sorted({0, int(current.backfill_approval_months)})
    options = growth_options(roster, goal, current)
    jobs = [(g, a) for a in approvals for g in options]
    works = []
    for i, (growth, approval) in enumerate(jobs):
        if fewest_recruiters(growth, approval) is not None:
            works.append(growth)
        if progress:
            progress((i + 1) / (len(jobs) + 4))
    if works:
        # Look between the smallest growth number that works and the one below it.
        first = min(works)
        below = max([g for g in options if g < first], default=first)
        for growth in {(below + first) // 2, (below + 2 * first) // 3} - set(options):
            for approval in approvals:
                fewest_recruiters(growth, approval)

    passing = sorted((v for v in tried.values() if v[0] >= goal.confidence), key=lambda v: v[1])
    chosen = None
    checked = []
    # Ask for a little more than the goal here, so luck in this set does not decide it.
    bar = min(1.0, goal.confidence + 0.02)
    for _, _, _, plan in passing[:24]:
        chance, cost, _ = score(roster, plan, check, goal)
        checked.append((plan, chance, cost))
        if chosen is None and chance >= bar:
            chosen = plan
        if chosen is not None and len(checked) >= 5:
            break
    if progress:
        progress(1.0)

    reached = chosen is not None
    if chosen is None:
        chosen = max(tried.values(), key=lambda v: (v[0], v[2], -v[1]))[3]
    chance, cost, _ = score(roster, chosen, final, goal)
    others = pd.DataFrame(
        [
            {
                "Growth hires / month": p.growth_hires_per_month,
                "Recruiters": p.recruiters,
                "Approval delay (months)": p.backfill_approval_months,
                "Chance of reaching target": c,
                "Cost for the year (Cr)": k,
            }
            for p, c, k in checked
        ]
    )
    return Found(chosen, chance, cost, reached, len(tried), others)


def whats_blocking(roster, plan, world, worlds, goal) -> pd.DataFrame:
    """Take away one obstacle at a time, in the same futures, and see what it was costing."""
    first = world.first_year_attrition

    def each(**changes):
        return [(w.with_(**changes), s) for w, s in worlds]

    def scaled(factor):
        out = []
        for w, s in worlds:
            f = w.first_year_attrition
            new_first = None if f is None else 1.0 - (1.0 - f) ** factor
            out.append(
                (w.with_(annual_attrition=w.annual_attrition * factor, first_year_attrition=new_first), s)
            )
        return out

    cases = [
        ("Recruiters: twice as many", replace(plan, recruiters=max(1, plan.recruiters * 2)), worlds),
        ("Growth hires: twice as many seats", replace(plan, growth_hires_per_month=plan.growth_hires_per_month * 2), worlds),
        ("Approval: same month", replace(plan, backfill_approval_months=0), worlds),
        ("Notice: people join at once", plan, each(notice_months=0)),
        ("Dropouts: everyone who accepts joins", plan, each(offer_dropout_rate=0.0)),
        ("Attrition: a quarter lower", plan, scaled(0.75)),
    ]
    if first is not None:
        cases.append(
            (
                "First-year exits: a quarter prevented",
                replace(plan, first_year_attrition_reduction=0.25),
                worlds,
            )
        )
    base_chance, base_cost, base_typical = score(roster, plan, worlds, goal)
    rows = []
    for name, new_plan, new_worlds in cases:
        chance, cost, typical = score(roster, new_plan, new_worlds, goal)
        rows.append(
            {
                "If this changed": name,
                "extra_people": typical - base_typical,
                "chance": chance,
                "chance_gain": chance - base_chance,
                "extra_cost_cr": cost - base_cost,
            }
        )
    return pd.DataFrame(rows).sort_values("extra_people", ascending=False, ignore_index=True)


def what_matters_most(roster, plan, world, unsure, goal, seed=0, n=120) -> pd.DataFrame:
    """Tornado: move one uncertain input across its likely range (10th to 90th percentile)."""
    z = 1.2816
    quiet = draw_worlds(world, n, seed + 5, Uncertainty(0, 0, 0, 0))

    def typical(**changes):
        runs = run_futures(roster, plan, [(w.with_(**changes), s) for w, s in quiet])
        return float(np.mean(runs["headcount"][:, goal.by_month - 1]))

    def attrition(sign):
        factor = float(np.exp(sign * z * unsure.attrition_spread))
        first = world.first_year_attrition
        return {
            "annual_attrition": world.annual_attrition * factor,
            "first_year_attrition": None if first is None else 1.0 - (1.0 - first) ** factor,
        }

    def shifted(name, sd):
        value = getattr(world, name)
        return [{name: float(np.clip(value + s * z * sd, 0, 0.99))} for s in (-1, 1)]

    output = world.offers_per_recruiter
    ranges = {
        "Attrition": [attrition(-1), attrition(1)],
        "Offers per recruiter": [
            {"offers_per_recruiter": output * float(np.exp(s * z * unsure.recruiter_output_spread))}
            for s in (-1, 1)
        ],
        "Offer acceptance": shifted("offer_accept_rate", unsure.accept_rate_sd),
        "Dropout after accepting": shifted("offer_dropout_rate", unsure.dropout_rate_sd),
        "Notice period (one month either way)": [
            {"notice_months": max(0, world.notice_months - 1)},
            {"notice_months": world.notice_months + 1},
        ],
    }
    base = typical()
    rows = []
    for name, (low, high) in ranges.items():
        rows.append(
            {
                "input": name,
                "at_low": typical(**low) - base,
                "at_high": typical(**high) - base,
            }
        )
    out = pd.DataFrame(rows)
    out["swing"] = (out["at_high"] - out["at_low"]).abs()
    return out.sort_values("swing", ascending=False, ignore_index=True)
