"""The headline numbers, worked out once and reused by the screen, the brief and the CFO."""

from __future__ import annotations

import numpy as np

from src.futures import chance_of_reaching
from src.plan import Plan, World
from src.simulator import Roster, accepted_offers_per_month


def summarise(roster: Roster, plan: Plan, world: World, goal, runs: dict) -> dict:
    end = runs["headcount"][:, goal.by_month - 1]
    low, typical, high = np.percentile(end, [10, 50, 90])
    totals = {k: float(v.sum(axis=1).mean()) for k, v in runs.items() if k != "month"}
    accepted = accepted_offers_per_month(
        plan.recruiters, world.offers_per_recruiter, world.offer_accept_rate
    )
    cost = np.percentile(runs["total_cost_cr"].sum(axis=1), [10, 50, 90])
    return {
        "start_headcount": roster.n,
        "target": int(goal.headcount),
        "by_month": int(goal.by_month),
        "confidence": float(goal.confidence),
        "chance": chance_of_reaching(runs["headcount"], goal.headcount, goal.by_month),
        "headcount_low": float(low),
        "headcount_typical": float(typical),
        "headcount_high": float(high),
        "productive_typical": float(np.median(runs["effective_headcount"][:, goal.by_month - 1])),
        "growth_hires_per_month": plan.growth_hires_per_month,
        "recruiters": plan.recruiters,
        "approval_months": plan.backfill_approval_months,
        "notice_months": world.notice_months,
        "cut_count": plan.cut_count,
        "annual_attrition": world.annual_attrition,
        "resignations": totals["resignations"],
        "joiners": totals["joiners"],
        "dropouts": totals["dropouts"],
        "accepted_per_month": accepted,
        "joiners_per_month_possible": accepted * (1.0 - world.offer_dropout_rate),
        "seats_per_month_needed": plan.growth_hires_per_month + totals["resignations"] / 12.0,
        "empty_seats_average": float(runs["empty_seats"].mean()),
        "empty_seats_end": float(runs["empty_seats"][:, -1].mean()),
        "cost_cr": float(cost[1]),
        "cost_low_cr": float(cost[0]),
        "cost_high_cr": float(cost[2]),
        "value_lost_cr": totals["value_lost_cr"],
        "pay_saved_cr": totals["pay_saved_cr"],
        "net_lost_cr": totals["value_lost_cr"] - totals["pay_saved_cr"],
        "severance_cr": totals["severance_cr"],
        "seat_value_multiple": world.seat_value_multiple,
        "survivor_uplift": world.survivor_uplift,
        "futures": int(len(end)),
    }


def verdict(s: dict) -> str:
    chance = f"{s['chance']:.0%}"
    goal = f"{s['target']:,} people by month {s['by_month']}"
    if s["chance"] >= s["confidence"]:
        return f"This plan reaches {goal} in {chance} of the futures tested."
    if s["chance"] >= 0.5:
        return f"This plan is more likely than not to reach {goal}, but only {chance} of the time."
    return f"This plan probably misses {goal}. It gets there in {chance} of the futures tested."


def one_line_why(s: dict) -> str:
    possible, needed = s["joiners_per_month_possible"], s["seats_per_month_needed"]
    if possible < needed:
        return (
            f"The team can bring in about {possible:.1f} people a month. "
            f"The plan needs about {needed:.1f}. The recruiting team is the limit."
        )
    return (
        f"The team can bring in about {possible:.1f} people a month against about {needed:.1f} "
        f"needed. Recruiting has room, so timing and resignations decide the result."
    )
