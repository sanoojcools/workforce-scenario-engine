"""One possible year, month by month.

Every seat is tracked: filled, waiting for approval, open, or accepted and serving notice.
That is why slow approvals, few recruiters, long notice and dropouts all show up as empty seats.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.attrition_model import (
    calibrate,
    group_ratio,
    level_medians,
    monthly_probability,
    yearly_hazard,
)
from src.constants import (
    CONTAGION_RATIO,
    CONTAGION_SHARE,
    FALLBACK_SALARY_LAKHS,
    LAKHS_PER_CRORE,
    LEVELS,
    PERFORMANCE_RATINGS,
    PROMOTION_READINESS,
    RAMP_MONTHS_BY_LEVEL,
    SIMULATION_MONTHS,
)
from src.plan import Plan, World

FALLBACK_PAY = np.array([FALLBACK_SALARY_LAKHS[lv] for lv in LEVELS])
RAMP = np.array([RAMP_MONTHS_BY_LEVEL[lv] for lv in LEVELS])
LONG_SERVING = 999

COLUMNS = [
    "month",
    "headcount",
    "effective_headcount",
    "resignations",
    "cuts",
    "growth_seats_opened",
    "offers_accepted",
    "dropouts",
    "joiners",
    "promotions",
    "seats_awaiting_approval",
    "seats_open",
    "seats_in_notice",
    "empty_seats",
    "payroll_cr",
    "hiring_cr",
    "recruiters_cr",
    "severance_cr",
    "total_cost_cr",
    "value_lost_cr",
    "pay_saved_cr",
]


@dataclass(frozen=True)
class Roster:
    """A workforce as arrays, so a year runs in milliseconds."""

    level: np.ndarray
    dept: np.ndarray
    dept_names: tuple
    tenure: np.ndarray
    perf: np.ndarray
    ready: np.ndarray
    salary: np.ndarray
    medians: np.ndarray

    @property
    def n(self) -> int:
        return int(self.level.size)

    @classmethod
    def from_frame(cls, df: pd.DataFrame) -> "Roster":
        def codes(column, names):
            lookup = {name: i for i, name in enumerate(names)}
            values = df[column].map(lookup)
            if values.isna().any():
                bad = sorted(set(df.loc[values.isna(), column].astype(str)))[:3]
                raise ValueError(f"Unknown {column}: {', '.join(bad)}")
            return values.to_numpy(dtype=np.int64)

        names = tuple(sorted(df["department"].astype(str).unique()))
        level = codes("level", LEVELS)
        salary = df["salary_lakhs"].to_numpy(dtype=float)
        return cls(
            level=level,
            dept=codes("department", names),
            dept_names=names,
            tenure=df["tenure_months"].to_numpy(dtype=float),
            perf=codes("performance_rating", PERFORMANCE_RATINGS),
            ready=codes("promotion_readiness", PROMOTION_READINESS),
            salary=salary,
            medians=level_medians(level, salary, FALLBACK_PAY),
        )

    def ratio(self, use_groups: bool = True) -> np.ndarray:
        return group_ratio(
            self.level, self.tenure, self.perf, self.ready, self.salary, self.medians, use_groups
        )


def accepted_offers_per_month(recruiters, offers_per_recruiter, offer_accept_rate) -> float:
    """Offers accepted a month. Zero recruiters means zero, never unlimited."""
    return max(0.0, float(recruiters) * float(offers_per_recruiter) * float(offer_accept_rate))


def _mix(plan: Plan) -> np.ndarray:
    weights = np.array([max(0.0, float(plan.hire_mix.get(lv, 0))) for lv in LEVELS])
    if weights.sum() == 0:
        raise ValueError("The hiring mix adds up to zero. Give at least one level a share.")
    return weights / weights.sum()


def _choose_cuts(basis, people, count, rng) -> np.ndarray:
    n = people["level"].size
    count = min(int(count), n)
    if basis == "newest first":
        return np.argsort(people["tenure"], kind="stable")[:count]
    if basis == "highest paid first":
        return np.argsort(-people["salary"], kind="stable")[:count]
    if basis == "lowest rated first":
        return np.argsort(people["perf"], kind="stable")[:count]
    if basis == "random":
        return rng.choice(n, size=count, replace=False)
    raise ValueError(f"Unknown basis for cuts: {basis}")


CUT_BASES = ["random", "newest first", "highest paid first", "lowest rated first"]


def simulate(
    roster: Roster, plan: Plan, world: World, seed: int = 0, months: int = SIMULATION_MONTHS
) -> dict:
    """Run one year and return {column: array over months}."""
    streams = [np.random.default_rng([int(seed), k]) for k in range(6)]
    rng_quit, rng_seat, rng_join, rng_promo, rng_drop, rng_cut = streams

    first_scale, other_scale = calibrate(
        roster.tenure,
        roster.ratio(world.use_group_differences),
        world.annual_attrition,
        world.first_year_attrition,
    )
    people = {
        "level": roster.level.copy(),
        "dept": roster.dept.copy(),
        "tenure": roster.tenure.copy(),
        "perf": roster.perf.copy(),
        "ready": roster.ready.copy(),
        "salary": roster.salary.copy(),
        "served": np.full(roster.n, LONG_SERVING, dtype=float),
    }
    n_depts = len(roster.dept_names)
    mix = _mix(plan)
    inflation = (1.0 + world.salary_inflation_pct / 100.0) ** (1.0 / 12.0)
    capacity = accepted_offers_per_month(
        plan.recruiters, world.offers_per_recruiter, world.offer_accept_rate
    )
    notice = int(world.notice_months)

    def draw_seats(count):
        shares = np.bincount(people["dept"], minlength=n_depts).astype(float)
        shares = shares / shares.sum() if shares.sum() else np.full(n_depts, 1.0 / n_depts)
        return np.column_stack(
            [
                rng_seat.choice(len(LEVELS), size=count, p=mix),
                rng_seat.choice(n_depts, size=count, p=shares),
            ]
        ).astype(np.int64)

    none = np.empty((0, 2), dtype=np.int64)
    approving: dict[int, list] = {}
    arriving: dict[int, list] = {}
    open_seats = none
    if world.joiners_in_pipeline > 0:
        seats = draw_seats(int(world.joiners_in_pipeline))
        for i, part in enumerate(np.array_split(seats, max(1, notice))):
            arriving.setdefault(i + 1, []).append(part)

    history = {name: np.zeros(months) for name in COLUMNS}
    leftover_capacity = 0.0
    uplift_until = 0
    hot_depts = np.zeros(n_depts, dtype=bool)
    price = 1.0

    for month in range(1, months + 1):
        row = month - 1
        cuts = 0
        severance = 0.0
        spread = max(1, int(plan.cut_spread_months))
        if plan.cut_count > 0 and month <= spread:
            due = plan.cut_count // spread + (plan.cut_count % spread if month == spread else 0)
            chosen = _choose_cuts(plan.cut_basis, people, due, rng_cut)
            cuts = chosen.size
            severance = people["salary"][chosen].sum() / 12.0 * plan.severance_months
            keep = np.ones(people["level"].size, dtype=bool)
            keep[chosen] = False
            people = {k: v[keep] for k, v in people.items()}
            if cuts:
                uplift_until = month + int(world.survivor_uplift_months) - 1

        people["salary"] = people["salary"] * inflation
        price *= inflation
        medians = roster.medians * price

        hazard = yearly_hazard(
            people["tenure"],
            group_ratio(
                people["level"],
                people["tenure"],
                people["perf"],
                people["ready"],
                people["salary"],
                medians,
                world.use_group_differences,
            ),
            first_scale,
            other_scale,
            plan.first_year_attrition_reduction,
        )
        if month <= uplift_until:
            hazard = hazard * (1.0 + world.survivor_uplift)
        if world.contagion and hot_depts.any():
            hazard = np.where(hot_depts[people["dept"]], hazard * CONTAGION_RATIO, hazard)
        leaving = rng_quit.random(people["level"].size) < monthly_probability(hazard)
        resignations = int(leaving.sum())
        if world.contagion:
            size = np.maximum(np.bincount(people["dept"], minlength=n_depts), 1)
            lost = np.bincount(people["dept"][leaving], minlength=n_depts)
            hot_depts = (lost / size >= CONTAGION_SHARE) & (lost >= 2)
        if resignations:
            # Like for like: the empty seat keeps the leaver's level and department.
            seats = np.column_stack([people["level"][leaving], people["dept"][leaving]])
            approving.setdefault(month + int(plan.backfill_approval_months), []).append(seats)
            people = {k: v[~leaving] for k, v in people.items()}
        people["tenure"] = people["tenure"] + 1.0
        people["served"] = np.where(
            people["served"] >= LONG_SERVING, people["served"], people["served"] + 1.0
        )

        promoted = 0
        if month % max(1, int(plan.promotion_cycle_months)) == 0 and plan.promotion_rate > 0:
            eligible = np.flatnonzero(
                np.isin(people["ready"], (1, 2))
                & (people["perf"] >= 2)
                & (people["level"] < len(LEVELS) - 1)
            )
            promoted = int(round(eligible.size * plan.promotion_rate))
            if promoted:
                chosen = rng_promo.choice(eligible, size=promoted, replace=False)
                people["level"][chosen] += 1
                people["salary"][chosen] *= 1.0 + plan.promotion_raise_pct / 100.0
                people["ready"][chosen] = 0

        newly_open = approving.pop(month, [])
        growth = int(plan.growth_hires_per_month)
        if growth:
            newly_open.append(draw_seats(growth))
        open_seats = np.vstack([open_seats, *newly_open]) if newly_open else open_seats

        # Part of an offer carries over, so 0.75 a month is nine a year and not zero.
        leftover_capacity += capacity
        accepted = min(int(leftover_capacity + 1e-9), len(open_seats))
        leftover_capacity = min(leftover_capacity - accepted, 1.0)
        if accepted:
            arriving.setdefault(month + notice, []).append(open_seats[:accepted])
            open_seats = open_seats[accepted:]

        joiners = dropouts = 0
        due_now = arriving.pop(month, [])
        if due_now:
            due_seats = np.vstack(due_now)
            dropped = rng_drop.random(len(due_seats)) < world.offer_dropout_rate
            dropouts = int(dropped.sum())
            if dropouts:
                open_seats = np.vstack([due_seats[dropped], open_seats])
            came = due_seats[~dropped]
            joiners = len(came)
            if joiners:
                new = {
                    "level": came[:, 0],
                    "dept": came[:, 1],
                    "tenure": np.zeros(joiners),
                    "perf": rng_join.choice([0, 1, 2], size=joiners, p=[0.1, 0.6, 0.3]),
                    "ready": np.zeros(joiners, dtype=np.int64),
                    "salary": medians[came[:, 0]] * rng_join.uniform(0.9, 1.1, joiners),
                    "served": np.zeros(joiners),
                }
                people = {k: np.concatenate([people[k], new[k]]) for k in people}

        waiting = [s for group in approving.values() for s in group]
        serving = [s for group in arriving.values() for s in group]
        empty = np.vstack([open_seats, *waiting, *serving]) if waiting or serving else open_seats
        pay_of_empty = float(medians[empty[:, 0]].sum()) / 12.0

        payroll = float(people["salary"].sum()) / 12.0
        hiring = joiners * world.cost_per_hire_lakhs
        team = plan.recruiters * world.recruiter_cost_lakhs / 12.0
        output = np.clip(people["served"] / RAMP[people["level"]], 0.0, 1.0)
        values = {
            "month": month,
            "headcount": people["level"].size,
            "effective_headcount": float(output.sum()),
            "resignations": resignations,
            "cuts": cuts,
            "growth_seats_opened": growth,
            "offers_accepted": accepted,
            "dropouts": dropouts,
            "joiners": joiners,
            "promotions": promoted,
            "seats_awaiting_approval": sum(len(s) for s in waiting),
            "seats_open": len(open_seats),
            "seats_in_notice": sum(len(s) for s in serving),
            "empty_seats": len(empty),
            "payroll_cr": payroll / LAKHS_PER_CRORE,
            "hiring_cr": hiring / LAKHS_PER_CRORE,
            "recruiters_cr": team / LAKHS_PER_CRORE,
            "severance_cr": severance / LAKHS_PER_CRORE,
            "total_cost_cr": (payroll + hiring + team + severance) / LAKHS_PER_CRORE,
            "value_lost_cr": pay_of_empty * world.seat_value_multiple / LAKHS_PER_CRORE,
            "pay_saved_cr": pay_of_empty / LAKHS_PER_CRORE,
        }
        for name, value in values.items():
            history[name][row] = value
    return history
