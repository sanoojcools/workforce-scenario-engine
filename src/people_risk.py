"""Where resignations are likely, by group. Never by person. And what a retention spend must do."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.attrition_model import calibrate, yearly_hazard
from src.constants import LAKHS_PER_CRORE, LEVELS, MIN_GROUP_SIZE, RAMP_MONTHS_BY_LEVEL
from src.plan import World
from src.simulator import Roster


def expected_leavers(roster: Roster, world: World) -> np.ndarray:
    """Chance each current seat-holder leaves within 12 months. Internal use only."""
    ratio = roster.ratio(world.use_group_differences)
    first, other = calibrate(
        roster.tenure, ratio, world.annual_attrition, world.first_year_attrition
    )
    months_left_new = np.clip(12.0 - roster.tenure, 0.0, 12.0)
    as_new = yearly_hazard(np.zeros(roster.n), ratio, first, other)
    as_settled = yearly_hazard(np.full(roster.n, 24.0), ratio, first, other)
    year = (as_new * months_left_new + as_settled * (12.0 - months_left_new)) / 12.0
    return 1.0 - np.exp(-year)


def by_group(roster: Roster, world: World, by: str = "department and level"):
    """Return (table, number of people in groups too small to show)."""
    frame = pd.DataFrame(
        {
            "Department": np.array(roster.dept_names)[roster.dept],
            "Level": np.array(LEVELS)[roster.level],
            "leave": expected_leavers(roster, world),
            "pay": roster.salary,
        }
    )
    keys = {"department": ["Department"], "level": ["Level"]}.get(by, ["Department", "Level"])
    table = (
        frame.groupby(keys)
        .agg(People=("leave", "size"), leavers=("leave", "sum"), pay=("pay", "median"))
        .reset_index()
        .rename(columns={"leavers": "Likely to leave in 12 months", "pay": "Median pay (lakhs)"})
    )
    small = table["People"] < MIN_GROUP_SIZE
    hidden = int(table.loc[small, "People"].sum())
    table = table[~small].copy()
    table["Share"] = table["Likely to leave in 12 months"] / table["People"]
    return table.sort_values("Likely to leave in 12 months", ascending=False, ignore_index=True), hidden


def cost_of_a_leaver(pay_lakhs, level_code, world: World, months_empty: float) -> float:
    """Lakhs lost when one person leaves: hiring, output lost while empty net of pay saved, ramp."""
    monthly = pay_lakhs / 12.0
    ramp = RAMP_MONTHS_BY_LEVEL[LEVELS[int(level_code)]]
    empty = monthly * (world.seat_value_multiple - 1.0) * months_empty
    learning = monthly * world.seat_value_multiple * ramp / 2.0
    return world.cost_per_hire_lakhs + empty + learning


def retention_case(
    roster: Roster,
    world: World,
    department: str | None,
    level: str | None,
    spend_per_person_lakhs: float,
    expected_reduction: float,
    months_empty: float,
) -> dict | None:
    """Is a retention spend worth it? Break-even is the share of exits it must prevent."""
    chosen = np.ones(roster.n, dtype=bool)
    if department:
        chosen &= roster.dept == roster.dept_names.index(department)
    if level:
        chosen &= roster.level == LEVELS.index(level)
    if chosen.sum() < MIN_GROUP_SIZE:
        return None
    leave = expected_leavers(roster, world)[chosen]
    each = np.array(
        [
            cost_of_a_leaver(p, c, world, months_empty)
            for p, c in zip(roster.salary[chosen], roster.level[chosen])
        ]
    )
    at_stake = float((leave * each).sum())
    spend = float(chosen.sum() * spend_per_person_lakhs)
    return {
        "people": int(chosen.sum()),
        "likely_leavers": float(leave.sum()),
        "cost_per_leaver_lakhs": at_stake / float(leave.sum()) if leave.sum() else 0.0,
        "at_stake_cr": at_stake / LAKHS_PER_CRORE,
        "spend_cr": spend / LAKHS_PER_CRORE,
        "saved_cr": at_stake * expected_reduction / LAKHS_PER_CRORE,
        "net_cr": (at_stake * expected_reduction - spend) / LAKHS_PER_CRORE,
        "break_even_reduction": spend / at_stake if at_stake else float("inf"),
    }


def average_months_empty(runs: dict) -> float:
    """How long a seat stays empty: seats empty at a time divided by seats filled a month."""
    filled = float(runs["joiners"].mean())
    return float(runs["empty_seats"].mean()) / filled if filled > 0 else 12.0
