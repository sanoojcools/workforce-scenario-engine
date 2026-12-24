import time
from dataclasses import replace

import numpy as np
import pytest

from src.futures import Uncertainty, bands, draw_worlds, run_futures
from src.plan import PRESETS, World
from src.plan_search import Goal, find_cheapest, score, what_matters_most, whats_blocking
from tests.helpers import ROSTER

NORMAL = Uncertainty(attrition_spread=0.10)
GOAL = Goal(540, 12, 0.8)


@pytest.fixture(scope="module")
def found():
    return find_cheapest(ROSTER, PRESETS["Grow"], World(), NORMAL, GOAL, seed=1, n_check=250)


def test_the_plan_still_works_in_futures_it_has_never_seen(found):
    assert found.reached
    fresh = draw_worlds(World(), 500, 12345, NORMAL)
    chance, _, _ = score(ROSTER, found.plan, fresh, GOAL)
    assert chance >= GOAL.confidence - 0.05


def test_search_only_changes_what_leaders_control(found):
    before, after = PRESETS["Grow"], found.plan
    changed = {k for k in before.__dataclass_fields__ if getattr(before, k) != getattr(after, k)}
    assert changed <= {"growth_hires_per_month", "recruiters", "backfill_approval_months"}


def test_the_plan_is_not_padded(found):
    """Three recruiters fewer should miss the goal, or the plan was not the cheapest."""
    fresh = draw_worlds(World(), 400, 777, NORMAL)
    leaner = replace(found.plan, recruiters=max(0, found.plan.recruiters - 3))
    assert score(ROSTER, leaner, fresh, GOAL)[0] < GOAL.confidence


def test_impossible_goals_are_called_impossible():
    out = find_cheapest(ROSTER, PRESETS["Grow"], World(), NORMAL, Goal(900, 3, 0.8), seed=1,
                        max_recruiters=10, n_search=30, n_check=60)
    assert not out.reached
    assert out.chance < 0.05


def test_attrition_blocks_most_when_attrition_is_the_planted_problem():
    # Plenty of recruiters, but every leaver's seat takes months to refill.
    world = World(annual_attrition=0.55, first_year_attrition=0.5, offer_dropout_rate=0.0)
    plan = replace(PRESETS["Grow"], recruiters=60, backfill_approval_months=2)
    worlds = draw_worlds(world, 120, 1, NORMAL)
    table = whats_blocking(ROSTER, plan, world, worlds, GOAL)
    gain = table.set_index("If this changed")["extra_people"]
    assert gain["Attrition: a quarter lower"] > gain["Recruiters: twice as many"] + 5


def test_recruiters_block_most_when_recruiters_are_the_planted_problem():
    plan = replace(PRESETS["Grow"], recruiters=2)
    worlds = draw_worlds(World(), 120, 1, NORMAL)
    table = whats_blocking(ROSTER, plan, World(), worlds, GOAL)
    assert table.loc[0, "If this changed"].startswith("Recruiters")


def test_tornado_directions_make_sense():
    t = what_matters_most(ROSTER, PRESETS["Grow"], World(), Uncertainty(), GOAL, n=60)
    t = t.set_index("input")
    assert t.loc["Attrition", "at_low"] > 0 > t.loc["Attrition", "at_high"]
    assert t.loc["Offers per recruiter", "at_low"] < 0
    assert t.loc["Notice period (one month either way)", "at_high"] < 0


def test_ranges_are_ordered_and_wider_when_less_is_known():
    def width(spread):
        worlds = draw_worlds(World(), 200, 1, Uncertainty(attrition_spread=spread))
        b = bands(run_futures(ROSTER, PRESETS["Grow"], worlds)["headcount"])
        assert (b["low"] <= b["mid"]).all() and (b["mid"] <= b["high"]).all()
        return (b["high"] - b["low"]).iloc[-1]

    assert width(0.39) > 1.5 * width(0.05)


def test_a_thousand_futures_run_quickly():
    worlds = draw_worlds(World(), 1000, 1, Uncertainty())
    start = time.perf_counter()
    runs = run_futures(ROSTER, PRESETS["Grow"], worlds)
    assert time.perf_counter() - start < 10
    assert np.isfinite(runs["total_cost_cr"]).all()
