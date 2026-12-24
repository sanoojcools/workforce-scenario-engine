from dataclasses import replace

import numpy as np
import pytest

from src.constants import MIN_GROUP_SIZE
from src.people_risk import by_group, expected_leavers, retention_case
from src.plan import World
from tests.helpers import CALM, QUIET, ROSTER, average


def test_small_groups_are_hidden_and_counted():
    for by in ("department", "level", "department and level"):
        table, hidden = by_group(ROSTER, World(), by)
        assert (table["People"] >= MIN_GROUP_SIZE).all()
        assert table["People"].sum() + hidden == ROSTER.n
        assert not {"employee_id", "name"} & set(table.columns)


def test_group_totals_match_what_the_engine_does_to_the_same_people():
    """With no hiring at all, today's people are the only ones who can leave."""
    nobody_new = replace(QUIET, recruiters=0)
    simulated = average(nobody_new, CALM, "resignations", n=300)
    assert expected_leavers(ROSTER, CALM).sum() == pytest.approx(simulated, rel=0.04)


def test_break_even_is_really_break_even():
    case = retention_case(ROSTER, World(), "Engineering", None, 1.0, 0.2, 4.0)
    again = retention_case(
        ROSTER, World(), "Engineering", None, 1.0, case["break_even_reduction"], 4.0
    )
    assert again["net_cr"] == pytest.approx(0.0, abs=1e-9)
    assert np.isfinite(case["at_stake_cr"])


def test_a_tiny_group_gets_no_answer():
    assert retention_case(ROSTER, World(), "HR", "L8", 1.0, 0.2, 4.0) is None
