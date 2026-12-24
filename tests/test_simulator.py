"""Extreme cases, planted errors and conservation checks on the engine."""

from dataclasses import replace

import numpy as np
import pytest

from src.plan import PRESETS, Plan, World
from src.simulator import CUT_BASES, simulate
from tests.helpers import CALM, QUIET, ROSTER, average


def test_people_are_conserved_every_month():
    for seed in range(5):
        for plan in PRESETS.values():
            h = simulate(ROSTER, plan, World(contagion=True), seed)
            before = ROSTER.n
            for m in range(12):
                assert h["headcount"][m] == (
                    before + h["joiners"][m] - h["resignations"][m] - h["cuts"][m]
                )
                before = h["headcount"][m]


def test_seats_are_conserved():
    """Every seat that opened is filled, waiting, open or in notice. None vanish."""
    world = World(joiners_in_pipeline=15)
    plan = Plan(growth_hires_per_month=5, recruiters=4, backfill_approval_months=3)
    for seed in range(8):
        h = simulate(ROSTER, plan, world, seed)
        opened = 15 + h["growth_seats_opened"].sum() + h["resignations"].sum()
        assert opened == h["joiners"].sum() + h["empty_seats"][-1]


def test_nothing_happens_when_nothing_should():
    still = CALM.with_(annual_attrition=0.0, first_year_attrition=None)
    h = simulate(ROSTER, QUIET, still, 1)
    assert (h["headcount"] == ROSTER.n).all()
    assert h["empty_seats"].sum() == 0


def test_no_recruiters_means_no_hires():
    h = simulate(ROSTER, replace(PRESETS["Grow"], recruiters=0), CALM, 1)
    assert h["offers_accepted"].sum() == 0
    assert h["joiners"].sum() == 0


def test_part_of_a_hire_carries_over():
    """0.75 accepted offers a month is nine a year, not zero."""
    world = CALM.with_(offers_per_recruiter=1.0, offer_accept_rate=0.75)
    h = simulate(ROSTER, replace(QUIET, recruiters=1, growth_hires_per_month=5), world, 1)
    assert h["offers_accepted"].sum() == 9


def test_hires_never_exceed_what_recruiters_can_do():
    world = CALM.with_(offers_per_recruiter=2.0, offer_accept_rate=0.5)
    h = simulate(ROSTER, replace(QUIET, recruiters=3, growth_hires_per_month=50), world, 1)
    assert h["offers_accepted"].sum() <= 3 * 2 * 0.5 * 12


def test_slower_approval_costs_more_empty_seats():
    totals = [
        average(replace(QUIET, recruiters=12, backfill_approval_months=d), CALM, "value_lost_cr")
        for d in (0, 2, 4, 6)
    ]
    assert totals == sorted(totals)
    assert totals[-1] > 1.5 * totals[0]


def test_notice_and_dropouts_delay_joiners():
    plan = replace(QUIET, growth_hires_per_month=8)
    base = average(plan, CALM, "joiners")
    assert average(plan, CALM.with_(notice_months=0), "joiners") > base
    assert average(plan, CALM.with_(offer_dropout_rate=0.5), "joiners") < base
    h = simulate(ROSTER, plan, CALM.with_(notice_months=3), 1)
    assert h["joiners"][:3].sum() == 0


def test_more_recruiters_never_hurt_headcount():
    plan = replace(PRESETS["Grow"], growth_hires_per_month=12)
    ends = [average(replace(plan, recruiters=r), CALM, "joiners") for r in (2, 5, 9)]
    assert ends == sorted(ends)


@pytest.mark.parametrize("basis", CUT_BASES)
def test_cuts_are_exact_and_the_seats_are_not_refilled(basis):
    world = CALM.with_(annual_attrition=0.0, first_year_attrition=None)
    plan = replace(QUIET, cut_count=101, cut_basis=basis, cut_spread_months=3)
    h = simulate(ROSTER, plan, world, 1)
    assert h["cuts"].sum() == 101
    assert h["cuts"][3:].sum() == 0
    assert h["headcount"][-1] == ROSTER.n - 101
    assert h["severance_cr"].sum() > 0


def test_cuts_raise_resignations_among_those_who_stay():
    # Same people cut either way, so only the effect on survivors differs.
    plan = replace(QUIET, cut_count=150)
    without = average(plan, CALM.with_(survivor_uplift=0.0), "resignations", n=200)
    with_uplift = average(plan, CALM.with_(survivor_uplift=0.5), "resignations", n=200)
    assert 1.12 < with_uplift / without < 1.40


def test_yearly_cost_is_a_years_pay_not_twelve():
    world = CALM.with_(annual_attrition=0.0, first_year_attrition=None, recruiter_cost_lakhs=0.0)
    h = simulate(ROSTER, QUIET, world, 1)
    assert h["total_cost_cr"].sum() == pytest.approx(ROSTER.salary.sum() / 100.0, rel=1e-6)


def test_pay_inflation_changes_cost():
    world = CALM.with_(annual_attrition=0.0, first_year_attrition=None)
    flat = simulate(ROSTER, QUIET, world, 1)["payroll_cr"]
    raised = simulate(ROSTER, QUIET, world.with_(salary_inflation_pct=20.0), 1)["payroll_cr"]
    assert raised[-1] / flat[-1] == pytest.approx(1.20, rel=1e-6)


def test_backfills_are_like_for_like():
    """With a mix of only juniors for growth, replacements still match the people who left."""
    world = CALM.with_(first_year_attrition=None, annual_attrition=0.6, notice_months=0,
                       offer_dropout_rate=0.0)
    plan = replace(QUIET, recruiters=60, backfill_approval_months=0, hire_mix={"L3": 100})
    pay = [simulate(ROSTER, plan, world, s)["payroll_cr"][-1] for s in range(30)]
    assert np.mean(pay) == pytest.approx(ROSTER.salary.sum() / 1200.0, rel=0.05)


def test_contagion_only_adds_resignations():
    hot = CALM.with_(annual_attrition=0.5, first_year_attrition=0.5)
    calm = average(QUIET, hot, "resignations", n=120)
    assert average(QUIET, hot.with_(contagion=True), "resignations", n=120) > calm


def test_same_seed_same_answer():
    a = simulate(ROSTER, PRESETS["Cut costs"], World(), 7)
    b = simulate(ROSTER, PRESETS["Cut costs"], World(), 7)
    c = simulate(ROSTER, PRESETS["Cut costs"], World(), 8)
    assert all((a[k] == b[k]).all() for k in a)
    assert any((a[k] != c[k]).any() for k in a)


def test_cutting_everyone_does_not_crash():
    h = simulate(ROSTER, replace(PRESETS["Grow"], cut_count=9999), World(), 1)
    assert h["headcount"][0] >= 0


def test_empty_hiring_mix_is_refused():
    with pytest.raises(ValueError, match="mix"):
        simulate(ROSTER, replace(QUIET, hire_mix={"L3": 0}), World(), 1)
