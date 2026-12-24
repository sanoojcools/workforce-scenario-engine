"""The plan (what you choose) and the world (what happens to you), kept apart on purpose."""

from __future__ import annotations

from dataclasses import dataclass, field, replace


@dataclass(frozen=True)
class Plan:
    """Things leadership can decide."""

    growth_hires_per_month: int = 4
    recruiters: int = 6
    backfill_approval_months: int = 1
    hire_mix: dict = field(default_factory=lambda: {"L3": 40, "L4": 30, "L5": 20, "L6": 10})
    promotion_rate: float = 0.08
    promotion_cycle_months: int = 6
    promotion_raise_pct: float = 12.0
    cut_count: int = 0
    cut_basis: str = "random"
    cut_spread_months: int = 1
    severance_months: float = 3.0
    first_year_attrition_reduction: float = 0.0  # 0.25 = a programme that prevents a quarter


@dataclass(frozen=True)
class World:
    """Things the company measures or assumes. None of these is a lever."""

    annual_attrition: float = 0.18  # leavers in a year / average headcount
    first_year_attrition: float | None = 0.25  # share of joiners gone within 12 months
    use_group_differences: bool = True
    offers_per_recruiter: float = 3.0  # offers made per recruiter per month
    offer_accept_rate: float = 0.75
    notice_months: int = 2
    offer_dropout_rate: float = 0.20  # accepted, then never joined
    joiners_in_pipeline: int = 20  # offers already accepted on day one, for seats already empty
    salary_inflation_pct: float = 6.0
    cost_per_hire_lakhs: float = 2.0
    recruiter_cost_lakhs: float = 12.0  # per recruiter per year
    seat_value_multiple: float = 1.5  # output of a role, as a multiple of its pay
    survivor_uplift: float = 0.25  # extra resignations among those who stay after cuts
    survivor_uplift_months: int = 6
    contagion: bool = False

    def with_(self, **changes) -> "World":
        return replace(self, **changes)


PRESETS: dict[str, Plan] = {
    "Hold steady": Plan(growth_hires_per_month=0, recruiters=5),
    "Grow": Plan(growth_hires_per_month=8, recruiters=8),
    "Cut costs": Plan(
        growth_hires_per_month=0,
        recruiters=4,
        backfill_approval_months=2,
        promotion_rate=0.04,
        cut_count=25,
    ),
}
# Target headcount as a share of today's.
PRESET_TARGETS = {"Hold steady": 1.00, "Grow": 1.08, "Cut costs": 0.94}
DEFAULT_PRESET = "Grow"
PRESET_SIZE = 500  # presets were written for a company this big


def preset_for(name: str, headcount: int) -> tuple[Plan, int]:
    """The preset sized to this company, and its target headcount."""
    plan, scale = PRESETS[name], headcount / PRESET_SIZE

    def sized(value):
        return max(1, int(round(value * scale))) if value else 0

    plan = replace(
        plan,
        growth_hires_per_month=sized(plan.growth_hires_per_month),
        recruiters=sized(plan.recruiters),
        cut_count=sized(plan.cut_count),
    )
    return plan, max(1, int(round(headcount * PRESET_TARGETS[name])))
