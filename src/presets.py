"""One-click executive presets."""

from __future__ import annotations

PRESETS = {
    "Status Quo": {
        "planned_hires": 4,
        "promotion_rate": 0.08,
        "salary_inflation": 6,
        "attrition_multiplier": 1.0,
        "backfill_delay": 1,
        "promo_bump": 12,
        "cost_per_hire": 2,
        "promotion_cycle": 6,
        "recruiters": 8,
        "req_per_recruiter": 4,
        "offer_accept_rate": 0.80,
        "revenue_per_fte_lakh": 15,
        "enable_cascade": False,
        "hire_l3": 40,
        "hire_l4": 30,
        "hire_l5": 20,
        "hire_l6": 10,
        "restructure_enabled": False,
        "cut_count": 20,
        "severance_months": 3,
    },
    "Growth": {
        "planned_hires": 12,
        "promotion_rate": 0.10,
        "salary_inflation": 8,
        "attrition_multiplier": 1.0,
        "backfill_delay": 1,
        "promo_bump": 12,
        "cost_per_hire": 2,
        "promotion_cycle": 6,
        "recruiters": 12,
        "req_per_recruiter": 4,
        "offer_accept_rate": 0.80,
        "revenue_per_fte_lakh": 15,
        "enable_cascade": True,
        "hire_l3": 35,
        "hire_l4": 30,
        "hire_l5": 25,
        "hire_l6": 10,
        "restructure_enabled": False,
        "cut_count": 20,
        "severance_months": 3,
    },
    "Cost Optimization": {
        "planned_hires": 0,
        "promotion_rate": 0.04,
        "salary_inflation": 3,
        "attrition_multiplier": 0.9,
        "backfill_delay": 1,
        "promo_bump": 8,
        "cost_per_hire": 2,
        "promotion_cycle": 12,
        "recruiters": 6,
        "req_per_recruiter": 4,
        "offer_accept_rate": 0.80,
        "revenue_per_fte_lakh": 15,
        "enable_cascade": False,
        "hire_l3": 50,
        "hire_l4": 30,
        "hire_l5": 15,
        "hire_l6": 5,
        "restructure_enabled": True,
        "cut_count": 25,
        "severance_months": 3,
    },
}

DEFAULT_PRESET = "Status Quo"


def apply_preset_values(name: str) -> dict:
    if name not in PRESETS:
        raise KeyError(f"Unknown preset: {name}")
    return dict(PRESETS[name])
