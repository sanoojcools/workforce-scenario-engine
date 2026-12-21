import pandas as pd
import pytest

from src.data_generator import generate_demo_data
from src.presets import PRESETS


@pytest.fixture
def demo_df():
    return generate_demo_data(n=80, random_seed=42)


@pytest.fixture
def status_quo_params():
    preset = PRESETS["Status Quo"]
    return {
        "planned_hires_per_month": preset["planned_hires"],
        "promotion_rate": preset["promotion_rate"],
        "salary_inflation": preset["salary_inflation"],
        "attrition_multiplier": preset["attrition_multiplier"],
        "hire_dist": {
            "L3": preset["hire_l3"],
            "L4": preset["hire_l4"],
            "L5": preset["hire_l5"],
            "L6": preset["hire_l6"],
        },
        "promo_bump_pct": preset["promo_bump"],
        "backfill_delay": preset["backfill_delay"],
        "cost_per_hire_lakhs": preset["cost_per_hire"],
        "promotion_cycle_months": preset["promotion_cycle"],
        "recruiters": preset["recruiters"],
        "req_per_recruiter": preset["req_per_recruiter"],
        "offer_accept_rate": preset["offer_accept_rate"],
        "revenue_per_fte_lakh": preset["revenue_per_fte_lakh"],
        "enable_cascade": preset["enable_cascade"],
    }


@pytest.fixture
def tiny_roster():
    return pd.DataFrame(
        {
            "employee_id": [f"E{i}" for i in range(12)],
            "level": ["L4"] * 12,
            "department": ["Engineering"] * 12,
            "tenure_months": [18] * 12,
            "performance_rating": ["ME (Meets)"] * 12,
            "salary_lakhs": [24.0] * 12,
            "promotion_readiness": ["Not Ready"] * 12,
            "gender": ["M", "F"] * 6,
        }
    )
