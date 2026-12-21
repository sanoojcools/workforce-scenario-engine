import pandas as pd

from src.attrition_model import compute_attrition_probability, weibull_hazard, weibull_survival
from src.constants import WEIBULL_SCALE_MONTHS, WEIBULL_SHAPE


def _base_row(**overrides):
    row = {
        "performance_rating": "ME (Meets)",
        "tenure_months": 18,
        "department": "Engineering",
        "level": "L4",
        "salary_lakhs": 22.0,
        "promotion_readiness": "Not Ready",
        "gender": "M",
    }
    row.update(overrides)
    return row


def test_risk_range():
    df = pd.DataFrame(
        {
            "performance_rating": ["ME (Meets)"] * 5,
            "tenure_months": [10, 20, 30, 40, 70],
            "department": ["Sales"] * 5,
            "level": ["L4"] * 5,
            "salary_lakhs": [20] * 5,
            "promotion_readiness": ["Not Ready"] * 5,
            "gender": ["M"] * 5,
        }
    )
    out = compute_attrition_probability(df)
    assert out["attrition_probability"].between(0.02, 0.80).all()
    assert "attrition_risk_bucket" in out.columns
    assert (out["survival_scale"] == WEIBULL_SCALE_MONTHS).all()
    assert (out["survival_shape"] == WEIBULL_SHAPE).all()
    assert out["weibull_hazard"].equals(
        pd.Series(weibull_hazard(out["tenure_months"]), index=out.index, name="weibull_hazard")
    ) or (out["weibull_hazard"] - weibull_hazard(out["tenure_months"])).abs().max() < 1e-12


def test_no_nan():
    df = pd.DataFrame([_base_row(performance_rating="LE (Low)", tenure_months=12, level="L3", salary_lakhs=12, promotion_readiness="Ready Now", gender="F")])
    out = compute_attrition_probability(df)
    assert not out["attrition_probability"].isna().any()


def test_weibull_survival_is_wired():
    df = pd.DataFrame([_base_row(tenure_months=12), _base_row(tenure_months=48)])
    out = compute_attrition_probability(df)
    expected = weibull_survival(out["tenure_months"])
    assert (out["weibull_survival"] - expected).abs().max() < 1e-12
    low_scale = compute_attrition_probability(df, scale=24.0, shape=WEIBULL_SHAPE)
    assert not low_scale["attrition_probability"].equals(out["attrition_probability"])


def test_gender_does_not_change_attrition():
    male = compute_attrition_probability(pd.DataFrame([_base_row(gender="M")]))
    female = compute_attrition_probability(pd.DataFrame([_base_row(gender="F")]))
    assert float(male["attrition_probability"].iloc[0]) == float(
        female["attrition_probability"].iloc[0]
    )
