"""Weibull survival + Cox-style hazard ratios for annual attrition probability.

Gender is never used as a risk factor. See methodology_markdown() for equations.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.constants import (
    ATTRITION_P_MAX,
    ATTRITION_P_MIN,
    LEVELS,
    PERF_HAZARD_RATIO,
    PROMOTION_READINESS,
    PERFORMANCE_RATINGS,
    READY_HAZARD_RATIO,
    WEIBULL_SCALE_MONTHS,
    WEIBULL_SHAPE,
)

LEVEL_INDEX = {name: i for i, name in enumerate(LEVELS)}
PERF_INDEX = {name: i for i, name in enumerate(PERFORMANCE_RATINGS)}
READY_INDEX = {name: i for i, name in enumerate(PROMOTION_READINESS)}
PERF_HR_BY_CODE = np.array(
    [PERF_HAZARD_RATIO[name] for name in PERFORMANCE_RATINGS], dtype=float
)
READY_HR_BY_CODE = np.array(
    [READY_HAZARD_RATIO[name] for name in PROMOTION_READINESS], dtype=float
)


def weibull_survival(tenure_months, scale=WEIBULL_SCALE_MONTHS, shape=WEIBULL_SHAPE):
    """S(t) = exp(-(t / scale) ** shape)."""
    t = np.maximum(np.asarray(tenure_months, dtype=float), 0.0)
    return np.exp(-np.power(t / scale, shape))


def weibull_hazard(tenure_months, scale=WEIBULL_SCALE_MONTHS, shape=WEIBULL_SHAPE):
    """Instantaneous Weibull hazard h(t) = (shape/scale) * (t/scale)**(shape-1)."""
    t = np.maximum(np.asarray(tenure_months, dtype=float), 1e-6)
    return (shape / scale) * np.power(t / scale, shape - 1.0)


def weibull_12m_leave_probability(
    tenure_months, scale=WEIBULL_SCALE_MONTHS, shape=WEIBULL_SHAPE
):
    """Conditional 12-month leave probability: 1 - S(t+12)/S(t)."""
    t = np.maximum(np.asarray(tenure_months, dtype=float), 0.0)
    s_now = weibull_survival(t, scale=scale, shape=shape)
    s_next = weibull_survival(t + 12.0, scale=scale, shape=shape)
    ratio = np.divide(s_next, np.maximum(s_now, 1e-15))
    return np.clip(1.0 - ratio, 1e-6, 1.0 - 1e-9)


def _encode(values, mapping, default) -> np.ndarray:
    series = pd.Series(np.asarray(values, dtype=object), dtype="object")
    return series.map(mapping).fillna(default).astype(np.int16).to_numpy()


def encode_levels(levels) -> np.ndarray:
    return _encode(levels, LEVEL_INDEX, 0)


def encode_perf(values) -> np.ndarray:
    return _encode(values, PERF_INDEX, 1)


def encode_ready(values) -> np.ndarray:
    return _encode(values, READY_INDEX, 0)


def dept_hazard_ratio_from_names(departments) -> np.ndarray:
    dept = np.char.lower(np.asarray(departments, dtype=str))
    hr = np.ones(len(dept), dtype=float)
    sales_ops = np.char.find(dept, "sales") >= 0
    sales_ops |= np.char.find(dept, "operations") >= 0
    tech = np.char.find(dept, "engineer") >= 0
    tech |= np.char.find(dept, "tech") >= 0
    tech |= np.char.find(dept, "rd") >= 0
    hr = np.where(sales_ops, 1.15, hr)
    hr = np.where(tech, 1.10, hr)
    return hr


def _median_1d(vals: np.ndarray) -> float:
    n = vals.size
    if n == 0:
        return 1.0
    k = n // 2
    part = np.partition(vals, k)
    if n % 2 == 1:
        median = float(part[k])
    else:
        median = 0.5 * (float(part[k]) + float(np.max(part[:k])))
    return median if median != 0 else 1.0


def _median_by_level_code(level_code: np.ndarray, salary: np.ndarray) -> np.ndarray:
    medians = np.ones(len(LEVELS), dtype=float)
    for code in range(len(LEVELS)):
        vals = salary[level_code == code]
        if vals.size:
            medians[code] = _median_1d(vals)
    return medians[level_code]


def score_attrition_codes(
    level_code,
    dept_hr,
    tenure_months,
    perf_code,
    salary_lakhs,
    ready_code,
    scale: float = WEIBULL_SCALE_MONTHS,
    shape: float = WEIBULL_SHAPE,
) -> dict[str, np.ndarray]:
    """Fast coded attrition scoring for the simulator inner loop."""
    tenure = np.asarray(tenure_months, dtype=float)
    salary = np.asarray(salary_lakhs, dtype=float)
    level_code = np.asarray(level_code, dtype=np.int16)
    perf_code = np.asarray(perf_code, dtype=np.int16)
    ready_code = np.asarray(ready_code, dtype=np.int16)
    dept_hr = np.asarray(dept_hr, dtype=float)

    p_weibull = weibull_12m_leave_probability(tenure, scale=scale, shape=shape)
    cumulative_hazard = -np.log(1.0 - p_weibull)

    hr = PERF_HR_BY_CODE[perf_code] * READY_HR_BY_CODE[ready_code] * dept_hr
    hr = np.where(tenure < 6, hr * 1.20, hr)
    hr = np.where(tenure > 60, hr * 0.70, hr)
    # L4 and L5 are codes 1 and 2.
    hr = np.where((level_code == 1) | (level_code == 2), hr * 1.10, hr)

    med = _median_by_level_code(level_code, salary)
    ratio = np.divide(salary, med, out=np.ones(len(salary), dtype=float), where=med != 0)
    hr = np.where(ratio < 0.85, hr * 1.25, hr)
    hr = np.where(ratio > 1.20, hr * 0.80, hr)

    probability = np.clip(
        1.0 - np.exp(-(cumulative_hazard * hr)), ATTRITION_P_MIN, ATTRITION_P_MAX
    )
    return {
        "compa_ratio": ratio,
        "weibull_hazard": weibull_hazard(tenure, scale=scale, shape=shape),
        "weibull_survival": weibull_survival(tenure, scale=scale, shape=shape),
        "weibull_12m_leave_prob": p_weibull,
        "hazard_ratio": hr,
        "attrition_probability": probability,
    }


def score_attrition_arrays(
    level,
    department,
    tenure_months,
    performance_rating,
    salary_lakhs,
    promotion_readiness,
    scale: float = WEIBULL_SCALE_MONTHS,
    shape: float = WEIBULL_SHAPE,
) -> dict[str, np.ndarray]:
    scored = score_attrition_codes(
        encode_levels(level),
        dept_hazard_ratio_from_names(department),
        tenure_months,
        encode_perf(performance_rating),
        salary_lakhs,
        encode_ready(promotion_readiness),
        scale=scale,
        shape=shape,
    )
    n = len(scored["attrition_probability"])
    scored["survival_scale"] = np.full(n, float(scale))
    scored["survival_shape"] = np.full(n, float(shape))
    return scored


def compute_attrition_probability(
    df: pd.DataFrame,
    scale: float = WEIBULL_SCALE_MONTHS,
    shape: float = WEIBULL_SHAPE,
) -> pd.DataFrame:
    """Attach survival features and annual attrition probability.

    Model:
      1. Base 12-month leave probability from Weibull survival.
      2. Convert to cumulative hazard H = -ln(1 - p_weibull).
      3. Multiply H by Cox-style hazard ratios (performance, tenure bands,
         department, level, compa-ratio, promotion readiness).
      4. Convert back: p = clip(1 - exp(-H * HR), 0.02, 0.80).
    """
    out = df.copy()
    scored = score_attrition_arrays(
        out["level"],
        out["department"],
        out["tenure_months"],
        out["performance_rating"],
        out["salary_lakhs"],
        out["promotion_readiness"],
        scale=scale,
        shape=shape,
    )
    for key, values in scored.items():
        out[key] = values
    out["is_regrettable"] = out["performance_rating"].isin(
        ["EE (Exceeds)", "GE (Greatly Exceeds)"]
    ) & out["promotion_readiness"].isin(["Ready Now", "Ready 1-2Y"])

    conds = [
        out["attrition_probability"] < 0.10,
        out["attrition_probability"] < 0.20,
        out["attrition_probability"] < 0.35,
        out["attrition_probability"] >= 0.35,
    ]
    out["attrition_risk_bucket"] = np.select(
        conds, ["Low", "Medium", "High", "Critical"], default="Medium"
    )
    return out


def monthly_leave_probability(annual_probability, attrition_multiplier=1.0):
    """Convert annual leave probability to a monthly Bernoulli probability."""
    annual = np.clip(
        np.asarray(annual_probability, dtype=float) * float(attrition_multiplier),
        0.0,
        0.95,
    )
    return 1.0 - np.power(1.0 - annual, 1.0 / 12.0)
