"""Resignation risk, pinned to the company's own attrition rate.

The user supplies the total. Group ratios only decide how that total is shared out.
Gender and age are never read.
"""

from __future__ import annotations

import numpy as np

from src.constants import (
    LEVELS,
    LONG_TENURE_MONTHS,
    LONG_TENURE_RATIO,
    OVERPAID_ABOVE,
    OVERPAID_RATIO,
    PERFORMANCE_RATINGS,
    PERFORMANCE_RATIO,
    PROMOTION_READINESS,
    READINESS_RATIO,
    UNDERPAID_BELOW,
    UNDERPAID_RATIO,
)

PERF_RATIO = np.array([PERFORMANCE_RATIO[p] for p in PERFORMANCE_RATINGS])
READY_RATIO = np.array([READINESS_RATIO[r] for r in PROMOTION_READINESS])


def level_medians(level: np.ndarray, salary: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    out = fallback.astype(float).copy()
    for code in range(len(LEVELS)):
        pay = salary[level == code]
        if pay.size:
            median = float(np.median(pay))
            if median > 0:
                out[code] = median
    return out


def group_ratio(level, tenure, perf, ready, salary, medians, use_groups=True) -> np.ndarray:
    """Relative risk against an average colleague, before pinning to the company's rate."""
    if not use_groups:
        return np.ones(len(level))
    ratio = PERF_RATIO[perf] * READY_RATIO[ready]
    ratio = np.where(tenure > LONG_TENURE_MONTHS, ratio * LONG_TENURE_RATIO, ratio)
    pay_position = salary / medians[level]
    ratio = np.where(pay_position < UNDERPAID_BELOW, ratio * UNDERPAID_RATIO, ratio)
    return np.where(pay_position > OVERPAID_ABOVE, ratio * OVERPAID_RATIO, ratio)


class CalibrationError(ValueError):
    """The two attrition numbers cannot both be true for this roster."""


def calibrate(tenure, ratio, annual_attrition, first_year_attrition) -> tuple[float, float]:
    """Return (first-year scale, everyone-else scale), as yearly hazards.

    annual_attrition is leavers / average headcount, so it is a yearly hazard and may exceed 1.
    first_year_attrition is a share of joiners, so it is a probability below 1.
    """
    if annual_attrition < 0:
        raise CalibrationError("Annual attrition cannot be negative.")
    if first_year_attrition is not None and not 0 <= first_year_attrition < 1:
        raise CalibrationError("First-year attrition must be between 0% and 99%.")
    n = len(tenure)
    if n == 0:
        return annual_attrition, annual_attrition
    if first_year_attrition is None:
        scale = annual_attrition / float(np.mean(ratio))
        return scale, scale

    new = tenure < 12
    # New joiners arrive rated and paid like an average hire, so their mean ratio is taken as 1.
    first_year = -np.log(1.0 - first_year_attrition)
    total_needed = annual_attrition * n
    from_new = first_year * float(ratio[new].sum()) if new.any() else 0.0
    rest = float(ratio[~new].sum())
    if rest == 0:
        return first_year, first_year
    if from_new > total_needed:
        raise CalibrationError(
            f"First-year attrition of {first_year_attrition:.0%} alone would push total attrition "
            f"above {annual_attrition:.0%} for this roster. Check the two rates."
        )
    return first_year, (total_needed - from_new) / rest


def yearly_hazard(tenure, ratio, first_year_scale, other_scale, first_year_reduction=0.0):
    scale = np.where(tenure < 12, first_year_scale * (1.0 - first_year_reduction), other_scale)
    return ratio * scale


def monthly_probability(hazard) -> np.ndarray:
    return 1.0 - np.exp(-np.asarray(hazard) / 12.0)
