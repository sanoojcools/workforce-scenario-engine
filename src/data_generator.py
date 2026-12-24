"""A made-up workforce for the demo. No real people, no gender, no age."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.constants import (
    DEFAULT_SEED,
    DEPARTMENTS,
    FALLBACK_SALARY_LAKHS,
    LEVELS,
    PERFORMANCE_RATINGS,
    PROMOTION_READINESS,
)


def generate_demo_data(n: int = 500, random_seed: int = DEFAULT_SEED) -> pd.DataFrame:
    rng = np.random.default_rng(int(random_seed))
    levels = rng.choice(LEVELS, n, p=[0.36, 0.30, 0.17, 0.10, 0.05, 0.02])
    ratings = rng.choice(PERFORMANCE_RATINGS, n, p=[0.12, 0.54, 0.27, 0.07])
    rating_pay = dict(zip(PERFORMANCE_RATINGS, [0.92, 1.0, 1.08, 1.15]))
    base = np.array([FALLBACK_SALARY_LAKHS[lv] * rating_pay[r] for lv, r in zip(levels, ratings)])
    return pd.DataFrame(
        {
            "employee_id": [f"EMP_{i + 1:04d}" for i in range(n)],
            "level": levels,
            "department": rng.choice(DEPARTMENTS, n, p=[0.18, 0.19, 0.17, 0.16, 0.16, 0.14]),
            "tenure_months": np.clip(rng.gamma(1.6, 24.0, n), 0, 180).astype(int),
            "performance_rating": ratings,
            "salary_lakhs": np.round(base * rng.uniform(0.85, 1.15, n), 2),
            "promotion_readiness": rng.choice(PROMOTION_READINESS, n, p=[0.45, 0.10, 0.20, 0.25]),
        }
    )
