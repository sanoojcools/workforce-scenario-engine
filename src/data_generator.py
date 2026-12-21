"""Synthetic workforce generator. Uses a local Generator; never global RNG state."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.attrition_model import compute_attrition_probability
from src.constants import DEFAULT_SEED, DEPARTMENTS, LEVEL_BASE_SALARY_LAKHS, LEVELS


def _normalize(probabilities):
    p = np.asarray(probabilities, dtype=float)
    total = p.sum()
    if total <= 0:
        raise ValueError("Probability weights must sum to a positive value")
    return p / total


def generate_demo_data(n=500, random_seed=DEFAULT_SEED) -> pd.DataFrame:
    rng = np.random.default_rng(int(random_seed))
    levels = rng.choice(
        LEVELS, n, p=_normalize([0.36, 0.30, 0.17, 0.10, 0.05, 0.02])
    )
    depts = rng.choice(
        DEPARTMENTS, n, p=_normalize([0.18, 0.19, 0.17, 0.16, 0.16, 0.14])
    )
    tenure = np.clip(rng.gamma(3.0, 12.0, n), 0, 180).astype(int)
    perf = rng.choice(
        ["LE (Low)", "ME (Meets)", "EE (Exceeds)", "GE (Greatly Exceeds)"],
        n,
        p=_normalize([0.12, 0.54, 0.28, 0.07]),
    )
    age = np.clip(rng.normal(32, 7, n).astype(int), 22, 60)
    gender = rng.choice(["M", "F", "NB"], n, p=_normalize([0.60, 0.38, 0.02]))
    readiness = rng.choice(
        ["Not Ready", "Ready Now", "Ready 1-2Y", "Ready 2+Y"],
        n,
        p=_normalize([0.15, 0.24, 0.37, 0.25]),
    )
    perf_mult = {
        "LE (Low)": 0.85,
        "ME (Meets)": 1.0,
        "EE (Exceeds)": 1.15,
        "GE (Greatly Exceeds)": 1.30,
    }
    salary = np.array(
        [
            LEVEL_BASE_SALARY_LAKHS[level] * rng.uniform(0.8, 1.2) * perf_mult[rating]
            for level, rating in zip(levels, perf)
        ]
    )
    df = pd.DataFrame(
        {
            "employee_id": [f"EMP_{i + 1:04d}" for i in range(n)],
            "level": levels,
            "department": depts,
            "tenure_months": tenure,
            "performance_rating": perf,
            "salary_lakhs": np.round(salary, 2),
            "age": age,
            "gender": gender,
            "promotion_readiness": readiness,
        }
    )
    df = compute_attrition_probability(df)
    df["manager_id"] = -1
    rev_map = {
        "Engineering": 18,
        "Product": 25,
        "Sales": 35,
        "Finance": 12,
        "HR": 8,
        "Operations": 14,
    }
    df["revenue_per_fte_lakh"] = df["department"].map(rev_map) * rng.uniform(0.8, 1.2, n)
    return df
