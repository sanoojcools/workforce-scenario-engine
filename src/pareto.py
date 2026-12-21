"""Seeded Pareto search over hiring, attrition, promotion, inflation, recruiters."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.constants import DEFAULT_SEED
from src.simulator import simulate


def is_pareto_efficient(df: pd.DataFrame) -> pd.DataFrame:
    """Non-dominated set: min cost, max headcount, min risk."""
    if df.empty:
        return df
    costs = df["final_cost"].to_numpy()
    heads = df["final_hc"].to_numpy()
    risks = df["risk_pct"].to_numpy()
    n = len(df)
    dominated = np.zeros(n, dtype=bool)
    for i in range(n):
        if dominated[i]:
            continue
        better_or_eq = (
            (costs <= costs[i]) & (heads >= heads[i]) & (risks <= risks[i])
        )
        strictly_better = (costs < costs[i]) | (heads > heads[i]) | (risks < risks[i])
        others = better_or_eq & strictly_better
        others[i] = False
        if np.any(others):
            dominated[i] = True
    return df.loc[~dominated].copy()


def run_pareto_search(
    baseline_df: pd.DataFrame,
    params: dict[str, Any],
    n_trials: int = 200,
    seed: int = DEFAULT_SEED,
    target_hc: float | None = None,
    max_cost: float | None = None,
) -> dict[str, Any]:
    rng = np.random.default_rng(int(seed))
    rows = []
    for i in range(int(n_trials)):
        trial_seed = int(rng.integers(0, 2**31 - 1))
        trial = dict(params)
        trial["planned_hires_per_month"] = int(rng.integers(0, 30))
        trial["attrition_multiplier"] = float(rng.uniform(0.5, 1.5))
        trial["promotion_rate"] = float(rng.uniform(0.02, 0.15))
        trial["salary_inflation"] = float(rng.uniform(0, 12))
        trial["recruiters"] = int(rng.integers(2, 12))
        result = simulate(
            baseline_df,
            seed=trial_seed,
            collect_final_frame=True,
            restructuring=None,
            **{
                k: trial[k]
                for k in [
                    "planned_hires_per_month",
                    "promotion_rate",
                    "salary_inflation",
                    "attrition_multiplier",
                    "hire_dist",
                    "promo_bump_pct",
                    "backfill_delay",
                    "cost_per_hire_lakhs",
                    "promotion_cycle_months",
                    "recruiters",
                    "req_per_recruiter",
                    "offer_accept_rate",
                    "revenue_per_fte_lakh",
                    "enable_cascade",
                ]
                if k in trial
            },
        )
        hist = result["history"]
        final_df = result["final_df"]
        final_hc = int(hist["headcount"].iloc[-1])
        final_cost = float(hist["monthly_cost_cr"].iloc[-1])
        risk = float(final_df["attrition_risk_bucket"].isin(["High", "Critical"]).mean() * 100)
        cov = float(hist["cov_lakhs"].iloc[-1])
        unfilled = int(hist["unfilled_backlog"].iloc[-1])
        target = float(target_hc if target_hc is not None else final_hc)
        cost_cap = float(max_cost if max_cost is not None else max(final_cost, 1e-6))
        rows.append(
            {
                "trial": i,
                "planned_hires": trial["planned_hires_per_month"],
                "attrition_mult": trial["attrition_multiplier"],
                "promo_rate": trial["promotion_rate"],
                "inflation": trial["salary_inflation"],
                "recruiters": trial["recruiters"],
                "final_hc": final_hc,
                "final_cost": final_cost,
                "risk_pct": risk,
                "cov": cov,
                "unfilled": unfilled,
                "score": abs(final_hc - target) + (final_cost / cost_cap) * 10,
            }
        )
    res_df = pd.DataFrame(rows)
    pareto_df = is_pareto_efficient(res_df)
    return {"results": res_df, "pareto": pareto_df, "seed": int(seed)}


def cheapest_pareto_hitting_target(pareto_df: pd.DataFrame, target_hc: float):
    feasible = pareto_df[pareto_df["final_hc"] >= target_hc].sort_values("final_cost")
    if feasible.empty:
        return None
    return feasible.iloc[0]
