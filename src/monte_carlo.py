"""Vectorized-enough Monte Carlo: numpy simulator, seeded child streams."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd

from src.constants import DEFAULT_SEED, MONTE_CARLO_RUNS, SIMULATION_MONTHS
from src.simulator import simulate_metrics_only, state_from_frame


def _clip_int(value, low, high=None):
    out = int(round(value))
    out = max(low, out)
    if high is not None:
        out = min(high, out)
    return out


def run_monte_carlo(
    baseline_df: pd.DataFrame,
    params: dict[str, Any],
    n_runs: int = MONTE_CARLO_RUNS,
    seed: int = DEFAULT_SEED,
    restructuring: dict | None = None,
) -> dict[str, Any]:
    """Run n_runs stochastic scenarios and return percentile fans.

    Parameter uncertainty (seeded):
      planned hires ~ N(plan, 2)
      attrition multiplier ~ N(mult, 0.15)
      offer accept rate ~ N(rate, 0.10) clipped to [0.3, 1.0]
      recruiters ~ N(recruiters, 1)
    Each run also draws attrition/hiring from its own child seed.
    """
    parent = np.random.default_rng(int(seed))
    n_runs = int(n_runs)
    months = SIMULATION_MONTHS
    hc = np.zeros((n_runs, months), dtype=float)
    cost = np.zeros((n_runs, months), dtype=float)
    records = []
    baseline_state = state_from_frame(baseline_df)

    t0 = time.perf_counter()
    for i in range(n_runs):
        child_seed = int(parent.integers(0, 2**31 - 1))
        draw = np.random.default_rng(child_seed)
        run_params = dict(params)
        run_params["planned_hires_per_month"] = _clip_int(
            draw.normal(params["planned_hires_per_month"], 2.0), 0, 50
        )
        run_params["attrition_multiplier"] = float(
            np.clip(draw.normal(params["attrition_multiplier"], 0.15), 0.4, 2.0)
        )
        run_params["offer_accept_rate"] = float(
            np.clip(draw.normal(params["offer_accept_rate"], 0.10), 0.3, 1.0)
        )
        run_params["recruiters"] = _clip_int(
            draw.normal(params["recruiters"], 1.0), 1, 20
        )
        metrics = simulate_metrics_only(
            baseline_df,
            seed=child_seed,
            initial_state=baseline_state,
            restructuring=restructuring,
            **{
                k: run_params[k]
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
                if k in run_params
            },
        )
        hc[i] = metrics["headcount"]
        cost[i] = metrics["monthly_cost_cr"]
        records.append(
            {
                "run": i,
                "final_headcount": metrics["final_headcount"],
                "final_cost": metrics["final_cost"],
                "final_annual_payroll_cr": metrics["final_annual_payroll_cr"],
                "cov": metrics["cov"],
                "unfilled": metrics["final_unfilled"],
            }
        )
    elapsed = time.perf_counter() - t0
    mc_df = pd.DataFrame(records)
    months_axis = np.arange(1, months + 1)
    fan = pd.DataFrame(
        {
            "month": months_axis,
            "hc_p10": np.percentile(hc, 10, axis=0),
            "hc_p50": np.percentile(hc, 50, axis=0),
            "hc_p90": np.percentile(hc, 90, axis=0),
            "cost_p10": np.percentile(cost, 10, axis=0),
            "cost_p50": np.percentile(cost, 50, axis=0),
            "cost_p90": np.percentile(cost, 90, axis=0),
        }
    )
    return {
        "runs": mc_df,
        "fan": fan,
        "elapsed_seconds": float(elapsed),
        "n_runs": n_runs,
        "seed": int(seed),
        "headcount_paths": hc,
        "cost_paths": cost,
    }
