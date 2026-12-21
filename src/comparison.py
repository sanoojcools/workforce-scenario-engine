"""Baseline vs selected scenario comparison."""

from __future__ import annotations

import pandas as pd


def scenario_kpis(hist: pd.DataFrame, baseline_headcount: int) -> dict:
    last = hist.iloc[-1]
    return {
        "headcount": int(last["headcount"]),
        "headcount_delta_vs_start": int(last["headcount"] - baseline_headcount),
        "effective_headcount": float(last["effective_headcount"]),
        "monthly_cost_cr": float(last["monthly_cost_cr"]),
        "annual_payroll_cr": float(last["annual_payroll_cr"]),
        "unfilled_backlog": int(last["unfilled_backlog"]),
        "cov_lakhs": float(last["cov_lakhs"]),
    }


def comparison_table(baseline_kpis: dict, selected_kpis: dict) -> pd.DataFrame:
    rows = [
        ("Headcount", "headcount", "{:.0f}"),
        ("Effective HC", "effective_headcount", "{:.1f}"),
        ("Monthly Cost (₹ Cr/mo)", "monthly_cost_cr", "{:.2f}"),
        ("Annual Payroll (₹ Cr/yr)", "annual_payroll_cr", "{:.2f}"),
        ("Unfilled Backlog", "unfilled_backlog", "{:.0f}"),
        ("Cost of Vacancy (₹ L)", "cov_lakhs", "{:.0f}"),
    ]
    records = []
    for label, key, fmt in rows:
        base = baseline_kpis[key]
        selected = selected_kpis[key]
        records.append(
            {
                "Metric": label,
                "Baseline": fmt.format(base),
                "Selected Scenario": fmt.format(selected),
                "Delta": fmt.format(selected - base),
            }
        )
    return pd.DataFrame(records)
