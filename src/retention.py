"""Retention ROI math used by the executive UI."""

from __future__ import annotations

import pandas as pd


def select_retention_target(final_df: pd.DataFrame, target_group: str) -> pd.DataFrame:
    if target_group == "High+Critical Regrettable":
        return final_df[
            final_df["attrition_risk_bucket"].isin(["High", "Critical"])
            & final_df["is_regrettable"]
        ]
    if target_group == "Critical Only":
        return final_df[final_df["attrition_risk_bucket"] == "Critical"]
    if target_group == "Ready Now High Risk":
        return final_df[
            (final_df["promotion_readiness"] == "Ready Now")
            & final_df["attrition_risk_bucket"].isin(["High", "Critical"])
        ]
    return final_df[final_df["attrition_risk_bucket"].isin(["High", "Critical"])]


def retention_roi(
    target_df: pd.DataFrame,
    bonus_pool_lakh: float,
    uplift: float,
    revenue_per_fte_lakh: float,
    cov_months: float = 2.5,
) -> dict:
    eligible = int(len(target_df))
    avg_cov = float(revenue_per_fte_lakh) * float(cov_months)
    mean_p = float(target_df["attrition_probability"].mean()) if eligible else 0.0
    expected_saves = eligible * mean_p * float(uplift)
    cost = eligible * float(bonus_pool_lakh)
    saved_cov = expected_saves * avg_cov
    roi = ((saved_cov - cost) / cost * 100.0) if cost > 0 else 0.0
    return {
        "eligible": eligible,
        "expected_saves": expected_saves,
        "cost_lakhs": cost,
        "saved_cov_lakhs": saved_cov,
        "net_lakhs": saved_cov - cost,
        "roi_pct": roi,
        "avg_cov_lakhs": avg_cov,
    }
