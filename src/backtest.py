"""How far does attrition move from one year to the next? Measured on published company numbers.

This tests one input, not the whole engine. See docs/BACKTEST.md.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data" / "public_attrition.csv"
Z80 = 1.2816  # half-width of an 80% range, in standard deviations


def load() -> pd.DataFrame:
    return pd.read_csv(DATA).sort_values(["company", "year_ending_march"], ignore_index=True)


def year_pairs(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    by_company = out.groupby("company")
    out["last_year_pct"] = by_company["attrition_pct"].shift()
    consecutive = by_company["year_ending_march"].diff() == 1
    out = out[consecutive].reset_index(drop=True)
    out["log_change"] = np.log(out["attrition_pct"] / out["last_year_pct"])
    return out


def spread(pairs: pd.DataFrame) -> float:
    """Typical size of a year's move around 'same as last year', on a log scale."""
    return float(np.sqrt(np.mean(np.square(pairs["log_change"]))))


def run() -> dict:
    pairs = year_pairs(load())
    ranges = []
    for company, rows in pairs.groupby("company"):
        # The range for a company is set only from the other companies.
        width = Z80 * spread(pairs[pairs["company"] != company])
        ranges.append(
            rows.assign(
                low_pct=rows["last_year_pct"] * np.exp(-width),
                high_pct=rows["last_year_pct"] * np.exp(width),
            )
        )
    table = pd.concat(ranges, ignore_index=True)
    table["inside"] = table["attrition_pct"].between(table["low_pct"], table["high_pct"])
    calm = table["year_ending_march"] >= 2025
    return {
        "table": table,
        "pairs": len(table),
        "companies": int(table["company"].nunique()),
        "spread": spread(pairs),
        "inside": int(table["inside"].sum()),
        "average_miss_points": float((table["attrition_pct"] - table["last_year_pct"]).abs().mean()),
        "calm_miss_points": float(
            (table["attrition_pct"] - table["last_year_pct"]).abs()[calm].mean()
        ),
        "spread_calm": spread(pairs[pairs["year_ending_march"] >= 2025]),
    }


if __name__ == "__main__":
    result = run()
    print(result["table"].drop(columns=["source", "headcount"]).round(2).to_string(index=False))
    print({k: v for k, v in result.items() if k != "table"})
