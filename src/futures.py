"""Many possible years. The same futures are replayed for every plan, so plans compete fairly."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.constants import SIMULATION_MONTHS
from src.plan import Plan, World
from src.simulator import COLUMNS, Roster, simulate


@dataclass(frozen=True)
class Uncertainty:
    """How wrong our inputs might be. Attrition default comes from docs/BACKTEST.md."""

    attrition_spread: float = 0.39
    recruiter_output_spread: float = 0.15
    accept_rate_sd: float = 0.05
    dropout_rate_sd: float = 0.05


def draw_worlds(world: World, n: int, seed: int, unsure: Uncertainty) -> list[tuple[World, int]]:
    rng = np.random.default_rng([int(seed), 99])
    z = rng.standard_normal((int(n), 4))
    seeds = rng.integers(0, 2**31 - 1, size=int(n))
    worlds = []
    for row, child in zip(z, seeds):
        factor = float(np.exp(unsure.attrition_spread * row[0]))
        first = world.first_year_attrition
        if first is not None:
            # Scale the yearly hazard, so the share stays below 100%.
            first = float(1.0 - (1.0 - first) ** factor)
        worlds.append(
            (
                world.with_(
                    annual_attrition=world.annual_attrition * factor,
                    first_year_attrition=first,
                    offers_per_recruiter=world.offers_per_recruiter
                    * float(np.exp(unsure.recruiter_output_spread * row[1])),
                    offer_accept_rate=float(
                        np.clip(world.offer_accept_rate + unsure.accept_rate_sd * row[2], 0, 1)
                    ),
                    offer_dropout_rate=float(
                        np.clip(world.offer_dropout_rate + unsure.dropout_rate_sd * row[3], 0, 0.95)
                    ),
                ),
                int(child),
            )
        )
    return worlds


def run_futures(roster: Roster, plan: Plan, worlds, months: int = SIMULATION_MONTHS) -> dict:
    """Return {column: array of shape (futures, months)}."""
    out = {name: np.zeros((len(worlds), months)) for name in COLUMNS}
    for i, (world, seed) in enumerate(worlds):
        year = simulate(roster, plan, world, seed, months)
        for name in COLUMNS:
            out[name][i] = year[name]
    return out


def bands(paths: np.ndarray) -> pd.DataFrame:
    low, mid, high = np.percentile(paths, [10, 50, 90], axis=0)
    return pd.DataFrame(
        {"month": np.arange(1, paths.shape[1] + 1), "low": low, "mid": mid, "high": high}
    )


def chance_of_reaching(paths: np.ndarray, target: float, by_month: int) -> float:
    """Share of futures with at least the target headcount at the end of that month."""
    return float(np.mean(paths[:, int(by_month) - 1] >= target))
