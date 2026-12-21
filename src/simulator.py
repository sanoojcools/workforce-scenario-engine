"""Deterministic 12-month workforce simulator with supply-chain constraints."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.attrition_model import (
    compute_attrition_probability,
    dept_hazard_ratio_from_names,
    encode_levels,
    encode_perf,
    encode_ready,
    monthly_leave_probability,
    score_attrition_codes,
)
from src.constants import (
    DEFAULT_SEED,
    LAKHS_PER_CRORE,
    LEVEL_BASE_SALARY_LAKHS,
    LEVELS,
    MONTHS_PER_YEAR,
    PERFORMANCE_RATINGS,
    PROMOTION_READINESS,
    RAMP_MONTHS_BY_LEVEL,
    SIMULATION_MONTHS,
)

LEVEL_BASE_BY_CODE = np.array([LEVEL_BASE_SALARY_LAKHS[lvl] for lvl in LEVELS], dtype=float)
RAMP_BY_CODE = np.array([RAMP_MONTHS_BY_LEVEL[lvl] for lvl in LEVELS], dtype=float)
PERF_NAMES = np.array(PERFORMANCE_RATINGS, dtype=object)
READY_NAMES = np.array(PROMOTION_READINESS, dtype=object)
LEVEL_NAMES = np.array(LEVELS, dtype=object)


def hiring_capacity(recruiters, req_per_recruiter, offer_accept_rate) -> int:
    raw = float(recruiters) * float(req_per_recruiter) * float(offer_accept_rate)
    return int(raw) if raw > 0 else 0


def annual_payroll_cr(salary_lakhs) -> float:
    """Annual CTC in ₹ crore. salary_lakhs is annual pay in lakhs."""
    return float(np.sum(salary_lakhs)) / LAKHS_PER_CRORE


def monthly_run_rate_cr(salary_lakhs) -> float:
    return annual_payroll_cr(salary_lakhs) / MONTHS_PER_YEAR


def _normalize_hire_dist(hire_dist: dict | None) -> tuple[np.ndarray, np.ndarray]:
    dist = dict(hire_dist or {})
    codes = np.array([0, 1, 2, 3], dtype=np.int16)  # L3-L6
    weights = np.array(
        [float(dist.get(lvl, 0.0)) for lvl in ["L3", "L4", "L5", "L6"]], dtype=float
    )
    total = weights.sum()
    if total <= 0:
        weights = np.array([0.41, 0.33, 0.21, 0.05], dtype=float)
    else:
        weights = weights / total
    return codes, weights


def _ensure_feature_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "attrition_probability" not in out.columns:
        out = compute_attrition_probability(out)
    if "employee_id" not in out.columns:
        out["employee_id"] = [f"EMP_{i + 1:04d}" for i in range(len(out))]
    if "gender" not in out.columns:
        out["gender"] = "U"
    if "age" not in out.columns:
        out["age"] = 32
    if "promotion_readiness" not in out.columns:
        out["promotion_readiness"] = "Not Ready"
    if "department" not in out.columns:
        out["department"] = "Engineering"
    return out.reset_index(drop=True)


@dataclass
class WorkforceState:
    employee_id: np.ndarray
    level_code: np.ndarray
    department: np.ndarray
    dept_hr: np.ndarray
    tenure_months: np.ndarray
    perf_code: np.ndarray
    salary_lakhs: np.ndarray
    age: np.ndarray
    gender: np.ndarray
    ready_code: np.ndarray
    months_employed: np.ndarray

    @property
    def n(self) -> int:
        return int(self.salary_lakhs.size)

    def take(self, mask: np.ndarray) -> "WorkforceState":
        return WorkforceState(
            employee_id=self.employee_id[mask],
            level_code=self.level_code[mask],
            department=self.department[mask],
            dept_hr=self.dept_hr[mask],
            tenure_months=self.tenure_months[mask],
            perf_code=self.perf_code[mask],
            salary_lakhs=self.salary_lakhs[mask],
            age=self.age[mask],
            gender=self.gender[mask],
            ready_code=self.ready_code[mask],
            months_employed=self.months_employed[mask],
        )

    def append(self, other: "WorkforceState") -> "WorkforceState":
        if other.n == 0:
            return self
        if self.n == 0:
            return other
        return WorkforceState(
            employee_id=np.concatenate([self.employee_id, other.employee_id]),
            level_code=np.concatenate([self.level_code, other.level_code]),
            department=np.concatenate([self.department, other.department]),
            dept_hr=np.concatenate([self.dept_hr, other.dept_hr]),
            tenure_months=np.concatenate([self.tenure_months, other.tenure_months]),
            perf_code=np.concatenate([self.perf_code, other.perf_code]),
            salary_lakhs=np.concatenate([self.salary_lakhs, other.salary_lakhs]),
            age=np.concatenate([self.age, other.age]),
            gender=np.concatenate([self.gender, other.gender]),
            ready_code=np.concatenate([self.ready_code, other.ready_code]),
            months_employed=np.concatenate([self.months_employed, other.months_employed]),
        )

    def to_frame(self) -> pd.DataFrame:
        df = pd.DataFrame(
            {
                "employee_id": self.employee_id,
                "level": LEVEL_NAMES[self.level_code],
                "department": self.department,
                "tenure_months": self.tenure_months.astype(int),
                "performance_rating": PERF_NAMES[self.perf_code],
                "salary_lakhs": np.round(self.salary_lakhs, 4),
                "age": self.age.astype(int),
                "gender": self.gender,
                "promotion_readiness": READY_NAMES[self.ready_code],
            }
        )
        return compute_attrition_probability(df)


def state_from_frame(df: pd.DataFrame) -> WorkforceState:
    frame = _ensure_feature_columns(df)
    n = len(frame)
    department = frame["department"].astype(str).to_numpy()
    return WorkforceState(
        employee_id=frame["employee_id"].astype(str).to_numpy().copy(),
        level_code=encode_levels(frame["level"]).copy(),
        department=department.copy(),
        dept_hr=dept_hazard_ratio_from_names(department).copy(),
        tenure_months=frame["tenure_months"].astype(float).to_numpy().copy(),
        perf_code=encode_perf(frame["performance_rating"]).copy(),
        salary_lakhs=frame["salary_lakhs"].astype(float).to_numpy().copy(),
        age=pd.to_numeric(frame["age"], errors="coerce").fillna(32).to_numpy(dtype=float).copy(),
        gender=frame["gender"].astype(str).to_numpy().copy(),
        ready_code=encode_ready(frame["promotion_readiness"]).copy(),
        months_employed=np.full(n, 999, dtype=np.int16),
    )


def _empty_state() -> WorkforceState:
    return WorkforceState(
        employee_id=np.array([], dtype=object),
        level_code=np.array([], dtype=np.int16),
        department=np.array([], dtype=object),
        dept_hr=np.array([], dtype=float),
        tenure_months=np.array([], dtype=float),
        perf_code=np.array([], dtype=np.int16),
        salary_lakhs=np.array([], dtype=float),
        age=np.array([], dtype=float),
        gender=np.array([], dtype=object),
        ready_code=np.array([], dtype=np.int16),
        months_employed=np.array([], dtype=np.int16),
    )


def _effective_headcount(state: WorkforceState) -> float:
    if state.n == 0:
        return 0.0
    ramp = RAMP_BY_CODE[state.level_code]
    productivity = np.clip(state.months_employed / np.maximum(ramp, 1e-6), 0.0, 1.0)
    productivity = np.where(state.months_employed >= 999, 1.0, productivity)
    return float(productivity.sum())


def _select_target_indices(state: WorkforceState, cfg: dict, n: int, rng) -> np.ndarray:
    if state.n == 0 or n <= 0:
        return np.array([], dtype=int)
    eligible = np.ones(state.n, dtype=bool)
    protected_levels = set(cfg.get("protected_levels") or [])
    protected_depts = set(cfg.get("protected_depts") or [])
    if protected_levels:
        protected_codes = [LEVELS.index(lv) for lv in protected_levels if lv in LEVELS]
        eligible &= ~np.isin(state.level_code, protected_codes)
    if protected_depts:
        eligible &= ~np.isin(state.department, list(protected_depts))
    idx = np.flatnonzero(eligible)
    if idx.size == 0:
        return idx
    n = min(int(n), idx.size)
    criteria = cfg.get("criteria", "random")
    if criteria == "lifo":
        order = np.argsort(state.tenure_months[idx], kind="mergesort")
        return idx[order[:n]]
    if criteria == "performance":
        order = np.argsort(state.perf_code[idx], kind="mergesort")
        return idx[order[:n]]
    if criteria == "cost":
        order = np.argsort(-state.salary_lakhs[idx], kind="mergesort")
        return idx[order[:n]]
    if criteria == "level":
        order = np.argsort(-state.level_code[idx], kind="mergesort")
        return idx[order[:n]]
    chosen = rng.choice(idx, size=n, replace=False)
    return np.sort(chosen)


def _make_hires(
    n_hire: int,
    month: int,
    hire_codes: np.ndarray,
    hire_weights: np.ndarray,
    departments: np.ndarray,
    dept_hr_lookup: dict,
    salary_inflation: float,
    rng,
) -> WorkforceState:
    if n_hire <= 0:
        return _empty_state()
    level_code = rng.choice(hire_codes, n_hire, p=hire_weights).astype(np.int16)
    if departments.size == 0:
        departments = np.array(
            ["Engineering", "Finance", "HR", "Sales", "Product", "Operations"]
        )
    depts = rng.choice(departments, n_hire)
    dept_hr = np.fromiter(
        (dept_hr_lookup.get(str(d), 1.0) for d in depts), dtype=float, count=n_hire
    )
    inflation_factor = (1.0 + float(salary_inflation) / 100.0) ** (month / 12.0)
    salary = (
        LEVEL_BASE_BY_CODE[level_code] * rng.uniform(0.9, 1.1, n_hire) * inflation_factor
    )
    perf_code = rng.choice(np.array([1, 2, 0], dtype=np.int16), n_hire, p=[0.6, 0.3, 0.1])
    return WorkforceState(
        employee_id=np.array([f"HIRE_{month}_{i}" for i in range(n_hire)], dtype=object),
        level_code=level_code,
        department=depts.astype(object),
        dept_hr=dept_hr,
        tenure_months=rng.integers(1, 12, n_hire).astype(float),
        perf_code=perf_code.astype(np.int16),
        salary_lakhs=salary.astype(float),
        age=rng.integers(24, 34, n_hire).astype(float),
        gender=rng.choice(["M", "F", "NB"], n_hire, p=[0.60, 0.38, 0.02]).astype(object),
        ready_code=np.zeros(n_hire, dtype=np.int16),
        months_employed=np.zeros(n_hire, dtype=np.int16),
    )


def _promote(state: WorkforceState, promotion_rate, promo_bump_pct, rng):
    if state.n == 0 or promotion_rate <= 0:
        return state, 0
    # Ready Now=1, Ready 1-2Y=2; EE=2, GE=3; L8=5
    eligible = (
        ((state.ready_code == 1) | (state.ready_code == 2))
        & ((state.perf_code == 2) | (state.perf_code == 3))
        & (state.level_code != 5)
    )
    eligible_idx = np.flatnonzero(eligible)
    n_promote = int(len(eligible_idx) * float(promotion_rate))
    if n_promote <= 0 or eligible_idx.size == 0:
        return state, 0
    n_promote = min(n_promote, eligible_idx.size)
    chosen = rng.choice(eligible_idx, size=n_promote, replace=False)
    level_code = state.level_code.copy()
    salary = state.salary_lakhs.copy()
    ready = state.ready_code.copy()
    level_code[chosen] = np.minimum(level_code[chosen] + 1, 5)
    salary[chosen] = salary[chosen] * (1.0 + float(promo_bump_pct) / 100.0)
    ready[chosen] = 0
    promoted = WorkforceState(
        employee_id=state.employee_id,
        level_code=level_code,
        department=state.department,
        dept_hr=state.dept_hr,
        tenure_months=state.tenure_months,
        perf_code=state.perf_code,
        salary_lakhs=salary,
        age=state.age,
        gender=state.gender,
        ready_code=ready,
        months_employed=state.months_employed,
    )
    return promoted, int(n_promote)


HISTORY_COLUMNS = [
    "month",
    "headcount",
    "effective_headcount",
    "annual_payroll_cr",
    "monthly_run_rate_cr",
    "hire_cost_cr",
    "severance_cr",
    "monthly_cost_cr",
    "attrition",
    "hires",
    "planned_hires",
    "backfill_due",
    "demand",
    "hiring_capacity",
    "unfilled",
    "unfilled_backlog",
    "promotions",
    "restructure_exits",
    "cov_lakhs",
    "cov_month_lakhs",
]


def simulate(
    baseline_df: pd.DataFrame,
    planned_hires_per_month: int = 4,
    promotion_rate: float = 0.08,
    salary_inflation: float = 6.0,
    attrition_multiplier: float = 1.0,
    hire_dist: dict | None = None,
    promo_bump_pct: float = 12.0,
    backfill_delay: int = 1,
    cost_per_hire_lakhs: float = 2.0,
    promotion_cycle_months: int = 6,
    restructuring: dict | None = None,
    recruiters: int = 8,
    req_per_recruiter: int = 4,
    offer_accept_rate: float = 0.80,
    revenue_per_fte_lakh: float = 15.0,
    ramp_months_by_level: dict | None = None,
    enable_cascade: bool = False,
    seed: int = DEFAULT_SEED,
    months: int = SIMULATION_MONTHS,
    collect_final_frame: bool = True,
    initial_state: WorkforceState | None = None,
) -> dict[str, Any]:
    """Run one seeded scenario and return history plus optional final roster."""
    del ramp_months_by_level
    rng = np.random.default_rng(int(seed))
    state = initial_state if initial_state is not None else state_from_frame(baseline_df)
    # Copy arrays so cached baseline state is never mutated.
    state = WorkforceState(
        employee_id=state.employee_id.copy(),
        level_code=state.level_code.copy(),
        department=state.department.copy(),
        dept_hr=state.dept_hr.copy(),
        tenure_months=state.tenure_months.copy(),
        perf_code=state.perf_code.copy(),
        salary_lakhs=state.salary_lakhs.copy(),
        age=state.age.copy(),
        gender=state.gender.copy(),
        ready_code=state.ready_code.copy(),
        months_employed=state.months_employed.copy(),
    )
    hire_codes, hire_weights = _normalize_hire_dist(hire_dist)
    history = np.zeros((months, len(HISTORY_COLUMNS)), dtype=float)
    backfill_queue: dict[int, int] = {}
    open_backlog = 0
    total_severance = 0.0
    total_restructure = 0
    total_cov = 0.0
    team_exits_last_month: dict[str, int] = {}
    monthly_inflation = (1.0 + float(salary_inflation) / 100.0) ** (1.0 / 12.0)
    capacity = hiring_capacity(recruiters, req_per_recruiter, offer_accept_rate)
    dept_hr_lookup = {
        str(dept): float(hr)
        for dept, hr in zip(state.department, state.dept_hr)
    }
    for name in ["Engineering", "Finance", "HR", "Sales", "Product", "Operations"]:
        dept_hr_lookup.setdefault(
            name, float(dept_hazard_ratio_from_names([name])[0])
        )

    for month in range(1, months + 1):
        re_exits = 0
        re_sev = 0.0
        if (
            restructuring
            and restructuring.get("enabled")
            and restructuring.get("cut_count", 0) > 0
        ):
            spread = max(1, int(restructuring.get("spread_months", 1)))
            if month <= spread:
                monthly_cut = int(restructuring["cut_count"]) // spread
                if month == spread:
                    monthly_cut += int(restructuring["cut_count"]) % spread
                if monthly_cut > 0 and state.n > monthly_cut:
                    targets = _select_target_indices(state, restructuring, monthly_cut, rng)
                    if targets.size > 0:
                        re_exits = int(targets.size)
                        monthly_ctc_lakhs = state.salary_lakhs[targets].sum() / 12.0
                        re_sev = (
                            monthly_ctc_lakhs
                            * float(restructuring.get("severance_months", 0))
                            / LAKHS_PER_CRORE
                        )
                        total_severance += re_sev
                        total_restructure += re_exits
                        keep = np.ones(state.n, dtype=bool)
                        keep[targets] = False
                        state = state.take(keep)
                        if restructuring.get("backfill"):
                            due = month + int(backfill_delay)
                            backfill_queue[due] = backfill_queue.get(due, 0) + re_exits

        if state.n > 0:
            state.salary_lakhs *= monthly_inflation
            state.tenure_months += 1.0
            employed = state.months_employed
            state.months_employed = np.where(employed >= 999, employed, employed + 1).astype(
                np.int16
            )
            scored = score_attrition_codes(
                state.level_code,
                state.dept_hr,
                state.tenure_months,
                state.perf_code,
                state.salary_lakhs,
                state.ready_code,
            )
            monthly_p = monthly_leave_probability(
                scored["attrition_probability"], attrition_multiplier
            )
            if enable_cascade and month > 1:
                boosted = monthly_p.copy()
                for dept, exits in team_exits_last_month.items():
                    if exits > 2:
                        boosted = np.where(state.department == dept, boosted * 1.4, boosted)
                monthly_p = boosted
            monthly_p = np.clip(monthly_p, 0.0, 0.90)
            leaves = rng.random(state.n) < monthly_p
        else:
            leaves = np.array([], dtype=bool)

        n_leavers = int(leaves.sum()) if state.n else 0
        if enable_cascade:
            team_exits_last_month = {}
            if n_leavers:
                unique, counts = np.unique(state.department[leaves], return_counts=True)
                team_exits_last_month = {str(k): int(v) for k, v in zip(unique, counts)}
        if state.n:
            state = state.take(~leaves)

        if n_leavers > 0 and backfill_delay >= 0:
            due = month + int(backfill_delay)
            backfill_queue[due] = backfill_queue.get(due, 0) + n_leavers

        n_promote = 0
        cycle = max(1, int(promotion_cycle_months))
        if month % cycle == 0:
            state, n_promote = _promote(state, promotion_rate, promo_bump_pct, rng)

        backfill_due = int(backfill_queue.pop(month, 0))
        demand = int(planned_hires_per_month) + backfill_due + int(open_backlog)
        actual_hires = min(demand, capacity) if capacity > 0 else demand
        open_backlog = max(0, demand - actual_hires)
        cov_month = open_backlog * float(revenue_per_fte_lakh)
        total_cov += cov_month

        new_hires = _make_hires(
            actual_hires,
            month,
            hire_codes,
            hire_weights,
            state.department if state.n else np.array([], dtype=object),
            dept_hr_lookup,
            salary_inflation,
            rng,
        )
        state = state.append(new_hires)

        annual_cr = annual_payroll_cr(state.salary_lakhs)
        monthly_rr = annual_cr / MONTHS_PER_YEAR
        hire_cost_cr = actual_hires * float(cost_per_hire_lakhs) / LAKHS_PER_CRORE
        monthly_cost = monthly_rr + hire_cost_cr + re_sev
        history[month - 1] = [
            month,
            state.n,
            _effective_headcount(state),
            annual_cr,
            monthly_rr,
            hire_cost_cr,
            re_sev,
            monthly_cost,
            n_leavers,
            actual_hires,
            int(planned_hires_per_month),
            backfill_due,
            demand,
            capacity,
            open_backlog,
            open_backlog,
            n_promote,
            re_exits,
            total_cov,
            cov_month,
        ]

    if collect_final_frame:
        hist = pd.DataFrame(history, columns=HISTORY_COLUMNS)
        int_cols = [
            "month",
            "headcount",
            "attrition",
            "hires",
            "planned_hires",
            "backfill_due",
            "demand",
            "hiring_capacity",
            "unfilled",
            "unfilled_backlog",
            "promotions",
            "restructure_exits",
        ]
        hist[int_cols] = hist[int_cols].astype(int)
        final_df = state.to_frame()
    else:
        hist = pd.DataFrame()
        final_df = pd.DataFrame()
    return {
        "history": hist,
        "history_array": history,
        "final_df": final_df,
        "total_severance": float(total_severance),
        "total_restructure": int(total_restructure),
        "open_backlog": int(open_backlog),
        "total_cov_lakhs": float(total_cov),
        "hiring_capacity": int(capacity),
        "seed": int(seed),
    }


def simulate_metrics_only(
    baseline_df: pd.DataFrame,
    seed: int,
    initial_state: WorkforceState | None = None,
    **params,
) -> dict[str, Any]:
    """Fast path used by Monte Carlo and Pareto: skip final roster scoring."""
    result = simulate(
        baseline_df,
        seed=seed,
        collect_final_frame=False,
        initial_state=initial_state,
        **params,
    )
    hist_arr = result["history_array"]
    col = {name: i for i, name in enumerate(HISTORY_COLUMNS)}
    return {
        "headcount": hist_arr[:, col["headcount"]],
        "effective_headcount": hist_arr[:, col["effective_headcount"]],
        "monthly_cost_cr": hist_arr[:, col["monthly_cost_cr"]],
        "annual_payroll_cr": hist_arr[:, col["annual_payroll_cr"]],
        "unfilled_backlog": hist_arr[:, col["unfilled_backlog"]],
        "cov_lakhs": hist_arr[:, col["cov_lakhs"]],
        "final_headcount": float(hist_arr[-1, col["headcount"]]),
        "final_cost": float(hist_arr[-1, col["monthly_cost_cr"]]),
        "final_annual_payroll_cr": float(hist_arr[-1, col["annual_payroll_cr"]]),
        "final_unfilled": int(hist_arr[-1, col["unfilled_backlog"]]),
        "cov": float(hist_arr[-1, col["cov_lakhs"]]),
    }


class WorkforceSimulator:
    def __init__(self, baseline_df: pd.DataFrame, seed: int = DEFAULT_SEED):
        self.baseline = _ensure_feature_columns(baseline_df)
        self.months = SIMULATION_MONTHS
        self.seed = int(seed)

    def run_scenario(
        self,
        planned_hires_per_month,
        promotion_rate,
        salary_inflation,
        attrition_multiplier,
        hire_dist,
        promo_bump_pct,
        backfill_delay,
        cost_per_hire_lakhs,
        promotion_cycle_months,
        restructuring=None,
        recruiters=8,
        req_per_recruiter=4,
        offer_accept_rate=0.80,
        revenue_per_fte_lakh=15,
        ramp_months_by_level=None,
        enable_cascade=False,
        seed=None,
    ):
        result = simulate(
            self.baseline,
            planned_hires_per_month=planned_hires_per_month,
            promotion_rate=promotion_rate,
            salary_inflation=salary_inflation,
            attrition_multiplier=attrition_multiplier,
            hire_dist=hire_dist,
            promo_bump_pct=promo_bump_pct,
            backfill_delay=backfill_delay,
            cost_per_hire_lakhs=cost_per_hire_lakhs,
            promotion_cycle_months=promotion_cycle_months,
            restructuring=restructuring,
            recruiters=recruiters,
            req_per_recruiter=req_per_recruiter,
            offer_accept_rate=offer_accept_rate,
            revenue_per_fte_lakh=revenue_per_fte_lakh,
            ramp_months_by_level=ramp_months_by_level,
            enable_cascade=enable_cascade,
            seed=self.seed if seed is None else seed,
            months=self.months,
            collect_final_frame=True,
        )
        return (
            result["history"],
            result["final_df"],
            result["total_severance"],
            result["total_restructure"],
        )


def run_scenario(baseline_df: pd.DataFrame, seed: int = DEFAULT_SEED, **params):
    sim = WorkforceSimulator(baseline_df, seed=seed)
    return sim.run_scenario(**params)
