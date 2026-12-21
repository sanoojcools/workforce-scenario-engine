"""Shared constants for the Workforce Scenario Engine."""

from __future__ import annotations

MONTE_CARLO_RUNS = 1000
DEFAULT_SEED = 42
MAX_UPLOAD_MB = 10
SIMULATION_MONTHS = 12

REQUIRED_COLS = [
    "level",
    "department",
    "tenure_months",
    "performance_rating",
    "salary_lakhs",
    "promotion_readiness",
]

OPTIONAL_COLS = [
    "employee_id",
    "age",
    "gender",
    "revenue_per_fte_lakh",
    "manager_id",
]

LEVELS = ["L3", "L4", "L5", "L6", "L7", "L8"]
LEVEL_BASE_SALARY_LAKHS = {
    "L3": 12.0,
    "L4": 22.0,
    "L5": 40.0,
    "L6": 70.0,
    "L7": 100.0,
    "L8": 200.0,
}
RAMP_MONTHS_BY_LEVEL = {
    "L3": 1.5,
    "L4": 2.0,
    "L5": 3.0,
    "L6": 4.0,
    "L7": 6.0,
    "L8": 8.0,
}

PERFORMANCE_RATINGS = [
    "LE (Low)",
    "ME (Meets)",
    "EE (Exceeds)",
    "GE (Greatly Exceeds)",
]
PROMOTION_READINESS = ["Not Ready", "Ready Now", "Ready 1-2Y", "Ready 2+Y"]
DEPARTMENTS = ["Engineering", "Finance", "HR", "Sales", "Product", "Operations"]

# Weibull survival parameters (tenure in months).
# S(t) = exp(-(t / scale) ** shape)
# Calibrated so a median employee has ~12-14% base 12-month leave probability
# before Cox-style hazard ratios.
WEIBULL_SCALE_MONTHS = 72.0
WEIBULL_SHAPE = 1.15

# Documented Cox-style hazard ratios applied to the Weibull 12-month hazard.
PERF_HAZARD_RATIO = {
    "LE (Low)": 1.45,
    "ME (Meets)": 1.00,
    "EE (Exceeds)": 0.82,
    "GE (Greatly Exceeds)": 0.68,
}
READY_HAZARD_RATIO = {
    "Ready Now": 1.18,
    "Ready 1-2Y": 1.05,
    "Ready 2+Y": 1.00,
    "Not Ready": 1.00,
}

ATTRITION_P_MIN = 0.02
ATTRITION_P_MAX = 0.80

LAKHS_PER_CRORE = 100.0
MONTHS_PER_YEAR = 12.0

STREAMLIT_DEMO_URL = (
    "https://sanoojcools-workforce-scenario-engine-app-2lrssf.streamlit.app"
)
GITHUB_REPO_URL = "https://github.com/sanoojcools/workforce-scenario-engine"
