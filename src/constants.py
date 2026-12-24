"""Every starting assumption in one place. Anything a user can change in the app is only a default."""

from __future__ import annotations

SIMULATION_MONTHS = 12
DEFAULT_SEED = 42
MAX_UPLOAD_MB = 10
MAX_ROSTER_ROWS = 20_000
MIN_GROUP_SIZE = 10

LAKHS_PER_CRORE = 100.0
MONTHS_PER_YEAR = 12.0

REQUIRED_COLS = [
    "level",
    "department",
    "tenure_months",
    "performance_rating",
    "salary_lakhs",
    "promotion_readiness",
]

LEVELS = ["L3", "L4", "L5", "L6", "L7", "L8"]
# Used only when a roster has nobody at a level. Otherwise the roster's own median pay is used.
FALLBACK_SALARY_LAKHS = {"L3": 12.0, "L4": 22.0, "L5": 40.0, "L6": 70.0, "L7": 100.0, "L8": 200.0}
# Months for a new joiner to reach full output. Assumption.
RAMP_MONTHS_BY_LEVEL = {"L3": 1.5, "L4": 2.0, "L5": 3.0, "L6": 4.0, "L7": 6.0, "L8": 8.0}

PERFORMANCE_RATINGS = ["LE (Low)", "ME (Meets)", "EE (Exceeds)", "GE (Greatly Exceeds)"]
PROMOTION_READINESS = ["Not Ready", "Ready Now", "Ready 1-2Y", "Ready 2+Y"]
DEPARTMENTS = ["Engineering", "Finance", "HR", "Sales", "Product", "Operations"]

# How resignation risk is spread between groups. These are assumptions, not findings.
# They only move risk around: the total is always pinned to the attrition rate the user enters.
PERFORMANCE_RATIO = {
    "LE (Low)": 1.45,
    "ME (Meets)": 1.00,
    "EE (Exceeds)": 0.82,
    "GE (Greatly Exceeds)": 0.68,
}
READINESS_RATIO = {"Ready Now": 1.18, "Ready 1-2Y": 1.05, "Ready 2+Y": 1.00, "Not Ready": 1.00}
LONG_TENURE_MONTHS = 60
LONG_TENURE_RATIO = 0.70
UNDERPAID_BELOW = 0.85
UNDERPAID_RATIO = 1.25
OVERPAID_ABOVE = 1.20
OVERPAID_RATIO = 0.80

# Contagion: a department that loses at least this share of its people in a month sees
# more resignations the next month. Assumption, off by default.
CONTAGION_SHARE = 0.05
CONTAGION_RATIO = 1.40

STREAMLIT_DEMO_URL = "https://sanoojcools-workforce-scenario-engine-app-2lrssf.streamlit.app"
GITHUB_REPO_URL = "https://github.com/sanoojcools/workforce-scenario-engine"
