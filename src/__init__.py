"""Workforce Scenario Engine core package."""

from src.attrition_model import compute_attrition_probability
from src.constants import DEFAULT_SEED, MAX_UPLOAD_MB, MONTE_CARLO_RUNS, REQUIRED_COLS
from src.data_generator import generate_demo_data
from src.monte_carlo import run_monte_carlo
from src.pareto import run_pareto_search
from src.presets import PRESETS, apply_preset_values
from src.simulator import WorkforceSimulator, hiring_capacity, run_scenario
from src.validation import CsvValidationError, validate_csv

__all__ = [
    "DEFAULT_SEED",
    "MAX_UPLOAD_MB",
    "MONTE_CARLO_RUNS",
    "PRESETS",
    "REQUIRED_COLS",
    "CsvValidationError",
    "WorkforceSimulator",
    "apply_preset_values",
    "compute_attrition_probability",
    "generate_demo_data",
    "hiring_capacity",
    "run_monte_carlo",
    "run_pareto_search",
    "run_scenario",
    "validate_csv",
]
