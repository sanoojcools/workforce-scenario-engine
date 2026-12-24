from src.data_generator import generate_demo_data
from src.futures import Uncertainty, draw_worlds, run_futures
from src.plan import Plan, World
from src.simulator import Roster

CERTAIN = Uncertainty(0, 0, 0, 0)
ROSTER = Roster.from_frame(generate_demo_data(500, 42))
QUIET = Plan(growth_hires_per_month=0, promotion_rate=0.0)
CALM = World(joiners_in_pipeline=0, salary_inflation_pct=0.0)


def average(plan, world, column, n=60, unsure=CERTAIN, roster=ROSTER, seed=3):
    """Mean over futures of the yearly total."""
    runs = run_futures(roster, plan, draw_worlds(world, n, seed, unsure))
    return runs[column].sum(axis=1).mean()
