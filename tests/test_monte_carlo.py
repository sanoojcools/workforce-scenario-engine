import time

from src.constants import MONTE_CARLO_RUNS
from src.data_generator import generate_demo_data
from src.monte_carlo import run_monte_carlo


def test_monte_carlo_speed_and_invariants(status_quo_params):
    df = generate_demo_data(n=500, random_seed=42)
    t0 = time.perf_counter()
    result = run_monte_carlo(df, status_quo_params, n_runs=MONTE_CARLO_RUNS, seed=42)
    elapsed = time.perf_counter() - t0
    assert elapsed < 10.0, f"Monte Carlo 1000 runs took {elapsed:.2f}s"
    assert result["n_runs"] == 1000
    assert len(result["runs"]) == 1000
    fan = result["fan"]
    assert list(fan["month"]) == list(range(1, 13))
    assert (fan["hc_p10"] <= fan["hc_p50"]).all()
    assert (fan["hc_p50"] <= fan["hc_p90"]).all()
    assert result["runs"]["final_headcount"].min() > 0
    assert result["elapsed_seconds"] < 10.0


def test_monte_carlo_is_seed_reproducible(demo_df, status_quo_params):
    a = run_monte_carlo(demo_df, status_quo_params, n_runs=25, seed=11)
    b = run_monte_carlo(demo_df, status_quo_params, n_runs=25, seed=11)
    c = run_monte_carlo(demo_df, status_quo_params, n_runs=25, seed=12)
    assert a["runs"].equals(b["runs"])
    assert a["fan"].equals(b["fan"])
    assert not a["runs"]["final_headcount"].equals(c["runs"]["final_headcount"])
