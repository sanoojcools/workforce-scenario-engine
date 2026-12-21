# Workforce Scenario Engine

Open-source 12-month workforce planner that tests whether a headcount plan is actually possible — not just a single-point Excel estimate.

**Built by Sanuj Krishnan, an HR leader and Work Engineering builder, for VCs, operators, and senior HR/CFO leaders.**

[![Streamlit](https://img.shields.io/badge/Built_with-Streamlit-FF4B4B)](https://streamlit.io)
[![Monte Carlo](https://img.shields.io/badge/Engine-Monte_Carlo_1000_runs-blue)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)
[![CI](https://github.com/sanoojcools/workforce-scenario-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/sanoojcools/workforce-scenario-engine/actions/workflows/ci.yml)

Live demo: [https://sanoojcools-workforce-scenario-engine-app-2lrssf.streamlit.app](https://sanoojcools-workforce-scenario-engine-app-2lrssf.streamlit.app)

Streamlit Cloud public visibility is toggled in the owner's Streamlit Cloud settings. If the demo URL does not load, run the app locally.

---

## Why this exists

Headcount plans often ignore whether the organisation can survive attrition, hire through recruiter capacity, and pay the resulting payroll path. This engine simulates those constraints for 12 months, with a seeded Monte Carlo fan and a Pareto search over alternative plans.

## What the app actually does

- **Weibull survival + Cox-style hazard ratios** for annual attrition probability. Gender is not a model input.
- **Talent supply chain:** `capacity = floor(recruiters × reqs/recruiter × offer accept rate)`. Unfilled roles carry forward as open backlog.
- **Cost units:** annual payroll in ₹ Cr/yr and monthly run-rate in ₹ Cr/mo, with salary inflation compounding over the horizon.
- **Retention ROI optimizer** using flight-risk flags and a 2.5-month cost-of-vacancy assumption.
- **Pareto search** over seeded trials (min monthly cost, max headcount, min High/Critical risk).
- **Monte Carlo 1,000 runs** with a P10 / P50 / P90 headcount fan chart.
- **Executive presets:** Status Quo, Growth, Cost Optimization.
- **Side-by-side comparison** of Status Quo vs the selected scenario.
- **Assumptions & Methodology** panel with the exact equations.
- **CSV and PNG / zip export** of the trajectory, comparison table, and charts.
- **CSV upload validation** via `validate_csv()` and a 10 MB `MAX_UPLOAD_MB` limit.

The default landing view uses the feasible **Status Quo** preset on synthetic 500-person data, so the app does not open on an unexplained capacity-breach error.

## Demo in 30 seconds

1. Keep the synthetic demo 500 (no PII).
2. Click **Growth** or **Cost Optimization** and read the comparison table.
3. Lower Recruiters to 2 to create an explicit hiring-bottleneck stress test.
4. Open **Retention ROI**, then run **Monte Carlo 1000** to see the fan chart.
5. Export the trajectory CSV or report bundle.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
# open http://localhost:8501
```

```bash
python -m pytest -q
```

## CSV schema (optional upload)

Required: `level, department, tenure_months, performance_rating, salary_lakhs, promotion_readiness`

Optional: `age, gender, employee_id, revenue_per_fte_lakh`

`salary_lakhs` is annual CTC in lakhs. Uploads larger than 10 MB or missing required columns are rejected with a clear error.

## Reproducibility

Every generator, simulation, Monte Carlo, and Pareto search uses `numpy.random.default_rng(seed)`. Set the seed in the sidebar. The same seed, roster, and levers reproduce the same trajectory.

## Project layout

```
app.py                 Streamlit UI
src/                   simulation, survival, validation, Monte Carlo, Pareto
tests/                 pytest suite
.github/workflows/     CI
```

## About the builder

**Sanuj Krishnan** — HR leader and Work Engineering builder. This project connects people strategy, capacity math, and decision-grade simulation.

## License

MIT — see [LICENSE](LICENSE).
