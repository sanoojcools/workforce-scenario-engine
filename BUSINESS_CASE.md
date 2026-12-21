# Business Case — Workforce Scenario Engine

## Problem

1. Headcount models are rebuilt as single-point estimates whenever Finance asks for a what-if. They rarely show a confidence band.
2. Hiring plans are often unconstrained: a target such as "hire 120 in 90 days" can exceed recruiter capacity, but the gap is invisible until offers slip.
3. Retention budgets are frequently allocated without an explicit save-rate and cost-of-vacancy calculation.
4. Scenario planning is usually three hand-built cases rather than a searchable set of feasible plans.

The result is weak board confidence, vacancy cost, and regrettable attrition.

## Solution: three engines, one simulator

**Engine 1 — Weibull survival attrition**
- 12-month leave probability from Weibull survival, adjusted with documented Cox-style hazard ratios.
- Factors: performance, tenure band, department, level, compa-ratio, promotion readiness.
- Gender is not used.
- Output: ranked flight risk, regrettable flag, retention ROI.

**Engine 2 — Talent supply chain**
- Monthly hiring capacity = `floor(recruiters × reqs per recruiter × offer accept rate)`.
- Unfilled demand carries forward as open backlog.
- Cost of vacancy accrues while roles remain open.
- Output: backlog trajectory, effective (ramped) headcount, annual payroll and monthly run-rate.

**Engine 3 — Pareto search + Monte Carlo**
- Seeded Pareto trials over hires, attrition, promotion, inflation, and recruiters.
- 1,000-run Monte Carlo with a P10/P50/P90 headcount fan.
- Executive presets (Status Quo / Growth / Cost Optimization) plus a side-by-side comparison table.

## Decision value

- See whether a plan is feasible before the hiring year starts.
- Separate annual payroll (₹ Cr/yr) from monthly run-rate (₹ Cr/mo).
- Replace a point estimate with a seeded fan chart.
- Export the trajectory and comparison for a leadership review.

## Differentiation

- Finance planning suites are typically deterministic and do not model recruiter throughput or survival attrition.
- People-analytics tools are often descriptive rather than capacity-constrained simulators.
- This project is HR-native, probabilistic, open source, and reproducible from a seed.

## Built by

Sanuj Krishnan, HR leader and Work Engineering builder. The product connects people strategy with auditable workforce math.

## License

MIT
