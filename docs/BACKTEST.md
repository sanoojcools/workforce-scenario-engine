# What was tested against real companies

**Question.** If you plan next year using last year's attrition, how wrong will you be?

**Data.** Published yearly voluntary attrition for IT services at Infosys, TCS, HCLTech and Wipro, March 2021 to March 2026. The numbers and their sources are in [`data/public_attrition.csv`](../data/public_attrition.csv). That gives 17 year-to-year changes. Run it yourself with `python -m src.backtest`.

**Result.**

| Measure | Result |
|---|---|
| Average miss from assuming "same as last year" | 4.4 points |
| Average miss in the two calm years, 2025 and 2026 | 0.9 points |
| Times the real figure landed inside the engine's 80% range | 13 of 17 (76%) |

Each company's range was set using only the other three companies, so no company marked its own homework.

**What it changed.** The engine's default uncertainty on attrition is this measured spread (0.39 on a log scale), not a number someone picked. At 18% attrition that means 8 years in 10 fall between about 11% and 30%.

**Where it failed.** All four misses came in the 2022 hiring boom and the 2024 slowdown, at Infosys and TCS. The range does not see a boom or a crash coming.

**What this does not prove**

- It tests one input, attrition. It does not prove the headcount, cost or plan results.
- Seventeen changes are not seventeen independent tests. The four companies rose and fell together.
- These are very large IT firms. A 300-person company will swing more.
- Definitions differ a little between companies.

The stronger test is your own history: start the engine from a roster of a year ago and compare the answer with what happened. No company's private data is used or stored in this project.
