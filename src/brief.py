"""A one-page board brief as a single HTML file. Opens anywhere, prints cleanly, needs no internet."""

from __future__ import annotations

from datetime import date
from html import escape

import pandas as pd

from src.cfo import scripted_questions
from src.summary import one_line_why, verdict


def _chart(bands: pd.DataFrame, target: float, by_month: int) -> str:
    width, height, left, bottom = 680, 250, 46, 28
    low = min(bands["low"].min(), target)
    high = max(bands["high"].max(), target)
    pad = max(5.0, (high - low) * 0.08)
    low, high = low - pad, high + pad
    n = len(bands)

    def x(i):
        return left + (width - left - 12) * i / max(1, n - 1)

    def y(v):
        return 10 + (height - bottom - 10) * (1 - (v - low) / (high - low))

    top = " ".join(f"{x(i):.1f},{y(v):.1f}" for i, v in enumerate(bands["high"]))
    under = " ".join(f"{x(i):.1f},{y(v):.1f}" for i, v in reversed(list(enumerate(bands["low"]))))
    mid = " ".join(f"{x(i):.1f},{y(v):.1f}" for i, v in enumerate(bands["mid"]))
    labels = "".join(
        f'<text x="{x(i):.1f}" y="{height - 8}" text-anchor="middle">{m}</text>'
        for i, m in enumerate(bands["month"])
    )
    ticks = "".join(
        f'<text x="{left - 6}" y="{y(v) + 4:.1f}" text-anchor="end">{v:,.0f}</text>'
        f'<line x1="{left}" x2="{width - 12}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="#e3e7eb"/>'
        for v in [low + (high - low) * f for f in (0.1, 0.5, 0.9)]
    )
    return (
        f'<svg viewBox="0 0 {width} {height}" role="img" '
        f'aria-label="Headcount by month, with the range for 8 futures in 10">{ticks}'
        f'<polygon points="{top} {under}" fill="#1f6fb5" opacity="0.16"/>'
        f'<polyline points="{mid}" fill="none" stroke="#1f6fb5" stroke-width="2.5"/>'
        f'<line x1="{left}" x2="{width - 12}" y1="{y(target):.1f}" y2="{y(target):.1f}" '
        f'stroke="#c2410c" stroke-dasharray="6 4" stroke-width="1.5"/>'
        f'<circle cx="{x(by_month - 1):.1f}" cy="{y(target):.1f}" r="5" fill="#c2410c"/>{labels}</svg>'
    )


def _table(df: pd.DataFrame) -> str:
    head = "".join(f"<th>{escape(str(c))}</th>" for c in df.columns)
    rows = "".join(
        "<tr>" + "".join(f"<td>{escape(str(v))}</td>" for v in row) + "</tr>"
        for row in df.itertuples(index=False)
    )
    return f"<table><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table>"


def board_brief(s: dict, bands: pd.DataFrame, blockers=None, comparison=None, sample=True) -> str:
    cards = [
        ("Chance of reaching target", f"{s['chance']:.0%}"),
        (f"Typical headcount, month {s['by_month']}", f"{s['headcount_typical']:,.0f}"),
        ("People cost, 12 months", f"₹{s['cost_cr']:,.0f} Cr"),
        ("Net loss from empty seats", f"₹{s['net_lost_cr']:,.1f} Cr"),
    ]
    tiles = "".join(f"<div><b>{escape(v)}</b><span>{escape(k)}</span></div>" for k, v in cards)
    questions = "".join(
        f"<li><b>{escape(q['question'])}</b> {escape(q['because'])}</li>"
        for q in scripted_questions(s)[:3]
    )
    parts = [f"<h2>Headcount, with the range for 8 futures in 10</h2>{_chart(bands, s['target'], s['by_month'])}"]
    if blockers is not None and len(blockers):
        parts.append("<h2>What is in the way</h2>" + _table(blockers))
    if comparison is not None and len(comparison):
        parts.append("<h2>The options side by side</h2>" + _table(comparison))
    note = "Sample data: this is a made-up company. " if sample else ""
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Workforce plan brief</title><style>
body{{font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif;color:#1c2733;max-width:760px;margin:32px auto;padding:0 20px}}
h1{{font-size:25px;line-height:1.25;margin:0 0 6px}}h2{{font-size:16px;margin:26px 0 8px}}
.why{{color:#475569;margin:0 0 18px}}.tiles{{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px}}
.tiles div{{border:1px solid #d9dfe5;border-radius:8px;padding:12px}}.tiles b{{display:block;font-size:22px}}
.tiles span{{color:#475569;font-size:13px}}svg{{width:100%;height:auto;font-size:11px;fill:#475569}}
table{{border-collapse:collapse;width:100%;font-size:14px}}th,td{{text-align:left;padding:6px 8px;border-bottom:1px solid #e3e7eb}}
li{{margin:0 0 8px}}footer{{margin-top:26px;color:#475569;font-size:12px}}@media print{{body{{margin:0 auto}}}}
</style></head><body><h1>{escape(verdict(s))}</h1><p class="why">{escape(one_line_why(s))}</p>
<div class="tiles">{tiles}</div>{''.join(parts)}<h2>Questions to be ready for</h2><ol>{questions}</ol>
<footer>{note}Prepared {date.today():%d %B %Y} from {s['futures']} simulated futures. Assumes {s['annual_attrition']:.0%} yearly
attrition and {s['notice_months']} months' notice. A planning aid, not a forecast to be held to.</footer></body></html>"""
