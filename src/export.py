"""CSV / PNG / zip export helpers."""

from __future__ import annotations

import io
import zipfile

import pandas as pd


def dataframe_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


def figure_png_bytes(fig) -> bytes:
    return fig.to_image(format="png", scale=2)


def report_bundle_bytes(
    trajectory: pd.DataFrame,
    comparison: pd.DataFrame,
    figures: dict | None = None,
) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("simulation_trajectory.csv", trajectory.to_csv(index=False))
        zf.writestr("scenario_comparison.csv", comparison.to_csv(index=False))
        if figures:
            for name, fig in figures.items():
                try:
                    zf.writestr(f"{name}.png", figure_png_bytes(fig))
                except Exception:
                    zf.writestr(f"{name}.html", fig.to_html(include_plotlyjs="cdn"))
    return buffer.getvalue()
