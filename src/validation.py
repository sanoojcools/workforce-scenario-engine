"""CSV upload validation, including MAX_UPLOAD_MB enforcement."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.constants import (
    LEVELS,
    MAX_ROSTER_ROWS,
    MAX_UPLOAD_MB,
    PERFORMANCE_RATINGS,
    PROMOTION_READINESS,
    REQUIRED_COLS,
)

ALLOWED = {
    "level": LEVELS,
    "performance_rating": PERFORMANCE_RATINGS,
    "promotion_readiness": PROMOTION_READINESS,
}


class CsvValidationError(ValueError):
    """User-facing CSV validation failure."""


def _read_bytes(source: Any) -> tuple[bytes, str]:
    if source is None:
        raise CsvValidationError("No CSV file was provided.")

    name = getattr(source, "name", "upload.csv")

    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise CsvValidationError(f"CSV file not found: {path}")
        data = path.read_bytes()
        return data, path.name

    if isinstance(source, (bytes, bytearray)):
        return bytes(source), str(name)

    if hasattr(source, "getvalue"):
        raw = source.getvalue()
        data = raw.encode("utf-8") if isinstance(raw, str) else bytes(raw)
        return data, str(name)

    if hasattr(source, "read"):
        raw = source.read()
        data = raw.encode("utf-8") if isinstance(raw, str) else bytes(raw)
        if hasattr(source, "seek"):
            try:
                source.seek(0)
            except Exception:
                pass
        return data, str(name)

    raise CsvValidationError("Unsupported CSV source. Upload a .csv file.")


def validate_csv(source: Any, max_upload_mb: float = MAX_UPLOAD_MB) -> pd.DataFrame:
    """Validate size, parse CSV, and enforce the required workforce schema.

    Raises CsvValidationError with a clear message suitable for the UI.
    """
    data, name = _read_bytes(source)
    size_mb = len(data) / (1024 * 1024)
    if size_mb > float(max_upload_mb):
        raise CsvValidationError(
            f"{name} is {size_mb:.2f} MB, which exceeds the {max_upload_mb:.0f} MB upload limit."
        )
    if len(data) == 0:
        raise CsvValidationError("The uploaded CSV is empty.")

    try:
        df = pd.read_csv(io.BytesIO(data))
    except Exception as exc:
        raise CsvValidationError(f"Could not parse CSV: {exc}") from exc

    if df.empty:
        raise CsvValidationError("The uploaded CSV has a header but no employee rows.")

    if len(df) > MAX_ROSTER_ROWS:
        raise CsvValidationError(f"The CSV has {len(df):,} rows. The limit is {MAX_ROSTER_ROWS:,}.")

    missing = [col for col in REQUIRED_COLS if col not in df.columns]
    if missing:
        raise CsvValidationError(
            "CSV is missing required columns: "
            + ", ".join(missing)
            + ". Required: "
            + ", ".join(REQUIRED_COLS)
        )

    numeric_cols = ["tenure_months", "salary_lakhs"]
    for col in numeric_cols:
        converted = pd.to_numeric(df[col], errors="coerce")
        if converted.isna().any() or np.isinf(converted).any():
            raise CsvValidationError(
                f"Column '{col}' must be numeric for every row."
            )
        df[col] = converted

    if (df["salary_lakhs"] <= 0).any():
        raise CsvValidationError("salary_lakhs must be above zero for every row.")
    if (df["tenure_months"] < 0).any():
        raise CsvValidationError("tenure_months cannot be negative.")

    for col in ["level", "department", "performance_rating", "promotion_readiness"]:
        if df[col].isna().any() or (df[col].astype(str).str.strip() == "").any():
            raise CsvValidationError(f"Column '{col}' contains empty values.")
        df[col] = df[col].astype(str).str.strip()

    for col, allowed in ALLOWED.items():
        # Guessing what an unknown label means would quietly change the answer, so stop instead.
        unknown = sorted(set(df[col]) - set(allowed))
        if unknown:
            raise CsvValidationError(
                f"Column '{col}' has values this tool does not know: {', '.join(unknown[:3])}. "
                f"Allowed: {', '.join(allowed)}."
            )

    # Names, IDs, gender, age and anything else in the file are dropped here and never used.
    return df[REQUIRED_COLS].reset_index(drop=True)
