import io

import pandas as pd
import pytest

from src.constants import MAX_UPLOAD_MB, REQUIRED_COLS
from src.validation import CsvValidationError, validate_csv


def _valid_csv_bytes():
    df = pd.DataFrame(
        {
            "level": ["L4", "L5"],
            "department": ["Engineering", "Sales"],
            "tenure_months": [12, 24],
            "performance_rating": ["ME (Meets)", "EE (Exceeds)"],
            "salary_lakhs": [22.0, 40.0],
            "promotion_readiness": ["Not Ready", "Ready Now"],
        }
    )
    return df.to_csv(index=False).encode("utf-8")


def test_validate_csv_accepts_required_schema():
    out = validate_csv(_valid_csv_bytes())
    assert list(out.columns[:6])
    for col in REQUIRED_COLS:
        assert col in out.columns
    assert len(out) == 2


def test_validate_csv_missing_columns():
    raw = b"level,department\nL4,Sales\n"
    with pytest.raises(CsvValidationError, match="missing required columns"):
        validate_csv(raw)


def test_validate_csv_enforces_max_upload_mb():
    oversized = b"x" * (MAX_UPLOAD_MB * 1024 * 1024 + 10)
    with pytest.raises(CsvValidationError, match="exceeds"):
        validate_csv(oversized, max_upload_mb=MAX_UPLOAD_MB)


def test_validate_csv_rejects_non_numeric_salary():
    df = pd.DataFrame(
        {
            "level": ["L4"],
            "department": ["HR"],
            "tenure_months": [10],
            "performance_rating": ["ME (Meets)"],
            "salary_lakhs": ["not-a-number"],
            "promotion_readiness": ["Not Ready"],
        }
    )
    with pytest.raises(CsvValidationError, match="salary_lakhs"):
        validate_csv(df.to_csv(index=False).encode("utf-8"))


def test_validate_csv_file_like_roundtrip():
    buf = io.BytesIO(_valid_csv_bytes())
    buf.name = "roster.csv"
    out = validate_csv(buf)
    assert len(out) == 2
