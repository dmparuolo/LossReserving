"""Read and validate loss development CSV files.

load_csv takes any file the app is given and works out which kind it is. It
refuses what the model would otherwise get silently wrong, such as lags in
months, two rows for one cell, or years that do not line up.
"""

from pathlib import Path
from typing import BinaryIO

import pandas as pd

ACCIDENT_YEAR = "AccidentYear"
DEVELOPMENT_LAG = "DevelopmentLag"
PAID_LOSS = "CumPaidLoss"
INCURRED_LOSS = "IncurredLosses"
BULK_LOSS = "BulkLoss"
COMPANY_CODE = "GRCODE"
COMPANY_NAME = "GRNAME"
DEVELOPMENT_YEAR = "DevelopmentYear"

# Limits that only a mistake would pass, such as a date in the year column.
# Without them one bad cell could ask for a triangle with a billion rows.
MAX_YEAR = 9999
MAX_SPAN = 100
MAX_AMOUNT = 1e15

# How each loss column may start in a file. CAS adds a line of business, as in
# IncurLoss_B, and some copies spell that column IncurredLosses.
COLUMN_PREFIXES = {
    PAID_LOSS: (PAID_LOSS,),
    INCURRED_LOSS: ("IncurLoss", INCURRED_LOSS),
    BULK_LOSS: (BULK_LOSS,),
}

TRIANGLE_COLUMNS = (ACCIDENT_YEAR, DEVELOPMENT_LAG, PAID_LOSS)
CAS_COLUMNS = (COMPANY_CODE, COMPANY_NAME, *TRIANGLE_COLUMNS)


class DataValidationError(ValueError):
    """The input data cannot be used as loss development data."""


def load_csv(source: str | Path | BinaryIO) -> pd.DataFrame:
    """Load either kind of file, with every check the app relies on."""
    data = _standardize_loss_columns(_read_csv(source)).dropna(how="all")
    by_company = COMPANY_CODE in data.columns or COMPANY_NAME in data.columns
    data = _validate(data, CAS_COLUMNS if by_company else TRIANGLE_COLUMNS).reset_index(drop=True)
    if by_company:
        data = _validate_companies(data)

    for column in (INCURRED_LOSS, BULK_LOSS):
        if column in data.columns:
            data[column] = _to_numbers(data, column)

    _check_development(data, by_company)
    return data


def load_triangle_csv(path: str | Path) -> pd.DataFrame:
    """Load a CSV that holds a single triangle in long format."""
    return _load(path, TRIANGLE_COLUMNS)


def load_cas_csv(path: str | Path) -> pd.DataFrame:
    """Load a CAS Schedule P CSV that holds many companies."""
    return _validate_companies(_load(path, CAS_COLUMNS))


def list_companies(data: pd.DataFrame) -> pd.DataFrame:
    """Return one row per company (code and name), sorted by name."""
    companies = data[[COMPANY_CODE, COMPANY_NAME]].drop_duplicates(COMPANY_CODE)
    return companies.sort_values(COMPANY_NAME, ignore_index=True)


def select_company(data: pd.DataFrame, code: int) -> pd.DataFrame:
    """Return only the rows that belong to one GRCODE."""
    selected = data[data[COMPANY_CODE] == code]
    if selected.empty:
        raise DataValidationError(f"No company has {COMPANY_CODE} {code}.")
    return selected.copy()


def _load(path: str | Path, required: tuple[str, ...]) -> pd.DataFrame:
    return _validate(_standardize_loss_columns(_read_csv(path)), required)


def _validate_companies(data: pd.DataFrame) -> pd.DataFrame:
    data[COMPANY_CODE] = _to_integers(data, COMPANY_CODE)
    if data[COMPANY_NAME].isna().any():
        raise DataValidationError(f"{COMPANY_NAME} must not be blank.")
    data[COMPANY_NAME] = data[COMPANY_NAME].astype("str")
    return data


def _validate(data: pd.DataFrame, required: tuple[str, ...]) -> pd.DataFrame:
    missing = [column for column in required if column not in data.columns]
    if missing:
        raise DataValidationError(f"Missing required columns: {', '.join(missing)}.")
    if data.empty:
        raise DataValidationError("The CSV file is empty.")

    data[ACCIDENT_YEAR] = _to_integers(data, ACCIDENT_YEAR)
    data[DEVELOPMENT_LAG] = _to_integers(data, DEVELOPMENT_LAG)
    if (data[DEVELOPMENT_LAG] < 1).any():
        raise DataValidationError(f"{DEVELOPMENT_LAG} must be 1 or greater.")
    data[PAID_LOSS] = _to_numbers(data, PAID_LOSS)
    return data


def _check_development(data: pd.DataFrame, by_company: bool) -> None:
    year, lag = data[ACCIDENT_YEAR], data[DEVELOPMENT_LAG]
    if year.min() < 0 or year.max() > MAX_YEAR or year.max() - year.min() >= MAX_SPAN:
        raise DataValidationError(
            f"{ACCIDENT_YEAR} must be plain years, such as 2007, spanning under {MAX_SPAN} years."
        )

    key = [ACCIDENT_YEAR, DEVELOPMENT_LAG]
    if by_company:
        key.insert(0, COMPANY_CODE)
    if data.duplicated(key).any():
        hint = (
            ""
            if by_company
            else f" For several companies, add {COMPANY_CODE} and {COMPANY_NAME} columns."
        )
        raise DataValidationError(
            f"Found more than one row for the same accident year and development lag.{hint}"
        )

    known = data[PAID_LOSS].notna()
    if not known.any():
        raise DataValidationError(f"There are no paid losses in {PAID_LOSS}.")
    if year[known].nunique() < 2:
        raise DataValidationError("At least two accident years are needed.")

    lags = set(lag[known])
    if len(lags) < 2:
        raise DataValidationError("At least two development lags are needed.")
    if lag.max() > MAX_SPAN or lags != set(range(1, max(lags) + 1)):
        raise DataValidationError(
            f"{DEVELOPMENT_LAG} must count in years (1, 2, 3...) with none skipped. "
            "Lags in months, such as 12 and 24, or in quarters are not supported."
        )

    if DEVELOPMENT_YEAR in data.columns:
        stated = _to_numbers(data, DEVELOPMENT_YEAR)
        if ((stated != year + lag - 1) & stated.notna()).any():
            raise DataValidationError(
                f"{DEVELOPMENT_YEAR} must equal {ACCIDENT_YEAR} + {DEVELOPMENT_LAG} - 1."
            )


def _read_csv(source: str | Path | BinaryIO) -> pd.DataFrame:
    try:
        try:
            data = pd.read_csv(source, encoding="utf-8-sig")
        except UnicodeDecodeError:
            # Excel on Windows saves "CSV (Comma delimited)" in cp1252.
            if hasattr(source, "seek"):
                source.seek(0)
            data = pd.read_csv(source, encoding="cp1252")
    except pd.errors.EmptyDataError as error:
        raise DataValidationError("The CSV file is empty.") from error
    except (pd.errors.ParserError, UnicodeDecodeError) as error:
        raise DataValidationError(f"Could not read the CSV file: {error}") from error

    # When rows are wider than the header, pandas silently uses the first
    # column as the index, which puts every value under the wrong heading.
    if not data.empty and not isinstance(data.index, pd.RangeIndex):
        raise DataValidationError("Rows have more values than the header has columns.")

    data.columns = data.columns.str.strip()
    return data


def _standardize_loss_columns(data: pd.DataFrame) -> pd.DataFrame:
    """Give each loss column one name (e.g. IncurLoss_B becomes IncurredLosses)."""
    names = {}
    for standard, prefixes in COLUMN_PREFIXES.items():
        matches = [column for column in data.columns if column.startswith(prefixes)]
        if len(matches) > 1:
            raise DataValidationError(
                f"Expected one {standard} column but found: {', '.join(matches)}."
            )
        names.update({column: standard for column in matches})
    return data.rename(columns=names)


def _to_numbers(data: pd.DataFrame, column: str) -> pd.Series:
    """Convert a column to numbers. Blanks stay unknown; bad values are errors."""
    values = pd.to_numeric(data[column], errors="coerce")
    invalid = (values.isna() & data[column].notna()) | (values.abs() > MAX_AMOUNT)
    if invalid.any():
        examples = data.loc[invalid, column].unique()[:3].tolist()
        raise DataValidationError(f"{column} has invalid values: {examples}.")
    return values


def _to_integers(data: pd.DataFrame, column: str) -> pd.Series:
    values = _to_numbers(data, column)
    if values.isna().any() or (values % 1 != 0).any():
        raise DataValidationError(f"{column} must be a whole number in every row.")
    return values.astype("int64")
