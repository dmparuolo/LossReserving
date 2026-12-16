"""Convert long-format loss data into development triangles."""

import pandas as pd

from reserving.loader import (
    ACCIDENT_YEAR,
    COMPANY_CODE,
    DEVELOPMENT_LAG,
    PAID_LOSS,
    DataValidationError,
)


def get_valuation_year(data: pd.DataFrame) -> int:
    """Return the year the dataset is valued at.

    With outcomes (CAS full squares): the latest accident year has reached the
        last lag, so everything after that accident year is the answer key.
    Without outcomes (an ordinary triangle): the latest calendar year that has
        a paid amount, so that no known diagonal is thrown away.

    Pass the whole dataset, not one company. A company that stopped writing
    business in 2001 still has observed development through 2007.
    """
    known = data[data[PAID_LOSS].notna()]
    if known.empty:
        return int(data[ACCIDENT_YEAR].max())
    last_year, last_lag = known[ACCIDENT_YEAR].max(), known[DEVELOPMENT_LAG].max()

    corner = (known[ACCIDENT_YEAR] == last_year) & (known[DEVELOPMENT_LAG] == last_lag)
    if corner.any():
        return int(last_year)
    return int((known[ACCIDENT_YEAR] + known[DEVELOPMENT_LAG] - 1).max())


def get_last_lag(data: pd.DataFrame) -> int:
    """Return the lag at which development is taken to end.

    Pass the whole dataset, not one company. A company three years old must not
    be assumed to stop developing at lag 3 when the file shows growth to lag 10.
    """
    return int(data.loc[data[PAID_LOSS].notna(), DEVELOPMENT_LAG].max())


def build_triangle(
    data: pd.DataFrame, valuation_year: int, last_lag: int | None = None
) -> pd.DataFrame:
    """Build a cumulative paid triangle as it was known at valuation_year.

    A cell is known when AccidentYear + DevelopmentLag - 1 <= valuation_year.
    All other cells are NaN, even if the data holds their later outcome, so
    future values cannot leak into a reserving model.

    The data must hold a single company. The result has one row per accident
    year and one column per development lag, with no gaps in either.

    last_lag is the file's, from get_last_lag. Without it the data's own is used.
    """
    if COMPANY_CODE in data.columns and data[COMPANY_CODE].nunique() > 1:
        raise DataValidationError("A triangle must contain only one company.")
    if data.duplicated([ACCIDENT_YEAR, DEVELOPMENT_LAG]).any():
        raise DataValidationError(
            "Found more than one row for the same accident year and development lag."
        )

    calendar_year = data[ACCIDENT_YEAR] + data[DEVELOPMENT_LAG] - 1
    observed = data[calendar_year <= valuation_year]
    if observed.empty:
        raise DataValidationError(f"No observations as of {valuation_year}.")

    first_year, last_year = observed[ACCIDENT_YEAR].min(), observed[ACCIDENT_YEAR].max()
    years = pd.RangeIndex(first_year, last_year + 1, name=ACCIDENT_YEAR)
    if last_lag is None:
        last_lag = data[DEVELOPMENT_LAG].max()
    lags = pd.RangeIndex(1, last_lag + 1, name=DEVELOPMENT_LAG)

    return (
        observed.pivot(index=ACCIDENT_YEAR, columns=DEVELOPMENT_LAG, values=PAID_LOSS)
        .reindex(index=years, columns=lags)
        .astype("float64")
    )
