"""Compare chain ladder reserves with what was paid afterwards.

THE METHOD
    The model only sees the triangle as of the valuation year (2007 for CAS).
    The CAS file also holds what happened next, which is the answer key.

    For each accident year i:

        Predicted reserve = chain ladder reserve at the valuation year
        Actual reserve    = C(i, 10) as it turned out - C(i, latest lag at valuation)
        Error             = predicted - actual       (positive = reserved too much)
        Error %           = error / actual x 100     (only when actual > 0)

    Outcomes stop at lag 10, so accident year 1999 is judged on 2008 and
    accident year 2007 on 2016. Payments after lag 10 are not in the data, so
    this cannot test the assumption of no growth after lag 10.

KEEPING THE ANSWER KEY AWAY FROM THE MODEL
    backtest() takes a reserve that was already calculated. It only subtracts,
    and has no way to change a prediction.

IS AN ADJUSTED RESERVE BETTER? (see compare)
    Two measures, both better when smaller:

        Total miss    = |sum of Error(i)|       how far off the total was
        By-year miss  = sum of |Error(i)|       stops errors cancelling out

    Better = neither got worse and at least one improved. Worse is the reverse.
    Mixed = one improved and the other got worse. This is hindsight on one
    company: a choice tuned to the answer key is not shown to forecast better.

DOUBTFUL OUTCOMES
    These are flagged and never removed:
    - No paid amount changes after valuation. The business may have run off,
      but it may also have been transferred or stopped reporting.
    - Cumulative paid falls sharply in one year. That looks more like a
      restatement than like payments.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from reserving.chain_ladder import ChainLadderError, ChainLadderResult, chain_ladder
from reserving.loader import (
    ACCIDENT_YEAR,
    COMPANY_CODE,
    COMPANY_NAME,
    DEVELOPMENT_LAG,
    DataValidationError,
)
from reserving.triangle import build_triangle, get_last_lag

# A one-year fall is flagged when it is over 20% of that accident year's paid
# AND at least 1% of the company's paid to date. The second test stops trivial
# amounts, such as 20 falling to 0 in a company that has paid 86,000, being flagged.
LARGE_FALL = 0.20
MATERIAL_SHARE = 0.01

# Misses closer than this are equal. Amounts are displayed in whole units.
SAME_MISS = 0.5


class BacktestUnavailableError(ValueError):
    """The data does not hold the outcomes needed for a backtest."""


@dataclass(frozen=True)
class BacktestResult:
    by_year: pd.DataFrame
    predicted: float
    actual: float
    error: float
    error_pct: float | None  # None when actual is zero or negative.
    warnings: list[str]


def backtest(data: pd.DataFrame, result: ChainLadderResult) -> BacktestResult:
    """Score a reserve against the outcomes in one company's full data."""
    summary = result.summary
    last_lag = result.completed.columns.max()
    square = _actual_square(data, summary.index, last_lag)

    predicted = summary["Reserve"]
    actual = square[last_lag] - summary["PaidToDate"]
    error = predicted - actual

    by_year = pd.DataFrame(
        {
            "OutcomeYear": summary.index + last_lag - 1,
            "PredictedReserve": predicted,
            "ActualReserve": actual,
            "Error": error,
            # A percentage of zero, or of a negative number, has no useful meaning.
            "ErrorPct": error / actual.where(actual > 0) * 100,
        },
        index=summary.index,
    )

    total_actual = float(actual.sum())
    total_error = result.total_reserve - total_actual

    return BacktestResult(
        by_year=by_year,
        predicted=result.total_reserve,
        actual=total_actual,
        error=total_error,
        error_pct=total_error / total_actual * 100 if total_actual > 0 else None,
        warnings=_check_outcomes(square, summary["LatestLag"], result.total_paid),
    )


@dataclass(frozen=True)
class Comparison:
    verdict: str  # "better", "worse", "mixed" or "same"
    original_total_miss: float
    adjusted_total_miss: float
    original_year_miss: float
    adjusted_year_miss: float


def compare(original: BacktestResult, adjusted: BacktestResult) -> Comparison:
    """Say whether the adjusted reserve landed closer to what was paid."""
    misses = (
        abs(original.error),
        abs(adjusted.error),
        float(original.by_year["Error"].abs().sum()),
        float(adjusted.by_year["Error"].abs().sum()),
    )
    improvements = (misses[0] - misses[1], misses[2] - misses[3])
    improved = any(change > SAME_MISS for change in improvements)
    worsened = any(change < -SAME_MISS for change in improvements)

    if improved and worsened:
        verdict = "mixed"
    elif improved:
        verdict = "better"
    elif worsened:
        verdict = "worse"
    else:
        verdict = "same"

    return Comparison(verdict, *misses)


def backtest_all(data: pd.DataFrame, valuation_year: int) -> pd.DataFrame:
    """Backtest every company, returning one row for each.

    A company without a reserve keeps its row, with the reason in Notes.
    """
    rows = []
    file_last_lag = get_last_lag(data)
    for code, company in data.groupby(COMPANY_CODE):
        name = company[COMPANY_NAME].iloc[0]
        try:
            triangle = build_triangle(company, valuation_year, file_last_lag)
        except DataValidationError as error:
            rows.append((code, name, np.nan, np.nan, np.nan, np.nan, str(error)))
            continue
        try:
            test = backtest(company, chain_ladder(triangle, valuation_year))
        except (ChainLadderError, BacktestUnavailableError) as error:
            predicted, difference, percent = np.nan, np.nan, np.nan
            try:
                actual = _actual_without_model(company, triangle)
            except BacktestUnavailableError:
                actual = np.nan  # No outcome either, such as a missing accident year.
            notes = str(error)
        else:
            predicted, actual, difference = test.predicted, test.actual, test.error
            percent = np.nan if test.error_pct is None else test.error_pct
            notes = " ".join(test.warnings)

        rows.append((code, name, predicted, actual, difference, percent, notes))

    columns = [COMPANY_CODE, "Company", "Predicted", "Actual", "Error", "ErrorPct", "Notes"]
    return pd.DataFrame(rows, columns=columns).set_index(COMPANY_CODE)


def summarize(companies: pd.DataFrame) -> pd.DataFrame:
    """Summarize backtest_all, with and without the largest company.

    The combined error is dominated by the biggest company and lets errors
    cancel out. The median absolute error shows how a typical company did.
    Empty if no company could be backtested.
    """
    scored = companies.dropna(subset=["Predicted", "Actual"])
    if scored.empty:
        return pd.DataFrame()

    groups = {"All companies": _totals(scored)}
    if len(scored) > 1:
        largest = scored["Actual"].idxmax()
        name = scored.loc[largest, "Company"]
        groups[f"Excluding the largest ({name})"] = _totals(scored.drop(index=largest))
    return pd.DataFrame(groups).T


def _totals(scored: pd.DataFrame) -> pd.Series:
    predicted, actual = scored["Predicted"].sum(), scored["Actual"].sum()
    percents = scored.loc[scored["Actual"] > 0, "ErrorPct"].abs()
    return pd.Series(
        {
            "Companies": len(scored),
            "Predicted": predicted,
            "Actual": actual,
            "Error": predicted - actual,
            "ErrorPct": (predicted - actual) / actual * 100 if actual > 0 else np.nan,
            "MedianAbsErrorPct": percents.median(),
            "CompaniesInMedian": len(percents),
        }
    )


def _actual_square(data: pd.DataFrame, years: pd.Index, last_lag: int) -> pd.DataFrame:
    """Return the data as it finally turned out, for the years being tested."""
    # Building the triangle "as of" the last calendar year in the data hides nothing.
    final_year = int((data[ACCIDENT_YEAR] + data[DEVELOPMENT_LAG] - 1).max())
    square = build_triangle(data, final_year).reindex(
        index=years, columns=range(1, last_lag + 1)
    )

    missing = square.index[square[last_lag].isna()]
    if len(missing):
        raise BacktestUnavailableError(
            f"There is no actual outcome at lag {last_lag} for accident years "
            f"{', '.join(map(str, missing))}."
        )
    return square


def _actual_without_model(data: pd.DataFrame, triangle: pd.DataFrame) -> float:
    """The actual reserve for a company that has no prediction to compare to."""
    last_lag = triangle.columns.max()
    paid_to_date = triangle.ffill(axis=1)[last_lag]
    final = _actual_square(data, triangle.index, last_lag)[last_lag]
    return float((final - paid_to_date).sum())


def _check_outcomes(
    square: pd.DataFrame, latest_lag: pd.Series, total_paid: float
) -> list[str]:
    """Flag outcomes that may not be a fair test of the model."""
    changes = []
    falls = []

    for year, row in square.iterrows():
        for lag in range(latest_lag[year], square.columns.max()):
            before, after = row[lag], row[lag + 1]
            changes.append(before != after)

            large = before > 0 and before - after > LARGE_FALL * before
            if large and before - after >= MATERIAL_SHARE * total_paid:
                # Lag j + 1 of accident year i falls in calendar year i + j.
                falls.append(f"{year} in {year + lag}")

    warnings = []
    if changes and not any(changes):
        warnings.append(
            "No paid amount changes after valuation. The business may have run off, "
            "been transferred or stopped reporting, so this may not be a fair test."
        )
    if falls:
        warnings.append(
            f"Cumulative paid falls by over {LARGE_FALL:.0%} in one year "
            f"(accident year {', '.join(falls)}). This may be a restatement, "
            "so the actual figure may not be comparable."
        )
    return warnings
