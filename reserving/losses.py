"""Incurred loss, case reserves and implied IBNR.

DEFINITIONS (CAS column names, where _B is private passenger auto)

    Incurred loss = IncurLoss_B - BulkLoss_B
    Case reserves = IncurLoss_B - BulkLoss_B - CumPaidLoss_B
    Implied IBNR  = Total reserve - Case reserves

    IncurLoss_B already includes bulk and IBNR reserves (BulkLoss_B), which is
    why those are taken off. The loader also accepts the name IncurredLosses.

    It follows that, for every accident year and for the total:

        Ultimate = Paid + Case reserves + Implied IBNR
                 = Incurred loss + Implied IBNR

Incurred loss and case reserves are facts from the data. Implied IBNR depends
on the reserve, so it changes when the user changes a factor.

Negatives are kept. Negative case can come from expected recoveries. Negative
IBNR means the case reserves are bigger than the whole projected reserve.
"""

from dataclasses import dataclass

import pandas as pd

from reserving.chain_ladder import ChainLadderResult
from reserving.loader import BULK_LOSS, INCURRED_LOSS, PAID_LOSS
from reserving.triangle import build_triangle


@dataclass(frozen=True)
class LossBreakdown:
    """What the data says, as known at the valuation year."""

    incurred_triangle: pd.DataFrame
    case_triangle: pd.DataFrame
    by_year: pd.DataFrame  # IncurredLoss and CaseReserves at each year's latest lag.
    incurred: float | None  # None if any year is unknown, as a partial total misleads.
    case: float | None

    @property
    def paid_by_year(self) -> pd.Series:
        return self.by_year["IncurredLoss"] - self.by_year["CaseReserves"]

    @property
    def paid(self) -> float | None:
        if self.incurred is None or self.case is None:
            return None
        return self.incurred - self.case


@dataclass(frozen=True)
class ImpliedIBNR:
    by_year: pd.Series
    total: float | None


def loss_breakdown(
    data: pd.DataFrame, valuation_year: int, last_lag: int | None = None
) -> LossBreakdown | None:
    """Split out incurred loss and case. None if the file lacks either column."""
    if INCURRED_LOSS not in data.columns or BULK_LOSS not in data.columns:
        return None

    def triangle_of(column: str) -> pd.DataFrame:
        # build_triangle hides every value from after the valuation year.
        values = pd.to_numeric(data[column], errors="coerce")
        return build_triangle(data.assign(**{PAID_LOSS: values}), valuation_year, last_lag)

    paid = build_triangle(data, valuation_year, last_lag)
    incurred = triangle_of(INCURRED_LOSS) - triangle_of(BULK_LOSS)
    case = incurred - paid

    last_lag = paid.columns.max()
    latest = [min(valuation_year - year + 1, last_lag) for year in paid.index]

    def at_latest(triangle: pd.DataFrame) -> list[float]:
        return [triangle.loc[year, lag] for year, lag in zip(paid.index, latest, strict=True)]

    by_year = pd.DataFrame(
        {"IncurredLoss": at_latest(incurred), "CaseReserves": at_latest(case)},
        index=paid.index,
    )
    return LossBreakdown(
        incurred_triangle=incurred,
        case_triangle=case,
        by_year=by_year,
        incurred=_complete_total(by_year["IncurredLoss"]),
        case=_complete_total(by_year["CaseReserves"]),
    )


def implied_ibnr(losses: LossBreakdown, result: ChainLadderResult) -> ImpliedIBNR:
    return ImpliedIBNR(
        by_year=result.summary["Reserve"] - losses.by_year["CaseReserves"],
        total=None if losses.case is None else result.total_reserve - losses.case,
    )


def _complete_total(values: pd.Series) -> float | None:
    return None if values.isna().any() else float(values.sum())
