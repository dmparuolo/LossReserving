"""How often did Mack's range contain what was really paid?

An 80% range should contain the actual reserve for about 80% of companies.
Each range is built only from data known at the valuation year. The outcome is
only compared to it afterwards.

The companies lived through the same calendar years, so their outcomes are not
independent. This is one test of calibration and not a proof.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from reserving.backtest import BacktestUnavailableError, backtest
from reserving.chain_ladder import ChainLadderError, chain_ladder
from reserving.loader import COMPANY_CODE, DataValidationError
from reserving.triangle import build_triangle, get_last_lag
from reserving.uncertainty import UncertaintyUnavailableError, mack


@dataclass(frozen=True)
class RangeSummary:
    companies: int  # Companies that have a range.
    inside_likely: int
    inside_wide: int
    below: int  # Actual under the likely range: too much was reserved.
    above: int  # Actual over the likely range: too little was reserved.


def backtest_ranges(data: pd.DataFrame, valuation_year: int) -> pd.DataFrame:
    """One row per company. Companies without a range have blanks."""
    rows = {}
    last_lag = get_last_lag(data)
    for code, company in data.groupby(COMPANY_CODE):
        row = dict.fromkeys(("Reserve", "Actual", "Low", "High", "WideLow", "WideHigh"), np.nan)
        try:
            triangle = build_triangle(company, valuation_year, last_lag)
            result = chain_ladder(triangle, valuation_year)
            row.update(Reserve=result.total_reserve, Actual=backtest(company, result).actual)
            uncertainty = mack(triangle, result)
        except (
            BacktestUnavailableError,
            ChainLadderError,
            DataValidationError,
            UncertaintyUnavailableError,
        ):
            uncertainty = None

        if uncertainty is not None and uncertainty.likely is not None:
            row.update(
                Low=uncertainty.likely.low,
                High=uncertainty.likely.high,
                WideLow=uncertainty.wide.low,
                WideHigh=uncertainty.wide.high,
            )
        rows[code] = row

    return pd.DataFrame.from_dict(rows, orient="index").rename_axis(COMPANY_CODE)


def summarize_ranges(companies: pd.DataFrame) -> RangeSummary:
    ranged = companies.dropna(subset=["Low"])
    actual = ranged["Actual"]
    return RangeSummary(
        companies=len(ranged),
        inside_likely=int(actual.between(ranged["Low"], ranged["High"]).sum()),
        inside_wide=int(actual.between(ranged["WideLow"], ranged["WideHigh"]).sum()),
        below=int((actual < ranged["Low"]).sum()),
        above=int((actual > ranged["High"]).sum()),
    )
