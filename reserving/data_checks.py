"""Checks on the data that goes into a reserve.

PAID ABOVE INCURRED
    Incurred = paid + case reserves + bulk and IBNR reserves, so

        Paid > Incurred   means   the reserves held are negative.

    That can be real, when recoveries such as salvage and subrogation are
    expected. It can also be a data error or a restatement. The chain ladder
    here only reads paid, so it cannot notice either way.

    For each year-end up to the valuation year:

        Excess = sum of (Paid - Incurred) over the accident years where that is > 0

    Accident years are not netted off, so a surplus in one cannot hide an
    excess in another. An excess is material from 1% of the paid to date at
    valuation.

    - Material at valuation: the amounts being projected are affected.
    - Material only earlier: the cells that growth factors learn from are affected.

    Cells after the valuation year are never looked at.
"""

import pandas as pd

from reserving.loader import ACCIDENT_YEAR, DEVELOPMENT_LAG, INCURRED_LOSS, PAID_LOSS

MATERIAL_SHARE = 0.01

POSSIBLE_CAUSES = "This can come from expected recoveries, a data error or a restatement"


def check_paid_against_incurred(data: pd.DataFrame, valuation_year: int) -> list[str]:
    """Return warnings about one company's paid losses exceeding its incurred.

    Incurred is optional, so a file without that column returns no warnings.
    """
    if INCURRED_LOSS not in data.columns:
        return []

    year_end = data[ACCIDENT_YEAR] + data[DEVELOPMENT_LAG] - 1
    known = data.assign(YearEnd=year_end)[year_end <= valuation_year]
    known = known.dropna(subset=[PAID_LOSS])
    incurred = pd.to_numeric(known[INCURRED_LOSS], errors="coerce")
    known = known.assign(Excess=(known[PAID_LOSS] - incurred).clip(lower=0))

    warnings = []
    unreadable = int(incurred.isna().sum())
    if unreadable:
        warnings.append(
            f"{unreadable} incurred values are blank or not numbers, "
            "so paid could not be checked against them."
        )

    # Each accident year's most recent known cell.
    latest = known.sort_values(DEVELOPMENT_LAG).groupby(ACCIDENT_YEAR).tail(1)
    paid_to_date = latest[PAID_LOSS].sum()

    def is_material(excess: float) -> bool:
        return excess > 0 and excess >= MATERIAL_SHARE * abs(paid_to_date)

    def describe(excess: float, cells: pd.DataFrame) -> str:
        share = f" ({excess / abs(paid_to_date):.1%} of paid to date)" if paid_to_date else ""
        years = sorted(cells.loc[cells["Excess"] > 0, ACCIDENT_YEAR].unique())
        label = "accident years" if len(years) > 1 else "accident year"
        return f"by {excess:,.0f}{share} for {label} {', '.join(map(str, years))}"

    excess_now = latest["Excess"].sum()
    if is_material(excess_now):
        warnings.append(
            f"Paid losses exceed incurred as of {valuation_year} "
            f"{describe(excess_now, latest)}. "
            f"{POSSIBLE_CAUSES}. The reserve is projected from these paid amounts, "
            "so it may be unreliable."
        )
        return warnings

    by_year_end = known.groupby("YearEnd")["Excess"].sum()
    if is_material(by_year_end.max()):
        worst = by_year_end.idxmax()
        warnings.append(
            f"Paid losses exceed incurred in {worst} "
            f"{describe(by_year_end[worst], known[known['YearEnd'] == worst])}, "
            f"but not materially at the {valuation_year} valuation. {POSSIBLE_CAUSES}. "
            "The growth factors learn from these cells, so they may be distorted."
        )

    return warnings
