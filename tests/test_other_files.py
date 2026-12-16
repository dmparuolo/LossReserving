"""The math and loader on files other than the two the app started with."""

import io
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from reserving.backtest import backtest_all, summarize
from reserving.chain_ladder import ChainLadderError, FactorError, chain_ladder
from reserving.loader import DataValidationError, load_csv, select_company
from reserving.losses import loss_breakdown
from reserving.range_backtest import backtest_ranges, summarize_ranges
from reserving.reference_check import check_against_chainladder
from reserving.triangle import build_triangle, get_last_lag, get_valuation_year
from reserving.uncertainty import mack

DATA = Path(__file__).parent / "data"


@pytest.fixture(scope="module")
def auto():
    return pd.read_csv(DATA / "ppauto.csv")


@pytest.fixture(scope="module")
def one(auto):
    return auto[auto.GRCODE == 43]


@pytest.fixture(scope="module")
def wkcomp():
    return load_csv(DATA / "wkcomp.csv")


def as_file(table, encoding="utf-8"):
    return io.BytesIO(table.to_csv(index=False).encode(encoding))


def calendar_year(table):
    return table.AccidentYear + table.DevelopmentLag - 1


def reserve(data):
    valuation_year = get_valuation_year(data)
    return chain_ladder(build_triangle(data, valuation_year), valuation_year).total_reserve


# Workers compensation


def test_loads_wkcomp(wkcomp):
    assert wkcomp.GRCODE.nunique() == 132
    assert get_valuation_year(wkcomp) == 2007


def test_wkcomp_backtest_survives_a_company_with_a_missing_accident_year(wkcomp):
    companies = backtest_all(wkcomp, 2007)

    assert len(companies) == 132
    assert "1999" in companies.loc[31658, "Notes"]
    assert summarize(companies).iloc[0]["Companies"] == 126


def test_missing_year_is_not_offered_as_a_factor_to_type(wkcomp):
    missing = build_triangle(select_company(wkcomp, 31658), 2007)
    undefined = build_triangle(select_company(wkcomp, 41580), 2007)

    with pytest.raises(ChainLadderError) as no_year:
        chain_ladder(missing, 2007)
    assert not isinstance(no_year.value, FactorError)
    with pytest.raises(FactorError):
        chain_ladder(undefined, 2007)


def test_wkcomp_range_track_record(wkcomp):
    summary = summarize_ranges(backtest_ranges(wkcomp, 2007))

    assert (summary.companies, summary.inside_likely, summary.inside_wide) == (76, 39, 48)


# What is recognized


def test_tells_single_triangle_from_company_file():
    assert "GRCODE" not in load_csv(DATA / "sample_triangle.csv")
    assert "GRCODE" in load_csv(DATA / "ppauto.csv")


@pytest.mark.parametrize("line", ["B", "C", "D", "F2", "h1", "R1"])
def test_accepts_each_cas_line_of_business_suffix(one, line):
    renamed = one.rename(
        columns={
            "IncurredLosses": f"IncurLoss_{line}",
            "CumPaidLoss": f"CumPaidLoss_{line}",
            "BulkLoss": f"BulkLoss_{line}",
        }
    )

    data = load_csv(as_file(renamed))

    assert {"IncurredLosses", "CumPaidLoss", "BulkLoss"} <= set(data)
    assert reserve(data) == pytest.approx(243900.97, abs=0.01)


def test_accepts_the_older_cas_years(one):
    older = one.assign(
        AccidentYear=one.AccidentYear - 10, DevelopmentYear=one.DevelopmentYear - 10
    )

    assert get_valuation_year(load_csv(as_file(older))) == 1997


def test_accepts_csv_saved_by_excel_on_windows(one):
    data = load_csv(as_file(one.assign(GRNAME="Café Mutual"), "cp1252"))

    assert data.GRNAME.iloc[0] == "Café Mutual"


def test_ignores_empty_rows_that_excel_leaves(one):
    text = one.to_csv(index=False) + ("," * (one.shape[1] - 1) + "\n") * 3

    assert len(load_csv(io.BytesIO(text.encode()))) == len(one)


def test_numeric_company_names_are_text(one):
    assert load_csv(as_file(one.assign(GRNAME=123))).GRNAME.iloc[0] == "123"


# Which year it is valued at


def test_full_square_is_valued_at_its_last_accident_year(one):
    assert get_valuation_year(load_csv(as_file(one))) == 2007


def test_triangle_without_outcomes_is_valued_at_its_diagonal(one):
    data = load_csv(as_file(one[calendar_year(one) <= 2007]))

    assert get_valuation_year(data) == 2007
    assert reserve(data) == pytest.approx(243900.97, abs=0.01)


def test_triangle_evaluated_after_its_last_year_keeps_every_diagonal(one):
    # Accident years to 2005, evaluated at 2007. Nothing known may be thrown away.
    data = load_csv(as_file(one[(calendar_year(one) <= 2007) & (one.AccidentYear <= 2005)]))

    assert get_valuation_year(data) == 2007
    assert build_triangle(data, 2007).loc[2005].notna().sum() == 3


def test_blank_future_cells_are_not_outcomes(one):
    blanked = one[one.AccidentYear <= 2005].astype({"CumPaidLoss": "float64"})
    blanked.loc[calendar_year(blanked) > 2007, "CumPaidLoss"] = np.nan

    assert get_valuation_year(load_csv(as_file(blanked))) == 2007


def test_files_without_outcomes_do_not_crash_the_portfolio(auto):
    data = load_csv(as_file(auto[calendar_year(auto) <= 2007]))

    assert summarize(backtest_all(data, 2007)).empty
    assert summarize_ranges(backtest_ranges(data, 2007)).companies == 0


def test_one_company_has_no_row_excluding_the_largest(one):
    summary = summarize(backtest_all(load_csv(as_file(one)), 2007))

    assert summary.index.tolist() == ["All companies"]


@pytest.mark.skipif(find_spec("chainladder") is None, reason="needs chainladder")
@pytest.mark.parametrize("lags", [5, 7, 10])
def test_reference_matches_with_fewer_lags_than_years(one, lags):
    data = load_csv(as_file(one[one.DevelopmentLag <= lags]))
    triangle = build_triangle(data, 2007)
    result = chain_ladder(triangle, 2007)

    assert check_against_chainladder(triangle, result, mack(triangle, result)).status == "match"


# What is refused, and why


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (lambda d: d.drop(columns="CumPaidLoss"), "CumPaidLoss"),
        (lambda d: d.drop(columns="GRNAME"), "GRNAME"),
        (lambda d: pd.concat([d, d.head(1)]), "more than one row"),
        (lambda d: d.assign(DevelopmentLag=d.DevelopmentLag * 12), "in years"),
        (lambda d: d[d.DevelopmentLag != 4], "in years"),
        (lambda d: d.assign(DevelopmentYear=d.DevelopmentYear + 1), "DevelopmentYear"),
        (lambda d: d.assign(AccidentYear=d.AccidentYear * 100), "AccidentYear"),
        (lambda d: d.assign(AccidentYear=1e30), "AccidentYear"),
        (lambda d: d[d.AccidentYear == 2000], "two accident years"),
        (lambda d: d[d.DevelopmentLag == 1], "two development lags"),
        (lambda d: d.assign(CumPaidLoss=np.nan), "no paid"),
        (lambda d: d.assign(CumPaidLoss=1e300), "CumPaidLoss"),
        (lambda d: d.assign(IncurredLosses="abc"), "IncurredLosses"),
        (lambda d: d.assign(BulkLoss=np.inf), "BulkLoss"),
        (lambda d: d.head(0), "empty"),
    ],
)
def test_refuses_files_it_would_get_wrong(one, change, reason):
    with pytest.raises(DataValidationError, match=reason):
        load_csv(as_file(change(one)))


def test_refuses_several_companies_without_company_columns(auto):
    with pytest.raises(DataValidationError, match="GRCODE and GRNAME"):
        load_csv(as_file(auto.drop(columns=["GRCODE", "GRNAME"])))


# A company younger than the rest of its file


def young_company_file(auto):
    known = auto[calendar_year(auto) <= 2007]
    young = known[(known.GRCODE == 43) & (known.AccidentYear >= 2005)]
    return load_csv(as_file(pd.concat([known[known.GRCODE == 1767], young])))


def test_young_company_does_not_stop_developing_at_its_own_last_lag(auto):
    data = young_company_file(auto)
    company = select_company(data, 43)
    last_lag = get_last_lag(data)

    triangle = build_triangle(company, 2007, last_lag)

    assert last_lag == triangle.columns.max() == 10
    with pytest.raises(FactorError, match="lag 3 to 4"):
        chain_ladder(triangle, 2007)
    assert loss_breakdown(company, 2007, last_lag).incurred_triangle.shape == (3, 10)


def test_portfolio_does_not_give_a_young_company_a_short_reserve(auto):
    assert pd.isna(backtest_all(young_company_file(auto), 2007).loc[43, "Predicted"])


def test_last_lag_ignores_blank_lags(one):
    blank = one.astype({"CumPaidLoss": "float64"})
    blank.loc[blank.DevelopmentLag > 7, "CumPaidLoss"] = np.nan

    assert get_last_lag(load_csv(as_file(blank))) == 7


def test_company_with_no_paid_values_does_not_stop_the_portfolio(auto):
    table = auto[auto.GRCODE.isin([43, 1767])].astype({"CumPaidLoss": "float64"})
    table.loc[table.GRCODE == 43, "CumPaidLoss"] = np.nan
    table.loc[table.GRCODE == 43, "AccidentYear"] += 10
    table["DevelopmentYear"] = table.AccidentYear + table.DevelopmentLag - 1
    data = load_csv(as_file(table))

    assert pd.isna(backtest_all(data, 2007).loc[43, "Predicted"])
    assert summarize_ranges(backtest_ranges(data, 2007)).companies == 1
