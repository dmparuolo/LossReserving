"""Tests for incurred loss, case reserves and implied IBNR."""

import csv
from collections import defaultdict
from pathlib import Path

import pandas as pd
import pytest

from reserving.chain_ladder import Adjustments, ChainLadderError, chain_ladder
from reserving.loader import DataValidationError, load_cas_csv, load_triangle_csv, select_company
from reserving.losses import implied_ibnr, loss_breakdown
from reserving.triangle import build_triangle

DATA = Path(__file__).parent / "data"


@pytest.fixture
def data():
    #          paid          IncurLoss_B      BulkLoss_B
    # 2001   100 150 180    260 210 190       90  30   5
    # 2002   200 320  (X)   420 400  (X)     150  40  (X)
    # 2003   400  (X) (X)   900  (X) (X)     300  (X) (X)
    paid = [[100, 150, 180], [200, 320, 999], [400, 999, 999]]
    incurred = [[260, 210, 190], [420, 400, 999], [900, 999, 999]]
    bulk = [[90, 30, 5], [150, 40, 999], [300, 999, 999]]
    return pd.DataFrame(
        {
            "AccidentYear": [2001 + i for i in range(3) for _ in range(3)],
            "DevelopmentLag": [1, 2, 3] * 3,
            "CumPaidLoss": sum(paid, []),
            "IncurredLosses": sum(incurred, []),
            "BulkLoss": sum(bulk, []),
        }
    ).astype({"CumPaidLoss": "float64"})


def test_incurred_loss_is_incurred_less_bulk(data):
    losses = loss_breakdown(data, 2003)

    assert losses.by_year["IncurredLoss"].tolist() == [185, 360, 600]
    assert losses.incurred == 1145


def test_case_is_incurred_less_bulk_less_paid(data):
    losses = loss_breakdown(data, 2003)

    assert losses.by_year["CaseReserves"].tolist() == [5, 40, 200]
    assert losses.case == 245


def test_implied_ibnr_is_reserve_less_case(data):
    losses = loss_breakdown(data, 2003)
    result = chain_ladder(build_triangle(data, 2003), 2003)

    ibnr = implied_ibnr(losses, result)

    # Reserves are 0, 64 and 352.
    assert ibnr.by_year.tolist() == pytest.approx([-5, 24, 152])
    assert ibnr.total == pytest.approx(416 - 245)


def test_implied_ibnr_follows_adjustments(data):
    losses = loss_breakdown(data, 2003)
    changes = Adjustments(frozenset({(2001, 1)}))
    result = chain_ladder(build_triangle(data, 2003), 2003, changes)

    assert implied_ibnr(losses, result).total == pytest.approx(432 - 245)


def test_triangles_hide_everything_after_valuation(data):
    losses = loss_breakdown(data, 2003)

    for triangle in (losses.incurred_triangle, losses.case_triangle):
        assert triangle.notna().sum().sum() == 6
        assert pd.isna(triangle.loc[2003, 2])
    assert losses.incurred_triangle.loc[2001, 1] == 170
    assert losses.case_triangle.loc[2001, 1] == 70


def test_negative_case_is_kept(data):
    data.loc[8 - 2, "IncurredLosses"] = 650  # 2003 at lag 1: 650 - 300 - 400 = -50

    assert loss_breakdown(data, 2003).by_year.loc[2003, "CaseReserves"] == -50


@pytest.mark.parametrize("missing", ["IncurredLosses", "BulkLoss"])
def test_not_available_without_both_columns(data, missing):
    assert loss_breakdown(data.drop(columns=missing), 2003) is None


@pytest.mark.parametrize("bad", [None, "oops"])
def test_unreadable_value_gives_no_total_instead_of_a_short_one(data, bad):
    data["BulkLoss"] = data["BulkLoss"].astype("object")
    data.loc[6, "BulkLoss"] = bad

    losses = loss_breakdown(data, 2003)

    assert pd.isna(losses.by_year.loc[2003, "CaseReserves"])
    assert losses.case is None
    assert losses.incurred is None


@pytest.mark.parametrize(
    "incurred, bulk",
    [("IncurLoss_B", "BulkLoss_B"), ("IncurLoss_C", "BulkLoss_C"), ("IncurredLosses", "BulkLoss")],
)
def test_loader_accepts_cas_column_names(tmp_path, incurred, bulk):
    path = tmp_path / "losses.csv"
    path.write_text(f"AccidentYear,DevelopmentLag,CumPaidLoss_B,{incurred},{bulk}\n2001,1,10,30,5\n")

    data = load_triangle_csv(path)

    assert data.loc[0, "IncurredLosses"] == 30
    assert data.loc[0, "BulkLoss"] == 5


def test_loader_rejects_two_lines_of_business_at_once(tmp_path):
    path = tmp_path / "losses.csv"
    path.write_text("AccidentYear,DevelopmentLag,CumPaidLoss,BulkLoss_B,BulkLoss_C\n2001,1,10,1,2\n")

    with pytest.raises(DataValidationError, match="BulkLoss"):
        load_triangle_csv(path)


def test_sample_has_no_breakdown():
    assert loss_breakdown(load_triangle_csv(DATA / "sample_triangle.csv"), 10) is None


def test_every_company_matches_a_plain_recalculation():
    # Adds up the raw file without pandas.
    incurred, case = defaultdict(int), defaultdict(int)
    with open(DATA / "ppauto.csv", newline="") as file:
        for row in csv.DictReader(file):
            if row["DevelopmentYear"] == "2007":
                code = int(row["GRCODE"])
                loss = int(row["IncurredLosses"]) - int(row["BulkLoss"])
                incurred[code] += loss
                case[code] += loss - int(row["CumPaidLoss"])

    data = load_cas_csv(DATA / "ppauto.csv")
    assert len(case) == 143
    for code in case:
        company = select_company(data, code)
        losses = loss_breakdown(company, 2007)
        assert (losses.incurred, losses.case) == (incurred[code], case[code]), code

        try:
            result = chain_ladder(build_triangle(company, 2007), 2007)
        except ChainLadderError:
            continue
        ibnr = implied_ibnr(losses, result)
        # Paid + case + IBNR must rebuild the ultimate.
        rebuilt = result.total_paid + losses.case + ibnr.total
        assert rebuilt == pytest.approx(result.total_ultimate, abs=1e-6), code
