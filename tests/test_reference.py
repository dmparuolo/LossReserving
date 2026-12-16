"""Check our Mack results against the chainladder package.

chainladder is a development dependency. It only checks numbers and never
supplies one. These tests are skipped if it is not installed.
"""

import random
from collections import Counter
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("chainladder")

from reserving.chain_ladder import Adjustments, ChainLadderError, chain_ladder
from reserving.loader import load_cas_csv, load_triangle_csv, select_company
from reserving.reference_check import check_against_chainladder
from reserving.triangle import build_triangle
from reserving.uncertainty import UncertaintyUnavailableError, mack

DATA = Path(__file__).parent / "data"


@pytest.fixture(scope="module")
def cas():
    return load_cas_csv(DATA / "ppauto.csv")


def check(triangle, valuation_year, exclusions=frozenset()):
    result = chain_ladder(triangle, valuation_year, Adjustments(exclusions))
    return check_against_chainladder(triangle, result, mack(triangle, result))


def test_sample_matches_chainladder():
    triangle = build_triangle(load_triangle_csv(DATA / "sample_triangle.csv"), 10)

    checked = check(triangle, 10)

    assert checked.status == "match"
    assert checked.table.loc["Total", "Package error"] == pytest.approx(2447094.86, abs=0.01)
    assert checked.table.loc["Total", "Package reserve"] == pytest.approx(18680855.61, abs=0.01)


@pytest.mark.parametrize("code", [43, 1767, 388, 692, 8672])
def test_companies_match_chainladder(cas, code):
    # 388 and 692 have fewer accident years. 8672 has a last factor below 1.
    assert check(build_triangle(select_company(cas, code), 2007), 2007).status == "match"


def test_exclusion_matches_chainladder(cas):
    triangle = build_triangle(select_company(cas, 43), 2007)

    assert check(triangle, 2007, frozenset({(1998, 1), (2002, 1)})).status == "match"


def test_known_package_difference_is_explained(cas):
    triangle = build_triangle(select_company(cas, 388), 2007)

    checked = check(triangle, 2007, frozenset({(1998, 8)}))

    assert checked.status == "known difference"
    assert "one accident year" in checked.note


def test_a_wrong_number_is_reported_as_a_mismatch(cas):
    from dataclasses import replace

    triangle = build_triangle(select_company(cas, 43), 2007)
    result = chain_ladder(triangle, 2007)
    uncertainty = mack(triangle, result)
    wrong = replace(uncertainty, standard_error=uncertainty.standard_error * 1.01)

    assert check_against_chainladder(triangle, result, wrong).status == "mismatch"


def test_nothing_on_any_company_is_an_unexplained_mismatch(cas):
    rng = random.Random(5)
    seen = Counter()
    for code, company in cas.groupby("GRCODE"):
        triangle = build_triangle(company, 2007)
        pairs = [
            (year, lag)
            for year in triangle.index
            for lag in range(1, 10)
            if pd.notna(triangle.loc[year, lag + 1])
        ]
        for share in (0, 0.07):
            excluded = frozenset(pair for pair in pairs if rng.random() < share)
            try:
                status = check(triangle, 2007, excluded).status
            except (ChainLadderError, UncertaintyUnavailableError):
                continue
            assert status != "mismatch", (code, sorted(excluded))
            seen[share, status] += 1

    assert seen[0, "match"] >= 110


def test_known_difference_does_not_hide_a_wrong_reserve(cas):
    # The package's quirk affects the error only, so the reserve must still agree.
    from dataclasses import replace

    triangle = build_triangle(select_company(cas, 388), 2007)
    result = chain_ladder(triangle, 2007, Adjustments(frozenset({(1998, 8)})))
    uncertainty = mack(triangle, result)
    wrong = replace(result, total_reserve=result.total_reserve * 1.01)

    assert check_against_chainladder(triangle, wrong, uncertainty).status == "mismatch"


def test_a_fall_to_zero_is_explained_and_proven():
    # The package drops a step that ends at exactly zero. This app keeps it.
    rows = [
        (2000, [100, 200, 220, 230, 234]),
        (2001, [110, 205, 230, 236]),
        (2002, [4, 4, 0]),
        (2003, [120, 250]),
        (2004, [130]),
    ]
    data = pd.DataFrame(
        [(year, lag, paid) for year, row in rows for lag, paid in enumerate(row, 1)],
        columns=["AccidentYear", "DevelopmentLag", "CumPaidLoss"],
    )
    triangle = build_triangle(data, 2004)
    result = chain_ladder(triangle, 2004)
    uncertainty = mack(triangle, result)

    checked = check_against_chainladder(triangle, result, uncertainty)

    assert checked.status == "known difference"
    assert "zero" in checked.note
    assert result.factors.loc[2, "Factor"] == pytest.approx(450 / 409)

    from dataclasses import replace

    wrong = replace(uncertainty, standard_error=uncertainty.standard_error * 1.5)
    assert check_against_chainladder(triangle, result, wrong).status == "mismatch"


def test_zeros_do_not_excuse_any_other_difference(monkeypatch):
    from dataclasses import replace

    from reserving import reference_check

    rows = [
        (2000, [100, 200, 220, 230, 234]),
        (2001, [110, 205, 230, 236]),
        (2002, [4, 4, 0]),
        (2003, [120, 250]),
        (2004, [130]),
    ]
    data = pd.DataFrame(
        [(year, lag, paid) for year, row in rows for lag, paid in enumerate(row, 1)],
        columns=["AccidentYear", "DevelopmentLag", "CumPaidLoss"],
    )
    triangle = build_triangle(data, 2004)
    result = chain_ladder(triangle, 2004)
    uncertainty = mack(triangle, result)

    wrong = replace(result, total_reserve=result.total_reserve * 1.01)
    assert check_against_chainladder(triangle, wrong, uncertainty).status == "mismatch"

    reserves, errors, total = reference_check._run_package(triangle, result)
    monkeypatch.setattr(reference_check, "_run_package", lambda *_: (reserves * 2, errors, total))
    assert check_against_chainladder(triangle, result, uncertainty).status == "mismatch"
