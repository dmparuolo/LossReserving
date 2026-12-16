from pathlib import Path

import pandas as pd
import pytest

from reserving.loader import (
    DataValidationError,
    list_companies,
    load_cas_csv,
    load_triangle_csv,
    select_company,
)

DATA = Path(__file__).parent / "data"
HEADER = "AccidentYear,DevelopmentLag,CumPaidLoss\n"
CAS_HEADER = "GRCODE,GRNAME,AccidentYear,DevelopmentLag,CumPaidLoss\n"


@pytest.fixture
def write_csv(tmp_path):
    def write(text, encoding="utf-8"):
        path = tmp_path / "input.csv"
        path.write_text(text, encoding=encoding)
        return path

    return write


def test_loads_sample_file():
    data = load_triangle_csv(DATA / "sample_triangle.csv")

    assert data.shape == (55, 3)
    assert data.iloc[0].tolist() == [1, 1, 357848]


def test_loads_cas_file():
    data = load_cas_csv(DATA / "ppauto.csv")

    assert data.shape == (13250, 13)
    assert data["GRCODE"].nunique() == 143


@pytest.mark.parametrize("missing", HEADER.strip().split(","))
def test_rejects_missing_triangle_column(write_csv, missing):
    path = write_csv(HEADER.replace(missing, "Other") + "2000,1,100\n")

    with pytest.raises(DataValidationError, match=missing):
        load_triangle_csv(path)


@pytest.mark.parametrize("missing", CAS_HEADER.strip().split(","))
def test_rejects_missing_cas_column(write_csv, missing):
    path = write_csv(CAS_HEADER.replace(missing, "Other") + "7,Acme,2000,1,100\n")

    with pytest.raises(DataValidationError, match=missing):
        load_cas_csv(path)


def test_error_names_every_missing_column(write_csv):
    with pytest.raises(DataValidationError) as error:
        load_triangle_csv(write_csv("Other\n1\n"))

    for column in HEADER.strip().split(","):
        assert column in str(error.value)


@pytest.mark.parametrize("name", ["CumPaidLoss", "CumPaidLoss_B", "CumPaidLoss_C"])
def test_standardizes_paid_column_by_prefix(write_csv, name):
    path = write_csv(f"AccidentYear,DevelopmentLag,{name}\n2000,1,100\n")

    assert load_triangle_csv(path)["CumPaidLoss"].tolist() == [100]


def test_rejects_ambiguous_paid_columns(write_csv):
    path = write_csv("AccidentYear,DevelopmentLag,CumPaidLoss_B,CumPaidLoss_C\n1,1,5,6\n")

    with pytest.raises(DataValidationError, match="CumPaidLoss_B.*CumPaidLoss_C"):
        load_triangle_csv(path)


def test_ignores_spaces_and_byte_order_mark_in_header(write_csv):
    path = write_csv("AccidentYear, DevelopmentLag ,CumPaidLoss\n1,1,5\n", "utf-8-sig")

    assert list(load_triangle_csv(path)) == HEADER.strip().split(",")


def test_keeps_blank_losses_unknown(write_csv):
    data = load_triangle_csv(write_csv(HEADER + "2000,1,100\n2000,2,\n"))

    assert pd.isna(data["CumPaidLoss"].iloc[1])


def test_keeps_zero_negative_and_decimal_losses(write_csv):
    data = load_triangle_csv(write_csv(HEADER + "1,1,0\n1,2,-25\n1,3,10.5\n"))

    assert data["CumPaidLoss"].tolist() == [0, -25, 10.5]


@pytest.mark.parametrize(
    ("row", "column"),
    [
        ("abc,1,5", "AccidentYear"),
        (",1,5", "AccidentYear"),
        ("2000.5,1,5", "AccidentYear"),
        ("2000,abc,5", "DevelopmentLag"),
        ("2000,,5", "DevelopmentLag"),
        ("2000,1.5,5", "DevelopmentLag"),
        ("2000,inf,5", "DevelopmentLag"),
        ("2000,0,5", "DevelopmentLag"),
        ("2000,1,abc", "CumPaidLoss"),
        ("2000,1,inf", "CumPaidLoss"),
    ],
)
def test_rejects_invalid_value(write_csv, row, column):
    with pytest.raises(DataValidationError, match=column):
        load_triangle_csv(write_csv(f"{HEADER}{row}\n"))


@pytest.mark.parametrize(
    ("row", "column"),
    [(",Acme,2000,1,5", "GRCODE"), ("7,,2000,1,5", "GRNAME")],
)
def test_rejects_invalid_company(write_csv, row, column):
    with pytest.raises(DataValidationError, match=column):
        load_cas_csv(write_csv(f"{CAS_HEADER}{row}\n"))


@pytest.mark.parametrize("text", ["", HEADER])
def test_rejects_file_without_data(write_csv, text):
    with pytest.raises(DataValidationError, match="empty"):
        load_triangle_csv(write_csv(text))


def test_rejects_malformed_csv(write_csv):
    with pytest.raises(DataValidationError, match="read"):
        load_triangle_csv(write_csv(HEADER + "1,1,5\n1,2,6,7,8\n"))


def test_missing_file_raises_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_triangle_csv(tmp_path / "missing.csv")


def test_lists_each_company_once_sorted_by_name():
    data = pd.DataFrame({"GRCODE": [2, 2, 1], "GRNAME": ["Alpha", "Alpha", "Zeta"]})

    assert list_companies(data).to_dict("list") == {
        "GRCODE": [2, 1],
        "GRNAME": ["Alpha", "Zeta"],
    }


def test_selects_one_company():
    data = pd.DataFrame({"GRCODE": [1, 2, 2], "CumPaidLoss": [5, 6, 7]})

    assert select_company(data, 2)["CumPaidLoss"].tolist() == [6, 7]


def test_rejects_unknown_company():
    with pytest.raises(DataValidationError, match="99"):
        select_company(pd.DataFrame({"GRCODE": [1]}), 99)


def test_rejects_rows_wider_than_header(write_csv):
    # pandas would otherwise shift every value one column to the left.
    with pytest.raises(DataValidationError, match="more values"):
        load_triangle_csv(write_csv(HEADER + "9,1,1,5\n9,1,2,6\n"))


def test_rejects_unreadable_encoding(tmp_path):
    path = tmp_path / "input.csv"
    # 0x81 is valid in neither UTF-8 nor the cp1252 that Excel saves.
    path.write_bytes((CAS_HEADER + "7,").encode() + b"\x81,2000,1,5\n")

    with pytest.raises(DataValidationError, match="read"):
        load_cas_csv(path)
