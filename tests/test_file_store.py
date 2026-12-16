"""Tests for adding, removing and restoring data files."""

import pytest

from reserving.file_store import (
    FileStoreError,
    add_file,
    list_files,
    list_removed,
    remove_file,
    restore_file,
    safe_name,
)
from reserving.loader import DataValidationError

ONE = b"AccidentYear,DevelopmentLag,CumPaidLoss\n2000,1,100\n2000,2,150\n2001,1,110\n"
TWO = ONE.replace(b"110", b"120")


def test_missing_folder_has_no_files(tmp_path):
    assert list_files(tmp_path / "none") == []
    assert list_removed(tmp_path / "none") == []


def test_lists_only_csv_files_in_name_order(tmp_path):
    for name in ("b.csv", "A.CSV", "notes.txt"):
        (tmp_path / name).write_bytes(ONE)
    (tmp_path / "folder.csv").mkdir()

    assert list_files(tmp_path) == ["A.CSV", "b.csv"]


def test_adds_a_file_byte_for_byte(tmp_path):
    folder = tmp_path / "new"

    added = add_file(folder, "mine.csv", ONE)

    assert (added.name, added.status) == ("mine.csv", "added")
    assert (folder / "mine.csv").read_bytes() == ONE


def test_same_content_is_not_saved_twice(tmp_path):
    add_file(tmp_path, "mine.csv", ONE)

    again = add_file(tmp_path, "copy.csv", ONE)

    assert (again.name, again.status) == ("mine.csv", "already here")
    assert list_files(tmp_path) == ["mine.csv"]


def test_same_name_never_overwrites(tmp_path):
    add_file(tmp_path, "mine.csv", ONE)

    added = add_file(tmp_path, "MINE.csv", TWO)

    assert (added.name, added.status) == ("MINE (2).csv", "renamed")
    assert (tmp_path / "mine.csv").read_bytes() == ONE


@pytest.mark.parametrize("content", [b"", b"a,b\n1,2\n", b"\x89PNG\r\n\x00\x01", b"\xff" * 9])
def test_unusable_file_is_not_saved(tmp_path, content):
    with pytest.raises(DataValidationError):
        add_file(tmp_path, "bad.csv", content)

    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    ("given", "saved"),
    [
        ("../../app.csv", "app.csv"),
        ("..\\..\\app.csv", "app.csv"),
        ("C:\\Windows\\x.csv", "x.csv"),
        ("CON.csv", "_CON.csv"),
        ("nul.backup.csv", "_nul.backup.csv"),
        ("a<b>:c|d?.csv", "a_b__c_d_.csv"),
        (".hidden.csv", "hidden.csv"),
        ("...csv", "data.csv"),
        ("My Data (2024).CSV", "My Data (2024).csv"),
        ("données.csv", "données.csv"),
    ],
)
def test_names_cannot_escape_the_folder_or_break_windows(given, saved):
    assert safe_name(given) == saved


def test_long_name_is_shortened():
    assert len(safe_name("x" * 400 + ".csv")) <= 90


def test_remove_moves_the_file_and_restore_brings_it_back(tmp_path):
    add_file(tmp_path, "mine.csv", ONE)

    removed = remove_file(tmp_path, "mine.csv")

    assert list_files(tmp_path) == []
    assert list_removed(tmp_path) == [removed]
    assert (tmp_path / "removed" / removed).read_bytes() == ONE

    assert restore_file(tmp_path, removed) == "mine.csv"
    assert (tmp_path / "mine.csv").read_bytes() == ONE
    assert list_removed(tmp_path) == []


def test_removing_the_same_name_twice_keeps_both(tmp_path):
    add_file(tmp_path, "mine.csv", ONE)
    remove_file(tmp_path, "mine.csv")
    add_file(tmp_path, "mine.csv", TWO)
    remove_file(tmp_path, "mine.csv")

    saved = {(tmp_path / "removed" / name).read_bytes() for name in list_removed(tmp_path)}
    assert saved == {ONE, TWO}


def test_restore_never_overwrites(tmp_path):
    add_file(tmp_path, "mine.csv", ONE)
    remove_file(tmp_path, "mine.csv")
    add_file(tmp_path, "mine.csv", TWO)

    assert restore_file(tmp_path, "mine.csv") == "mine (2).csv"
    assert (tmp_path / "mine.csv").read_bytes() == TWO


def test_can_remove_a_broken_file_that_was_copied_in(tmp_path):
    (tmp_path / "broken.csv").write_bytes(b"not data")

    remove_file(tmp_path, "broken.csv")

    assert list_files(tmp_path) == []


@pytest.mark.parametrize(
    "name", ["../outside.csv", "../../outside.csv", "missing.csv", "", "notes.txt"]
)
@pytest.mark.parametrize("action", [remove_file, restore_file])
def test_only_listed_files_can_be_moved(tmp_path, name, action):
    folder = tmp_path / "data"
    folder.mkdir()
    outside = tmp_path / "outside.csv"
    outside.write_bytes(ONE)

    with pytest.raises(FileStoreError):
        action(folder, name)

    assert outside.read_bytes() == ONE
