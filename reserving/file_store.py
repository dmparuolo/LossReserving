"""The CSV files in the data folder: add, remove and restore. No Streamlit here.

NOTHING IS EVER DELETED OR OVERWRITTEN
    Removing moves a file into removed/ inside the data folder, and restoring
    moves it back. A name that is taken gets a number: "name (2).csv".

A NAME FROM A BROWSER IS NOT TRUSTED
    An uploaded name loses any folders and unsafe characters. Remove and restore
    only act on a name that is actually in the list, so cannot leave the folder.
"""

import io
import re
from dataclasses import dataclass
from pathlib import Path

from reserving.loader import load_csv

REMOVED = "removed"
EXTENSION = ".csv"
MAX_STEM = 80
# Windows will not create files with these names, whatever follows the first dot.
RESERVED = re.compile(r"(con|prn|aux|nul|com\d|lpt\d)(\..*)?", re.IGNORECASE)
UNSAFE = re.compile(r"[^\w .()-]")


class FileStoreError(ValueError):
    """A file could not be added, removed or restored."""


@dataclass(frozen=True)
class Added:
    name: str
    status: str  # "added", "renamed" or "already here"


def list_files(folder: Path) -> list[str]:
    if not folder.is_dir():
        return []
    names = (
        path.name
        for path in folder.iterdir()
        if path.suffix.lower() == EXTENSION and path.is_file()
    )
    return sorted(names, key=str.lower)


def list_removed(folder: Path) -> list[str]:
    return list_files(folder / REMOVED)


def add_file(folder: Path, name: str, content: bytes) -> Added:
    """Check a file and save it exactly as given. An unusable file is not saved."""
    load_csv(io.BytesIO(content))  # Raises DataValidationError, saying why.

    for existing in list_files(folder):
        try:
            same = (folder / existing).read_bytes() == content
        except OSError:
            continue  # A file open elsewhere must not block adding another.
        if same:
            return Added(existing, "already here")

    wanted = safe_name(name)
    try:
        folder.mkdir(parents=True, exist_ok=True)
        saved = _free_name(folder, wanted)
        with open(folder / saved, "xb") as file:  # "x" refuses to overwrite.
            file.write(content)
    except OSError as error:
        raise FileStoreError(f"Could not save {wanted}: {error.strerror}.") from error
    return Added(saved, "added" if saved == wanted else "renamed")


def remove_file(folder: Path, name: str) -> str:
    """Move a file into removed/. Returns the name it has there."""
    if name not in list_files(folder):
        raise FileStoreError(f"{name} is not in the data folder.")
    return _move(folder / name, folder / REMOVED)


def restore_file(folder: Path, name: str) -> str:
    """Move a removed file back. Returns the name it has now."""
    if name not in list_removed(folder):
        raise FileStoreError(f"{name} is not in the removed files.")
    return _move(folder / REMOVED / name, folder)


def safe_name(name: str) -> str:
    """Make a browser's file name safe to save on Windows, macOS and Linux."""
    stem = re.split(r"[\\/]", name)[-1]
    if stem.lower().endswith(EXTENSION):
        stem = stem[: -len(EXTENSION)]
    stem = UNSAFE.sub("_", stem)[:MAX_STEM].strip(" .") or "data"
    if RESERVED.fullmatch(stem):
        stem = f"_{stem}"
    return f"{stem}{EXTENSION}"


def _free_name(folder: Path, wanted: str) -> str:
    # Windows and macOS treat A.csv and a.csv as one file.
    taken = {path.name.lower() for path in folder.iterdir()}
    stem, suffix = Path(wanted).stem, Path(wanted).suffix
    name, number = wanted, 1
    while name.lower() in taken:
        number += 1
        name = f"{stem} ({number}){suffix}"
    return name


def _move(source: Path, folder: Path) -> str:
    try:
        folder.mkdir(parents=True, exist_ok=True)
        name = _free_name(folder, source.name)
        source.rename(folder / name)
    except OSError as error:
        raise FileStoreError(
            f"Could not move {source.name}: {error.strerror}. "
            "It may be open in another program, such as Excel."
        ) from error
    return name
