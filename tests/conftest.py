"""Keep every test away from the data/ folder, whose files users add and remove."""

from pathlib import Path

import pytest

FIXTURES = Path(__file__).parent / "data"


@pytest.fixture(autouse=True)
def private_data_folder(monkeypatch):
    # Tests that add or remove files point this at their own temporary folder.
    monkeypatch.setenv("LOSS_RESERVING_DATA_DIR", str(FIXTURES))
