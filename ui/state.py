"""What the user has changed, and when to throw it away.

Streamlit remembers a widget's value under its key. Starting over therefore
means moving to new keys: every editable widget's key carries a generation
number, which goes up on Reset and whenever the dataset or company changes.
"""

from collections.abc import Hashable
from dataclasses import dataclass

import streamlit as st

from reserving.backtest import BacktestResult
from reserving.chain_ladder import Adjustments, ChainLadderResult
from reserving.losses import ImpliedIBNR
from reserving.uncertainty import Uncertainty

TYPED_FACTOR = "Your factor"

_SCOPE = "adjustment_scope"
_GENERATION = "adjustment_generation"
_EXCLUSIONS = "excluded_pairs"


@dataclass(frozen=True)
class Version:
    """One set of figures to show: the original or the user's."""

    result: ChainLadderResult | None
    problem: str | None  # Why there is no result.
    test: BacktestResult | None
    untestable: str | None  # Why there is no backtest.
    ibnr: ImpliedIBNR | None = None
    uncertainty: Uncertainty | None = None
    no_uncertainty: str | None = None  # Why there is no standard error.
    fixable: bool = False  # Whether typing a factor would give a result.


def sync(scope: Hashable) -> None:
    """Start over if the dataset or company is not the one last shown."""
    if st.session_state.get(_SCOPE) != scope:
        st.session_state[_SCOPE] = scope
        reset()


def reset() -> None:
    st.session_state[_GENERATION] = st.session_state.get(_GENERATION, 0) + 1
    st.session_state[_EXCLUSIONS] = frozenset()


def widget_key(name: str) -> str:
    return f"{name}_{st.session_state[_GENERATION]}"


def editor_key() -> str:
    return widget_key("factor_editor")


def toggle_exclusion(year: int, lag: int) -> None:
    st.session_state[_EXCLUSIONS] = st.session_state[_EXCLUSIONS] ^ {(year, lag)}


def current_adjustments(from_lags: list[int]) -> Adjustments:
    """Read the changes before anything is drawn, so one run updates every view."""
    # The editor stores edits by row position, and each row is one from lag.
    edits = st.session_state.get(editor_key(), {}).get("edited_rows", {})
    factors = {
        from_lags[int(row)]: float(cells[TYPED_FACTOR])
        for row, cells in edits.items()
        if cells.get(TYPED_FACTOR) is not None  # None is a cleared cell.
    }
    return Adjustments(st.session_state[_EXCLUSIONS], factors)
