"""The loss reserving app. Run with: streamlit run app.py

Every CSV in data/ is a dataset. Each run goes top to bottom: pick the file,
read the user's changes, calculate the original and adjusted versions, then
draw. All math is in reserving/, all drawing in ui/.
"""

import hashlib
import io
import os
from pathlib import Path

import pandas as pd
import streamlit as st

from reserving.backtest import BacktestUnavailableError, backtest, backtest_all, summarize
from reserving.chain_ladder import Adjustments, ChainLadderError, FactorError, chain_ladder
from reserving.data_checks import check_paid_against_incurred
from reserving.file_store import list_files
from reserving.loader import (
    COMPANY_CODE,
    COMPANY_NAME,
    list_companies,
    load_csv,
    select_company,
)
from reserving.losses import LossBreakdown, implied_ibnr, loss_breakdown
from reserving.range_backtest import RangeSummary, backtest_ranges, summarize_ranges
from reserving.reference_check import check_against_chainladder
from reserving.triangle import build_triangle, get_last_lag, get_valuation_year
from reserving.uncertainty import UncertaintyUnavailableError, mack
from ui import state
from ui.backtest_view import show_backtest, show_portfolio_backtest
from ui.factor_editor import show_factor_editor
from ui.files_view import choose_dataset, show_file_controls
from ui.formatting import escape_markdown
from ui.losses_view import show_losses
from ui.range_view import show_range
from ui.reserve_view import show_reserve
from ui.summary_view import show_summary

DATA_DIR = Path(__file__).parent / "data"
OPENS_ON = "sample_triangle.csv"
CACHED_FILES = 32


def data_folder() -> Path:
    # The tests set this, so that they never touch the real data folder.
    return Path(os.environ.get("LOSS_RESERVING_DATA_DIR", DATA_DIR))


# The caches are keyed on a file's bytes and not its name, so a file that is
# replaced, or removed and added again, can never show another file's figures.
@st.cache_data(max_entries=CACHED_FILES)
def load_dataset(content: bytes) -> pd.DataFrame:
    return load_csv(io.BytesIO(content))


@st.cache_data(show_spinner="Backtesting every company...", max_entries=CACHED_FILES)
def load_portfolio_backtest(
    content: bytes, valuation_year: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    companies = backtest_all(load_dataset(content), valuation_year)
    return companies, summarize(companies)


@st.cache_data(
    show_spinner="Testing the likely range on every company...", max_entries=CACHED_FILES
)
def load_range_track_record(content: bytes, valuation_year: int) -> RangeSummary:
    return summarize_ranges(backtest_ranges(load_dataset(content), valuation_year))


def choose_company(data: pd.DataFrame, dataset: str) -> int:
    companies = list_companies(data)
    names = dict(zip(companies[COMPANY_CODE], companies[COMPANY_NAME]))
    codes = list(names)
    return st.selectbox(
        "Company",
        options=codes,
        key=f"company_{dataset}",
        # Open on the first company in the file. The first one alphabetically
        # has only zero losses.
        index=codes.index(data[COMPANY_CODE].iloc[0]),
        format_func=lambda code: f"{names[code]} ({code})",
    )


def calculate(
    data: pd.DataFrame,
    triangle: pd.DataFrame,
    losses: LossBreakdown | None,
    valuation_year: int,
    adjustments: Adjustments,
) -> state.Version:
    """The reserve, IBNR, error and backtest for one set of adjustments."""
    try:
        result = chain_ladder(triangle, valuation_year, adjustments)
    except ChainLadderError as error:
        return state.Version(
            None,
            str(error),
            None,
            "There is no reserve to backtest.",
            fixable=isinstance(error, FactorError),
        )

    test = untestable = uncertainty = no_uncertainty = None
    try:
        test = backtest(data, result)
    except BacktestUnavailableError as error:
        untestable = f"A backtest is not possible for this dataset. {error}"

    try:
        uncertainty = mack(triangle, result)
    except UncertaintyUnavailableError as error:
        no_uncertainty = str(error)

    ibnr = None if losses is None else implied_ibnr(losses, result)
    return state.Version(result, None, test, untestable, ibnr, uncertainty, no_uncertainty)


def main() -> None:
    st.set_page_config(page_title="Loss Reserving", layout="wide")
    st.title("Loss Reserving")

    folder = data_folder()
    files = list_files(folder)
    dataset = choose_dataset(files, OPENS_ON)
    company_slot = st.sidebar.container()
    # Before anything can stop the run, so a broken file can always be removed.
    show_file_controls(folder, files)
    if dataset is None:
        st.info("There are no datasets. Add a CSV file in the sidebar to start.")
        st.stop()

    company = None
    try:
        content = (folder / dataset).read_bytes()
        data = load_dataset(content)
        valuation_year = get_valuation_year(data)
        last_lag = get_last_lag(data)  # The whole file's, so taken before picking a company.
        by_company = COMPANY_CODE in data.columns

        heading = escape_markdown(dataset)
        if by_company:
            with company_slot:
                company = choose_company(data, dataset)
            data = select_company(data, company)
            heading = f"{escape_markdown(data[COMPANY_NAME].iloc[0])} ({company})"

        triangle = build_triangle(data, valuation_year, last_lag)
        losses = loss_breakdown(data, valuation_year, last_lag)
    except (OSError, ValueError) as error:
        st.error(escape_markdown(f"Could not display {dataset}. {error}"))
        st.stop()

    # Before the changes are read, so a new company never inherits the last one's.
    state.sync((dataset, company, hashlib.sha256(content).hexdigest()))
    adjustments = state.current_adjustments(list(triangle.columns[:-1]))
    changed = bool(adjustments)

    original = calculate(data, triangle, losses, valuation_year, Adjustments())
    adjusted = original
    if changed:
        adjusted = calculate(data, triangle, losses, valuation_year, adjustments)

    calibration = None
    if by_company:
        calibration = load_range_track_record(content, valuation_year)

    st.subheader(heading)
    st.markdown(f"Cumulative paid losses as of year **{valuation_year}**")
    # Above the totals, so the warning is seen before the number it casts doubt on.
    for warning in check_paid_against_incurred(data, valuation_year):
        st.warning(warning)

    show_summary(original, adjusted, changed, losses, calibration)

    # The key keeps the open tab open when a different company is picked. Every
    # tab is drawn on every run, or Streamlit would forget the typed factors.
    reserve_tab, factor_tab, backtest_tab, losses_tab, range_tab = st.tabs(
        ["Reserve", "Growth factors", "Backtest", "Incurred & IBNR", "Likely range"],
        key="view",
        on_change="rerun",
    )

    with reserve_tab:
        show_reserve(triangle, original, adjusted, changed, valuation_year)

    with factor_tab:
        show_factor_editor(triangle, original, adjusted, adjustments)

    with backtest_tab:
        show_backtest(original, adjusted, changed, valuation_year)
        if by_company:
            show_portfolio_backtest(*load_portfolio_backtest(content, valuation_year))

    with losses_tab:
        show_losses(losses, original, adjusted, changed)

    with range_tab:
        show_range(
            original,
            adjusted,
            changed,
            calibration,
            lambda version: check_against_chainladder(
                triangle, version.result, version.uncertainty
            ),
        )


if __name__ == "__main__":
    main()
