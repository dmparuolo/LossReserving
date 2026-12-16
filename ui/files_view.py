"""The sidebar controls for adding, removing and restoring files.

The work is done in callbacks, which Streamlit runs before it draws the page.
The file list, the selection and the results therefore all update in one run.
"""

from pathlib import Path

import streamlit as st

from reserving import file_store
from reserving.file_store import FileStoreError
from reserving.loader import DataValidationError
from ui.formatting import escape_markdown

DATASET = "dataset"
_MESSAGES = "file_messages"
_UPLOADS = "upload_generation"
_TO_REMOVE = "files_to_remove"
_TO_RESTORE = "files_to_restore"

FILE_HELP = """
One row per accident year and development lag, with these columns:

- `AccidentYear`
- `DevelopmentLag` in years: 1, 2, 3...
- `CumPaidLoss`, with any ending such as `CumPaidLoss_B`

For several companies, add `GRCODE` and `GRNAME`. For incurred, case and IBNR,
add `IncurLoss` (or `IncurredLosses`) and `BulkLoss`, with any ending.

CAS Schedule P files work as downloaded.
"""


def choose_dataset(names: list[str], preferred: str) -> str | None:
    if not names:
        return None
    current = st.session_state.get(DATASET)
    if current not in names:
        # The first visit, or the open file was removed.
        current = preferred if preferred in names else names[0]
    # Assigned on every run, so that a change in the list cannot move the selection.
    st.session_state[DATASET] = current
    return st.sidebar.radio("Dataset", names, key=DATASET, format_func=escape_markdown)


def show_file_controls(folder: Path, names: list[str]) -> None:
    sidebar = st.sidebar
    sidebar.divider()

    key = f"upload_{st.session_state.get(_UPLOADS, 0)}"
    sidebar.file_uploader(
        "Add CSV files",
        type=["csv"],
        accept_multiple_files=True,
        key=key,
        help=FILE_HELP,
        on_change=_add,
        args=(folder, key),
    )
    removed = file_store.list_removed(folder)
    if names or removed:
        _show_manager(folder, names, removed)

    # Last, because a message appearing above the expander would make it close.
    for show, text in st.session_state.pop(_MESSAGES, []):
        getattr(sidebar, show)(escape_markdown(text))


def _show_manager(folder: Path, names: list[str], removed: list[str]) -> None:
    with st.sidebar.expander("Remove or restore files", expanded=not names):
        if names:
            chosen = st.multiselect("Files to remove", names, key=_TO_REMOVE)
            st.button(
                "Remove selected",
                key="remove_files",
                icon=":material/delete:",
                disabled=not chosen,
                on_click=_remove,
                args=(folder,),
            )
            st.caption("Removed files move to the removed folder and can be restored.")
        if removed:
            chosen = st.multiselect("Files to restore", removed, key=_TO_RESTORE)
            st.button(
                "Restore selected",
                key="restore_files",
                icon=":material/restore_from_trash:",
                disabled=not chosen,
                on_click=_restore,
                args=(folder,),
            )


def _add(folder: Path, key: str) -> None:
    uploads = st.session_state.get(key) or []
    messages = []
    opened = None
    for upload in uploads:
        try:
            added = file_store.add_file(folder, upload.name, upload.getvalue())
        except (DataValidationError, FileStoreError) as error:
            messages.append(("error", f"{upload.name} was not added. {error}"))
            continue

        if added.status == "already here":
            messages.append(("info", f"{upload.name} is already here as {added.name}."))
        elif added.status == "renamed":
            messages.append(
                ("success", f"Added {added.name}, as the name {upload.name} was taken.")
            )
        else:
            messages.append(("success", f"Added {added.name}."))
        opened = opened or added.name

    if opened:
        st.session_state[DATASET] = opened
    st.session_state[_MESSAGES] = messages
    # A new key empties the uploader, so the same file can be picked again later.
    st.session_state[_UPLOADS] = st.session_state.get(_UPLOADS, 0) + 1


def _remove(folder: Path) -> None:
    messages = []
    for name in st.session_state.get(_TO_REMOVE, []):
        try:
            file_store.remove_file(folder, name)
        except FileStoreError as error:
            messages.append(("error", str(error)))
        else:
            messages.append(("success", f"Removed {name}. You can restore it."))
    st.session_state[_TO_REMOVE] = []
    st.session_state[_MESSAGES] = messages


def _restore(folder: Path) -> None:
    messages = []
    opened = None
    for name in st.session_state.get(_TO_RESTORE, []):
        try:
            restored = file_store.restore_file(folder, name)
        except FileStoreError as error:
            messages.append(("error", str(error)))
        else:
            messages.append(("success", f"Restored {restored}."))
            opened = opened or restored
    if opened:
        st.session_state[DATASET] = opened
    st.session_state[_TO_RESTORE] = []
    st.session_state[_MESSAGES] = messages
