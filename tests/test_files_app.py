"""Tests for adding and removing files through the app."""

from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from tests.test_interaction import click_ratio
from ui.formatting import escape_markdown

APP = Path(__file__).parents[1] / "app.py"
FIXTURES = Path(__file__).parent / "data"


@pytest.fixture
def folder(tmp_path, monkeypatch):
    folder = tmp_path / "data"
    folder.mkdir()
    monkeypatch.setenv("LOSS_RESERVING_DATA_DIR", str(folder))
    (folder / "sample_triangle.csv").write_bytes(content("sample_triangle.csv"))
    return folder


@pytest.fixture
def app(folder):
    return AppTest.from_file(str(APP), default_timeout=60).run()


def content(name):
    return (FIXTURES / name).read_bytes()


def csv(table):
    return table.to_csv(index=False).encode()


def upload(app, *files):
    app.file_uploader[0].set_value([(name, data, "text/csv") for name, data in files]).run()
    assert not app.exception


def remove(app, *names):
    app.multiselect(key="files_to_remove").set_value(list(names)).run()
    app.button(key="remove_files").click().run()
    assert not app.exception


def restore(app, *names):
    app.multiselect(key="files_to_restore").set_value(list(names)).run()
    app.button(key="restore_files").click().run()
    assert not app.exception


def datasets(app):
    return list(app.sidebar.radio[0].options)


def test_uploaded_file_is_saved_and_opened(app, folder):
    upload(app, ("wkcomp.csv", content("wkcomp.csv")))

    assert (folder / "wkcomp.csv").read_bytes() == content("wkcomp.csv")
    assert app.sidebar.radio[0].value == "wkcomp.csv"
    assert app.sidebar.selectbox[0].value == 86
    assert "Added wkcomp.csv" in " ".join(box.value for box in app.success).replace("\\", "")


def test_several_files_can_be_added_at_once(app, folder):
    upload(app, ("a.csv", content("wkcomp.csv")), ("b.csv", content("ppauto.csv")))

    assert {"a.csv", "b.csv"} <= {path.name for path in folder.iterdir()}


def test_one_bad_file_does_not_stop_the_others(app, folder):
    upload(app, ("bad.csv", b"a,b\n1,2\n"), ("good.csv", content("wkcomp.csv")))

    assert not (folder / "bad.csv").exists()
    assert (folder / "good.csv").exists()
    assert any("Missing required columns" in box.value for box in app.error)


def test_file_saved_on_upload_is_there_in_a_new_session(app):
    upload(app, ("wkcomp.csv", content("wkcomp.csv")))

    fresh = AppTest.from_file(str(APP), default_timeout=60).run()

    assert len(datasets(fresh)) == 2


def test_file_copied_into_the_folder_is_listed(app, folder):
    (folder / "copied.csv").write_bytes(content("wkcomp.csv"))

    app.run()

    assert len(datasets(app)) == 2


def test_removed_file_leaves_the_list_and_is_kept_aside(app, folder):
    upload(app, ("wkcomp.csv", content("wkcomp.csv")))

    remove(app, "wkcomp.csv")

    assert len(datasets(app)) == 1
    assert app.sidebar.radio[0].value == "sample_triangle.csv"
    assert (folder / "removed" / "wkcomp.csv").read_bytes() == content("wkcomp.csv")


def test_removed_file_can_be_restored(app, folder):
    remove(app, "sample_triangle.csv")

    restore(app, "sample_triangle.csv")

    assert (folder / "sample_triangle.csv").exists()
    assert app.sidebar.radio[0].value == "sample_triangle.csv"
    assert app.metric


def test_removing_every_file_leaves_a_usable_empty_page(app):
    remove(app, "sample_triangle.csv")

    assert not app.radio
    assert any("Add a CSV file" in box.value for box in app.info)

    upload(app, ("again.csv", content("sample_triangle.csv")))

    assert app.metric


def test_broken_file_in_the_folder_can_still_be_removed(app, folder):
    (folder / "broken.csv").write_bytes(b"not,data\n1,2\n")
    app.run()
    app.sidebar.radio[0].set_value("broken.csv").run()
    assert app.error

    remove(app, "broken.csv")

    assert not app.error


def test_removing_another_file_keeps_the_users_changes(app):
    upload(app, ("other.csv", content("wkcomp.csv")), ("auto.csv", content("ppauto.csv")))
    app.sidebar.radio[0].set_value("auto.csv").run()
    click_ratio(app, 1998, 1)

    remove(app, "other.csv")

    assert app.sidebar.radio[0].value == "auto.csv"
    assert "Adjusted reserve" in [metric.label for metric in app.metric]


def test_switching_files_resets_changes(app):
    upload(app, ("auto.csv", content("ppauto.csv")), ("comp.csv", content("wkcomp.csv")))
    app.sidebar.radio[0].set_value("auto.csv").run()
    click_ratio(app, 1998, 1)

    app.sidebar.radio[0].set_value("comp.csv").run()
    app.sidebar.radio[0].set_value("auto.csv").run()

    assert "Total reserve" in [metric.label for metric in app.metric]


def test_replaced_content_under_the_same_name_is_not_served_from_cache(app, folder):
    before = [metric.value for metric in app.metric]
    doubled = pd.read_csv(FIXTURES / "sample_triangle.csv")
    doubled["CumPaidLoss"] *= 2
    (folder / "sample_triangle.csv").write_bytes(csv(doubled))

    app.run()

    assert [metric.value for metric in app.metric] != before


def test_every_wkcomp_company_renders(app):
    upload(app, ("wkcomp.csv", content("wkcomp.csv")))

    for code in pd.read_csv(FIXTURES / "wkcomp.csv").GRCODE.unique():
        app.sidebar.selectbox[0].set_value(int(code)).run()
        assert not app.exception, code


def test_missing_year_message_does_not_suggest_typing_a_factor(app):
    upload(app, ("wkcomp.csv", content("wkcomp.csv")))
    app.sidebar.selectbox[0].set_value(31658).run()

    shown = " ".join(box.value for box in app.error)
    assert "1999" in shown
    assert "type that factor" not in shown


@pytest.mark.parametrize("shape", ["upper", "one company", "five lags", "paid only", "one lag"])
def test_other_shapes_of_file_render(app, shape):
    data = pd.read_csv(FIXTURES / "ppauto.csv")
    known = data.AccidentYear + data.DevelopmentLag - 1 <= 2007
    table = {
        "upper": data[known],
        "one company": data[data.GRCODE == 43],
        "five lags": data[(data.GRCODE == 43) & (data.DevelopmentLag <= 5)],
        "paid only": data.drop(columns=["IncurredLosses", "BulkLoss"]),
        # A second company so new that it has been seen at lag 1 only.
        "one lag": pd.concat(
            [
                data[(data.GRCODE == 43) & known],
                data[(data.GRCODE == 43) & (data.AccidentYear == 2007) & known].assign(
                    GRCODE=1, GRNAME="New company"
                ),
            ]
        ),
    }[shape]

    upload(app, ("file.csv", csv(table)))
    if shape == "one lag":
        app.sidebar.selectbox[0].set_value(1).run()

    assert not app.exception


def test_company_names_cannot_inject_markdown(app):
    data = pd.read_csv(FIXTURES / "ppauto.csv")
    data = data[data.GRCODE == 43].assign(GRNAME="![x](https://example.com/p.png) $5")

    upload(app, ("names.csv", csv(data)))

    for box in [*app.subheader, *app.markdown]:
        assert "![x](" not in box.value


def test_new_company_is_not_shown_a_reserve_of_zero(app):
    data = pd.read_csv(FIXTURES / "ppauto.csv")
    known = data[data.AccidentYear + data.DevelopmentLag - 1 <= 2007]
    new = known[(known.GRCODE == 43) & (known.AccidentYear == 2007)]
    table = pd.concat([known[known.GRCODE == 1767], new])
    upload(app, ("file.csv", csv(table)))

    app.sidebar.selectbox[0].set_value(43).run()

    assert not app.metric
    assert any("type that factor" in box.value for box in app.error)


@pytest.mark.parametrize(
    ("text", "active"),
    [
        ("http://example.com", "://"),
        (":material/home:", ":material"),
        (":red[x]", ":red"),
        ("www.example.com", "www."),
        ("a@example.com", "@example"),
    ],
)
def test_escaping_breaks_what_streamlit_would_turn_into_links_and_icons(text, active):
    # Backslashes alone do not stop these, as seen in a real browser.
    assert active not in escape_markdown(text).replace("\\", "")
