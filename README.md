# Loss Reserving

A Python app for insurance loss reserving, built with Streamlit, pandas and Plotly.

It loads loss data, builds cumulative paid loss triangles and estimates reserves
with a volume-weighted chain ladder, and backtests them against what was later
paid. You can change the growth factors and compare your choice with the
standard method. It also shows incurred loss, case reserves and implied IBNR, and
puts a likely range around the reserve with Mack's method. You can add your own
CSV files, and remove the ones you do not want.

## Setup

Requires Python 3.12 or newer. Run these in PowerShell from the project folder.

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
```

The commands call the environment's Python directly, so there is no need to
activate it. On macOS or Linux, use `python3` and `.venv/bin/python` instead.

## Run the app

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

It opens at http://localhost:8501. Press Ctrl+C in the terminal to stop it.

## Run the tests

```powershell
.\.venv\Scripts\python.exe -m pytest
```

## Layout

```
app.py                    Streamlit page
reserving/                Data and math (never imports Streamlit)
    loader.py             Reads and validates CSV files
    triangle.py           Builds triangles
    chain_ladder.py       Growth factors, adjustments, projections and reserves
    backtest.py           Predicted vs actual, and which version was closer
    data_checks.py        Warns when paid exceeds incurred
    losses.py             Incurred loss, case reserves and implied IBNR
    uncertainty.py        Mack's standard error and the likely range
    range_backtest.py     How often the range held across companies
    reference_check.py    Compares our figures with chainladder (checking only)
    file_store.py         Adds, removes and restores CSV files
ui/                       Presentation (never does math)
    files_view.py         Choosing, adding and removing files, in the sidebar
    state.py              What the user changed, and resetting it
    summary_view.py       Totals, verdict and Reset, above the tabs
    reserve_view.py       The Reserve tab
    factor_editor.py      The Growth factors tab
    backtest_view.py      The Backtest tab
    losses_view.py        The Incurred & IBNR tab
    range_view.py         The Likely range tab
    charts.py             Plotly charts
    formatting.py         Table labels and number formats
tests/
    test_loader.py
    test_triangle.py
    test_chain_ladder.py
    test_backtest.py
    test_data_checks.py
    test_adjustments.py
    test_app.py
    test_interaction.py
    test_losses.py
    test_mack.py
    test_reference.py     Skipped without chainladder
    test_new_pages.py
    test_file_store.py
    test_other_files.py
    test_files_app.py
    conftest.py           Points the app at tests/data while testing
    data/                 The tests' own copies of the three files below
data/                     Every CSV in here is a dataset in the app
    sample_triangle.csv   One 10x10 triangle
    ppauto.csv            CAS private passenger auto, many companies
    wkcomp.csv            CAS workers compensation, many companies
    removed/              Files removed in the app (made when first needed)
```

## Adding and removing files

Everything is in the sidebar.

- **Add:** use Upload, or drop files on it. Several at once is fine. Each is
  checked first. A good file is saved to `data/` and opened. A bad one is not
  saved, and the app says why. Copying a file into `data/` also works, after
  refreshing the page.
- **Remove:** open "Remove or restore files", choose the files and click remove.
  They move to `data/removed/`. The app never deletes a file.
- **Restore:** choose them in the same place to move them back.

A file with the same contents as one already there is not added twice. A file
with the same name and different contents gets a number, such as `name (2).csv`.

The app only answers on this computer (`.streamlit/config.toml`). Anyone who can
reach it can change the files, so think before opening it to a network.

### What a file needs

It needs one row per accident year and development lag, with cumulative paid:

```
AccidentYear,DevelopmentLag,CumPaidLoss
2020,1,1000
2020,2,1500
2021,1,1100
```

For several companies, add `GRCODE` and `GRNAME`. CAS Schedule P files in the
layout of ppauto.csv and wkcomp.csv work as they are. See Input rules for the rest.

### How the app reads a new file

- **The valuation year.** If the newest accident year already has paid at the
  last lag, the file holds outcomes. It is valued at that accident year and the
  later values become the backtest. Otherwise it is valued at its latest diagonal.
- **The last lag** is the largest in the file. No growth is assumed after it, so
  a file with only 5 lags will under-reserve business that pays for longer.
- **A company with fewer lags than the rest of the file** is still projected to
  the file's last lag. Where it has no data for a factor, it gets no reserve
  until you type one.
- **A company with a gap in its accident years** gets no reserve, and the app
  says why (31658 in wkcomp.csv).
- **The share of companies where the range held** is only quoted when at least
  10 companies could be tested.

## Using the code

```python
from reserving.chain_ladder import chain_ladder
from reserving.loader import load_cas_csv, select_company
from reserving.triangle import build_triangle, get_valuation_year

data = load_cas_csv("data/ppauto.csv")
valuation_year = get_valuation_year(data)  # 2007, from the whole dataset
triangle = build_triangle(select_company(data, 43), valuation_year)

result = chain_ladder(triangle, valuation_year)
result.total_reserve  # about 243,901
result.summary        # reserve by accident year
result.factors        # each factor with the sums behind it
result.warnings       # anything that makes the reserve less reliable
```

To run it with changes:

```python
from reserving.chain_ladder import Adjustments

changes = Adjustments(exclusions=frozenset({(2000, 3)}), factors={1: 1.7})
adjusted = chain_ladder(triangle, valuation_year, changes)
```

A triangle is a float DataFrame indexed by accident year, with integer
development lags as columns. Unknown cells are `NaN`, which the app shows as
blank. A zero is a known value and is shown as 0.

## Chain ladder

The formulas and a worked example are at the top of `reserving/chain_ladder.py`.
It does not use the `chainladder` package.

1. Factor for lag j to j+1 = sum at j+1 / sum at j, over years known at both lags.
2. Each blank = the cell to its left x that factor.
3. Ultimate = the value at the file's last lag (10 in the included files). No
   growth is assumed after it.
4. Reserve = ultimate - paid to date.

| Situation | What the model does |
|---|---|
| A needed factor is 0/0 | Uses 1.000 and warns |
| A needed factor is x/0 | Gives no reserve and says why (company 14885) |
| A factor comes from zero or negative totals | Calculates it and warns |
| A developing year has zero or negative paid | Calculates it and warns |
| The reserve is negative | Keeps it, without flooring at zero |
| A past cell is missing or a future cell is filled | Refuses to run |

The tests compare the sample triangle to the
[published R ChainLadder results](https://mages.github.io/ChainLadder/reference/MackChainLadder.html)
(total reserve 18,680,855.61) and recalculate every CAS company in exact fractions.

## Incurred loss, case and implied IBNR

| Figure | Formula |
|---|---|
| Incurred loss | IncurLoss_B - BulkLoss_B |
| Case reserves | IncurLoss_B - BulkLoss_B - CumPaidLoss_B |
| Implied IBNR | Total reserve - Case reserves |

ppauto.csv calls these columns `IncurredLosses`, `BulkLoss` and `CumPaidLoss`.
wkcomp.csv uses its own line of business suffix. The loader accepts all of
these. Each year is taken at its latest lag in the valuation year.

The company codes and counts from here on are for ppauto.csv unless they say
otherwise.

Incurred and case come from the data. Implied IBNR follows the reserve, so it
moves when you change a factor. Negatives are kept. With the standard factors,
36 companies have negative implied IBNR in total and 3 have negative case.
The sample has no incurred columns, so these are not available for it.

## Likely range (Mack's method)

The formulas are at the top of `reserving/uncertainty.py`.

- The standard error combines process error (the future is random) and
  estimation error (the factors are estimates).
- The likely range is the middle 80% of a lognormal with the reserve as its mean.
  The wide range is the middle 95%.
- The last lag has one observation, so its sigma uses Mack's min(b^2/a, a, b).
- Exclusions are carried into every step. A typed factor has no standard error,
  so that version gets no range.
- 112 of the 143 companies get a range. The others say why they have none.

**The range is too narrow on this data.** Tested against what was really paid:

| Range | In theory | Actually held |
|---|---|---|
| Likely | 80% | 59 of 112 (53%) |
| Wide | 95% | 82 of 112 (73%) |

Of the 53 misses outside the likely range, 37 paid less and 16 paid more. The
companies share the same calendar years, so this is one test and not a proof.

On wkcomp.csv the likely range held for 39 of 76 companies (51%) and the wide
range for 48 (63%).

### Checking it against chainladder

`chainladder` is in requirements-dev.txt and never supplies a number to the app.
Turn on "Check against the chainladder package" in the Likely range tab, or run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_reference.py
```

To get the same figures from the package yourself:

- Use `Development(sigma_interpolation="mack")`. Its default is different.
- Read each year's error at age 120, and not at the tail column after it.
- Read a blank where we show zero as zero.

With the standard factors, every company with an error matches: 131 in ppauto
and 105 in wkcomp. Version 0.10.1 has two known differences, and the app labels
both instead of calling them a match:

- Where exclusions leave one year at a lag, it weights the error by the first
  year's losses and not by the year used. The reserves still match.
- It treats a cumulative loss that falls to exactly zero as missing. The app
  only gives this reason after reproducing the package's figures that way.

## Changing growth factors

In the Growth factors tab:

- **Type a factor:** double-click under Your factor, type and press Enter. Clear
  the cell to go back to the calculated factor. Allowed: above 0, up to 100.
- **Exclude a year:** click its ratio in the lower table. The year comes off both
  sums for that one factor, which is recalculated. Click again to restore it.
- **A typed factor wins** over exclusions at the same lag.
- **Reset** clears every change. So does changing the company or dataset,
  including switching back, and reloading the page. Changes are never saved.

Once something changes, the Reserve and Backtest tabs show original and adjusted
side by side, with the same scale on both charts. The verdict uses two measures:

| Measure | Meaning |
|---|---|
| Total miss | How far the total reserve was from what was paid |
| By-year miss | The misses for each accident year added up, so they cannot cancel |

Better means neither measure got worse and at least one improved. Worse is the
reverse, and mixed means they disagree. Differences under 0.5 count as the same.

The verdict is hindsight on one company. Adjusting until it says better is
fitting to the answer key and does not show that a choice would forecast better.
There is no verdict without outcomes (the sample) or without a standard reserve
(14885). It is hedged when the outcome itself is flagged as doubtful.

## Backtest

The Backtest tab compares each 2007 reserve with what was then paid through lag 10.

- Actual reserve = paid at lag 10 - paid to date in 2007.
- Error = predicted - actual. Positive means too much was reserved.
- Error % is only given when the actual reserve is above zero.
- The model never sees the outcomes. `backtest` takes a finished reserve.
- It cannot test the no-growth assumption after lag 10, as the data stops there.
- The sample triangle has no outcomes, so it cannot be backtested.

Doubtful outcomes are flagged and still counted:

- **No change in paid after 2007 (22 companies).** 8 of them are all zeros. The
  others may have run off, been transferred or stopped reporting.
- **A one-year fall in cumulative paid of over 20%, and at least 1% of the
  company's paid to date (11150, 13595, 17884, 26808).** These may be restatements.

## Paid above incurred

The app warns above the totals when paid losses exceed incurred, which means the reserves
held are negative. That can be real (expected recoveries) or a data problem.

Excess is added up over accident years at each year-end through 2007, without
netting. It is flagged from 1% of the company's paid to date.

| When | Why it matters | Companies |
|---|---|---|
| At the 2007 valuation | The amounts being projected are affected | 17884, 19780 |
| Only at an earlier year-end | The growth factors may be distorted | 10783, 11150, 13943, 18380, 34525 |

For 13943 (Fitchburg), negative bulk and IBNR reserves are larger than the
excess, so its data may well be correct. The warning does not change any reserve.

## Input rules

- `AccidentYear` and `DevelopmentLag` are required whole numbers. Lags count in
  years from 1 with none skipped. Months (12, 24) and quarters are refused.
- Exactly one column must start with `CumPaidLoss`. It is renamed to `CumPaidLoss`.
  Paid must be cumulative. Incremental amounts cannot be detected, and would
  give a wrong reserve.
- A file with several companies requires both `GRCODE` (a whole number) and `GRNAME`.
- There can be only one row per company, accident year and lag.
- At least two accident years and two lags are needed, spanning under 100 years.
- Amounts are plain numbers up to 1e15. Text such as "1,234" or "$500" is refused.
- A `DevelopmentYear` column is optional. If present it must equal
  AccidentYear + DevelopmentLag - 1.
- Tables with the lags across the top (wide triangles) are refused.
- Files are read as UTF-8, or as Windows cp1252 as Excel saves them.
- One column starting with `IncurLoss` or `IncurredLosses`, and one starting with
  `BulkLoss`, are optional. Without them there is no incurred, case or IBNR.
- Blank losses are unknown. Negative and decreasing cumulative losses are allowed.

## Notes on the CAS data

Source: [CAS loss reserving data from NAIC Schedule P](https://www.casact.org/publications-research/research/research-resources/loss-reserving-data-pulled-naic-schedule-p)

- **It holds full squares.** It covers accident years 1998-2007 with development
  through 2016. Of its 13,250 rows, 5,737 are outcomes from after 2007.
  `build_triangle` hides them. Models must never be fitted on them, but they are
  useful for backtesting.
- **22 of the 143 companies have fewer than 10 accident years.** Their valuation
  year is still 2007, so always take it from the whole dataset.
- **8 companies have only zero paid losses through 2007**, so their chain
  ladder reserve is zero and means very little.
- **7 companies have negative cumulative paid values through 2007**, and there
  are 284 year-over-year decreases in that period.
- **`CumPaidLoss` is net of reinsurance** and includes allocated expenses.
- **`IncurredLosses` includes `BulkLoss`** (bulk and IBNR). Take it off to get paid + case.
- **`Single`** is 1 for a single entity and 0 for an insurer group.
- **`PostedReserves2007` may cover all lines of business.** The CAS page does not
  say, so confirm before comparing an auto-only reserve estimate against it.
- **Units are not stated** on the CAS page, so the app does not label them.
