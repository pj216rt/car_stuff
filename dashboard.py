"""
Car expense dashboard - plots the FULL ownership history, not just 2026.

Why this exists alongside plot.py:
  * plot.py filters to >= 2026-01-01, which throws away 6 of 6.5 years of data.
  * It also twins the y-axis (spending and cost/mile in one frame). Two measures
    on two different scales invite misreading, so each gets its own panel here.
  * Mileage, not date, is the honest x-axis for a car. Using it sidesteps the
    irregular pre-2026 dates instead of dropping the rows.
  * The bottom row reads the "Gallons (Gas)" column (logged from Sep 2026) for
    price per gallon and MPG. Those panels fill in as more fill-ups get gallons.

Run:  py dashboard.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import FuncFormatter

# ---------------------------------------------------------------- config

HERE = Path(__file__).resolve().parent
WORKBOOK = HERE / "Car_Expenses.xlsx"
OUT_PNG = HERE / "dashboard.png"
SHOW = "--no-show" not in sys.argv

# No gas at all was logged before 2021-08, so cost/mile numbers covering that
# stretch are missing their largest component; the panels shade and label it
# rather than quietly averaging.
GAS_LOG_BEGINS = pd.Timestamp("2021-08-01")

# From 2021-08 to 2026-01 gas was recovered from card statements: mostly there,
# but some fill-ups are missing and there is no odometer reading at each one.
# From 2026-02 fill-ups were logged as they happened, with the odometer, so
# mileage pace is only measured from here.
FUEL_TRACKING_BEGINS = pd.Timestamp("2026-02-01")

# 2022-04-27 reads 67,091 but is bracketed by 64,225 (Jun 2022) and 66,958
# (Sep 2022) - it cannot be right, and it manufactures a 2,866-mile backward
# jump plus a negative oil-change interval. Dropping just the odometer value
# (the row's dollars are kept) is the smallest fix. Set False to see it raw.
DROP_BAD_ODOMETER = True
BAD_ODOMETER = [(pd.Timestamp("2022-04-27"), 67091)]

OIL_CHANGE_INTERVAL = 5000  # guideline, miles

# Card layout, all in inches. The figure height follows from the rows.
FIG_W = 15
MARGIN, GUTTER = 0.4, 0.22
KPI_TOP, KPI_H = 1.15, 1.18
ROW_H = [3.9, 3.6, 3.7, 3.1]
FIG_H = KPI_TOP + KPI_H + sum(ROW_H) + GUTTER * len(ROW_H) + 0.55

# Segoe UI ships with Windows; elsewhere fall back to matplotlib's own font.
plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]

# ---------------------------------------------------------------- palette
# Documented data-viz palette, light mode. Categorical slots assigned in fixed
# order, never cycled. Validated on the adjacent pairlist: worst CVD dE 9.1
# (protan), worst normal-vision dE 19.6. Three hues land under 3:1 against the
# surface, so the direct value labels below are mandatory, not decorative.

PAGE = "#f3f3f0"
CARD = "#ffffff"
INK = "#0b0b0b"
INK_2 = "#52514e"
INK_MUTED = "#6f6e69"
GRID = "#e6e5e1"
AXIS = "#c4c3bd"
SHADE = "#f3f3f0"

S1_BLUE = "#2a78d6"
S2_ORANGE = "#eb6834"
S3_AQUA = "#1baf7a"
S4_YELLOW = "#eda100"
S5_MAGENTA = "#e87ba4"
S6_GREEN = "#008300"
DEEMPHASIS = "#bdbcb6"
NEUTRAL = "#77766f"  # dark enough to carry white value labels
CRITICAL = "#e34948"

CAT_ORDER = ["Gas", "Oil Change", "Repair & Maintenance", "Car Wash", "Registration",
             "Parking"]
CAT_COLOR = dict(zip(CAT_ORDER, [S1_BLUE, S2_ORANGE, S3_AQUA, S4_YELLOW, S5_MAGENTA,
                                S6_GREEN]))

# The sheet spells the same idea several ways; fold them to one label each.
CAT_MAP = {
    "Gas": "Gas",
    "Oil Change": "Oil Change",
    "Repair": "Repair & Maintenance",
    "Maintenance": "Repair & Maintenance",
    "Repair + Maintenance": "Repair & Maintenance",
    "Repairs + Maintenance": "Repair & Maintenance",
    "Tire Rotation": "Repair & Maintenance",
    "Car Wash": "Car Wash",
    "Registration": "Registration",
    "Parking": "Parking",
    "Purchase": "Purchase",
}

dollars = FuncFormatter(lambda v, _: "${:,.0f}".format(v))
thousands = FuncFormatter(lambda v, _: "{:,.0f}".format(v))


def arr(series):
    """matplotlib 3.4 cannot index a modern pandas Series - hand it numpy."""
    return np.asarray(series, dtype=float)


# ---------------------------------------------------------------- load

def load(path=WORKBOOK):
    """Read the sheet into a tidy frame. Header sits on row 2 of the workbook."""
    raw = pd.read_excel(path, header=1)
    df = raw[["Date", "Odometer", "Vendor", "Category", "Sub-Category",
              "Amount ($)", "Paid By", "Notes", "Gallons (Gas)"]].copy()
    df.columns = ["Date", "Odometer", "Vendor", "Category", "SubCategory",
                  "Amount", "PaidBy", "Notes", "Gallons"]

    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df["Amount"] = pd.to_numeric(df["Amount"], errors="coerce")
    df["Odometer"] = pd.to_numeric(df["Odometer"], errors="coerce")
    df["Gallons"] = pd.to_numeric(df["Gallons"], errors="coerce")
    df = df.dropna(subset=["Date"]).copy()

    if DROP_BAD_ODOMETER:
        for when, value in BAD_ODOMETER:
            df.loc[(df["Date"] == when) & (df["Odometer"] == value), "Odometer"] = np.nan

    df["Group"] = df["Category"].map(CAT_MAP).fillna("Repair & Maintenance")

    # Sort by date then odometer so same-day fill-ups stay in driving order.
    # A plain sort_values("Date") is not stable and shuffles same-day rows.
    df = df.sort_values(["Date", "Odometer"], kind="mergesort").reset_index(drop=True)

    # 7 of 45 rows have no odometer. Every panel needs them somewhere on the
    # mileage axis, so estimate by interpolating between the surrounding
    # measured readings on the time axis. Forward-filling instead would stack
    # several entries at one identical mileage and flatten real distance out of
    # the chart. OdoMeasured records which values are real.
    df["OdoMeasured"] = df["Odometer"].notna()
    known = (df.loc[df["OdoMeasured"]]
               .groupby("Date")["Odometer"].max()
               .sort_index())
    est = (known.reindex(known.index.union(df["Date"].unique()))
                .interpolate(method="time")
                .ffill().bfill())
    df["Odo"] = df["Odometer"].fillna(df["Date"].map(est))

    df["IsPurchase"] = df["Group"] == "Purchase"
    df["CumRunning"] = df["Amount"].where(~df["IsPurchase"], 0).fillna(0).cumsum()
    df["MilesOwned"] = df["Odo"] - df["Odo"].min()
    return df


def monthly_miles(df):
    """Miles per calendar month, interpolated between odometer readings.

    Readings are irregular, so each reading's miles are spread evenly over the
    days since the previous one, then re-bucketed by month. This is what makes
    the sparse pre-2026 years plottable at all - but spreading a 531-day gap
    evenly is an assumption, so the caller marks those months as estimates.
    """
    pts = (df.loc[df["OdoMeasured"], ["Date", "Odometer"]]
             .groupby("Date", as_index=False)["Odometer"].max()
             .sort_values("Date"))
    daily = []
    for (d0, o0), (d1, o1) in zip(pts.values[:-1], pts.values[1:]):
        days = (d1 - d0).days
        if days <= 0 or o1 <= o0:
            continue
        idx = pd.date_range(d0 + pd.Timedelta(days=1), d1, freq="D")
        daily.append(pd.Series((o1 - o0) / days, index=idx))
    if not daily:
        return pd.Series(dtype=float)
    return pd.concat(daily).resample("MS").sum()


def current_pace(df):
    """Miles per day over the densely-tracked era. One definition, used by
    every panel and tile that quotes a pace, so they cannot disagree."""
    recent = df[df["Date"] >= FUEL_TRACKING_BEGINS]
    span = (recent["Date"].max() - recent["Date"].min()).days
    if not span:
        return float("nan")
    return (recent["Odo"].max() - recent["Odo"].min()) / span


def oil_changes(df):
    """Every logged oil change with the mileage interval since the previous one.

    The 2022-04-27 service ("Brakes + Oil Change") is included even though its
    odometer had to be estimated - excluding it would silently merge two
    intervals into one fictitious 10,100-mile gap. Estimated rows are flagged so
    the chart can mark them.
    """
    mask = (df["Category"].astype(str).str.contains("Oil", case=False, na=False)
            | df["SubCategory"].astype(str).str.contains("Oil", case=False, na=False))
    oc = df.loc[mask, ["Date", "Odo", "OdoMeasured", "Vendor", "Amount"]]
    oc = oc.sort_values("Date").copy()
    oc["Interval"] = oc["Odo"].diff()
    # An estimated endpoint makes the interval on either side of it an estimate.
    oc["Estimated"] = ~oc["OdoMeasured"] | ~oc["OdoMeasured"].shift(fill_value=True)
    return oc


def fuel_log(df):
    """Gas fill-ups with price per gallon and fill-to-fill MPG.

    MPG for a fill = miles since the previous gas entry / gallons pumped now.
    That is only exact when both fills top off the tank; a partial fill skews
    its own point, but the pooled figure (total miles / total gallons) absorbs
    it, so that is the number the chart leans on once there are several fills.
    """
    gas = df.loc[df["Group"] == "Gas",
                 ["Date", "Odo", "Vendor", "Amount", "Gallons"]].copy()
    gas["Interval"] = gas["Odo"].diff()
    gas["PricePerGal"] = gas["Amount"] / gas["Gallons"]
    gas["MPG"] = (gas["Interval"] / gas["Gallons"]).where(gas["Interval"] > 0)
    return gas


# ---------------------------------------------------------------- layout
# Everything is placed in inches from the top-left corner, so changing one
# card's height never stretches the text or corners of another.

def fig_rect(x, top, w, h):
    """Inches from top-left -> the figure-fraction rect matplotlib wants."""
    return [x / FIG_W, 1 - (top + h) / FIG_H, w / FIG_W, h / FIG_H]


def fig_text(fig, x, top, text, **kw):
    # Two dollar signs in one string would otherwise be typeset as math.
    return fig.text(x / FIG_W, 1 - top / FIG_H, text.replace("$", r"\$"), **kw)


def card(fig, x, top, w, h):
    """White rounded card. Drawn in inches so the corners stay circular."""
    fig.add_artist(FancyBboxPatch(
        (x, FIG_H - top - h), w, h, boxstyle="round,pad=0,rounding_size=0.1",
        transform=fig.dpi_scale_trans, facecolor=CARD, edgecolor=GRID,
        linewidth=0.8, zorder=-1))


def chart_card(fig, x, top, w, h, head=0.95, foot=0.42, left=0.75):
    """A card holding one chart. `head` leaves room for title and subtitle."""
    card(fig, x, top, w, h)
    ax = fig.add_axes(fig_rect(x + left, top + head, w - left - 0.3, h - head - foot))
    ax.set_facecolor(CARD)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=INK_2, labelsize=9, length=0, pad=5)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.card_xy = (x + 0.25, top)
    return ax


def heading(ax, title, subtitle):
    """Title states the finding; subtitle says what is plotted."""
    x, top = ax.card_xy
    fig_text(ax.figure, x, top + 0.38, title, fontsize=13, color=INK, weight="bold")
    fig_text(ax.figure, x, top + 0.62, subtitle, fontsize=9, color=INK_MUTED)


def legend_row(ax, ncol):
    ax.legend(fontsize=9, frameon=False, loc="lower left", ncol=ncol,
              bbox_to_anchor=(-0.01, 1.0), borderaxespad=0.2, handlelength=1.0,
              handleheight=0.8, columnspacing=1.4, labelcolor=INK_2)


def backing(pad=1.5):
    """Card-coloured box so a line never strikes through its own label."""
    return dict(facecolor=CARD, edgecolor="none", pad=pad)


# ---------------------------------------------------------------- panels

def shade_unlogged_fuel(ax, d):
    pre = d[d["Date"] < GAS_LOG_BEGINS]
    if len(pre):
        ax.axvspan(d["Odo"].min(), pre["Odo"].max(), color=SHADE, linewidth=0, zorder=0)


def panel_cumulative(ax, df):
    """Headline: running cost accumulating over mileage, the full history."""
    d = df[~df["IsPurchase"]].dropna(subset=["Odo"])
    shade_unlogged_fuel(ax, d)
    ax.text(d["Odo"].min() + 700, d["CumRunning"].max() * 1.04, "No gas logged",
            fontsize=9, color=INK_MUTED, va="top")

    ax.plot(arr(d["Odo"]), arr(d["CumRunning"]), color=S1_BLUE, linewidth=2,
            marker="o", markersize=5, markerfacecolor=S1_BLUE,
            markeredgecolor=CARD, markeredgewidth=1.2, zorder=3)

    # Name only the expensive events - a label on every point is noise.
    big = d.nlargest(4, "Amount").sort_values("Odo")
    gap = big["Odo"].shift(-1) - big["Odo"]
    crowded = gap < (d["Odo"].max() - d["Odo"].min()) * 0.05
    for i, r in big.iterrows():
        note = r["SubCategory"] if pd.notna(r["SubCategory"]) else r["Group"]
        ax.annotate("${:,.0f}  {}".format(r["Amount"], note),
                    xy=(r["Odo"], r["CumRunning"]), xytext=(-12, 12) if crowded[i] else (12, -17),
                    ha="right" if crowded[i] else "left",
                    textcoords="offset points", fontsize=9, color=INK_2,
                    arrowprops=dict(arrowstyle="-", color=INK_MUTED, linewidth=0.7))

    last = d.iloc[-1]
    ax.annotate("${:,.0f}".format(last["CumRunning"]),
                xy=(last["Odo"], last["CumRunning"]), xytext=(8, 0),
                textcoords="offset points", fontsize=12, color=INK,
                weight="bold", va="center")

    lo, hi = d["Odo"].min(), d["Odo"].max()
    ax.set_xlim(lo - (hi - lo) * 0.015, hi + (hi - lo) * 0.07)
    ax.set_ylim(0, d["CumRunning"].max() * 1.1)
    top = d["Amount"].max()
    heading(ax, "The biggest bill, ${:,.0f}, is {:.0%} of all running costs".format(
                top, top / d["Amount"].sum()),
            "Cumulative spend, purchase excluded. No gas was logged in the shaded "
            "stretch, and some later fill-ups are missing.")
    ax.set_xlabel("Odometer (miles)", fontsize=9, color=INK_2)
    ax.xaxis.set_major_formatter(thousands)
    ax.yaxis.set_major_formatter(dollars)


def panel_by_category(ax, df):
    """Part-to-whole per year: stacked bars, totals labelled."""
    d = df[~df["IsPurchase"]].copy()
    d["Year"] = d["Date"].dt.year
    piv = (d.pivot_table(index="Year", columns="Group", values="Amount", aggfunc="sum")
             .reindex(columns=CAT_ORDER).fillna(0))

    years = piv.index.astype(str).to_numpy()
    bottom = np.zeros(len(piv))
    for cat in CAT_ORDER:
        vals = piv[cat].to_numpy()
        # Keep this edge thin: at 2pt it completely hid a $35 segment in 2025.
        ax.bar(years, vals, bottom=bottom, color=CAT_COLOR[cat], label=cat,
               width=0.62, edgecolor=CARD, linewidth=0.7, zorder=3)
        bottom += vals

    for x, total in zip(years, bottom):
        ax.text(x, total + bottom.max() * 0.025, "${:,.0f}".format(total),
                ha="center", fontsize=9.5, color=INK, weight="bold")

    ax.set_ylim(0, bottom.max() * 1.12)
    latest = piv.iloc[-1]
    heading(ax, "{} is {:.0%} of {} spending".format(
                latest.idxmax(), latest.max() / latest.sum(), piv.index[-1]),
            "Spend per year, purchase excluded. No gas was logged before {:%b %Y}, and "
            "some is missing since.".format(GAS_LOG_BEGINS))
    ax.yaxis.set_major_formatter(dollars)
    legend_row(ax, ncol=len(CAT_ORDER))


def panel_monthly_miles(ax, df):
    """Emphasis chart: the tracked era in accent, interpolated past in gray."""
    miles = monthly_miles(df)
    if miles.empty:
        return
    tracked = miles.index >= FUEL_TRACKING_BEGINS
    # matplotlib 3.4 puts a numpy datetime64 array on the axis as raw
    # nanoseconds, which lands the bars far off-scale. Convert to date numbers.
    x = mdates.date2num(miles.index.to_pydatetime())
    ax.bar(x[tracked], arr(miles[tracked]), width=25, align="edge", color=S1_BLUE,
           label="Tracked closely", zorder=3)
    ax.bar(x[~tracked], arr(miles[~tracked]), width=25, align="edge", color=DEEMPHASIS,
           label="Estimated between sparse readings", zorder=3)
    ax.xaxis_date()
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    pace = current_pace(df) * 30.44
    ax.axhline(pace, color=INK_2, linewidth=1, linestyle="--", zorder=4)
    # Sit the label over the lowest year of bars, where it has clear space.
    quiet = miles.rolling(12, center=True).max().idxmin()
    if pd.isna(quiet):
        quiet = miles.index[0]
    ax.annotate("Current pace {:,.0f}".format(pace),
                xy=(mdates.date2num(quiet.to_pydatetime()), pace), xytext=(0, 5),
                textcoords="offset points", fontsize=9, color=INK_2, ha="center")

    ax.set_ylim(0, miles.max() * 1.1)
    peak = miles[tracked] if tracked.any() else miles
    heading(ax, "{:%B %Y} was the busiest month, about {:,.0f} miles".format(
                peak.idxmax(), peak.max()),
            "Miles driven per month, spread evenly between odometer readings.")
    ax.yaxis.set_major_formatter(thousands)
    legend_row(ax, ncol=2)


def panel_oil(ax, df):
    """Oil-change intervals against the guideline, including the open one."""
    all_oc = oil_changes(df)
    oc = all_oc.dropna(subset=["Interval"])

    labels = [d.strftime("%b %Y") + (" *" if e else "")
              for d, e in zip(oc["Date"], oc["Estimated"])]
    vals = list(oc["Interval"])
    late = sum(v > OIL_CHANGE_INTERVAL for v in vals)

    # The interval still running: last logged change -> current odometer.
    labels.append("Since {:%b %d}".format(all_oc.iloc[-1]["Date"]))
    vals.append(open_oil_miles(df))
    colors = [CRITICAL if v > OIL_CHANGE_INTERVAL else NEUTRAL for v in vals]

    bars = ax.barh(range(len(vals)), vals, color=colors, height=0.68, zorder=3)
    bars[-1].set_hatch("////")
    bars[-1].set_edgecolor(CARD)
    bars[-1].set_linewidth(0)

    ax.plot([OIL_CHANGE_INTERVAL] * 2, [-0.45, len(vals) - 0.4], color=INK,
            linewidth=1.2, linestyle="--", zorder=4)
    ax.text(OIL_CHANGE_INTERVAL, -0.75, "{:,}-mile guideline".format(OIL_CHANGE_INTERVAL),
            fontsize=9, color=INK_2, ha="center", va="center", zorder=5, bbox=backing())

    # Each value goes inside its bar end, or just outside when it would not fit
    # or would land on the guideline. The hatched bar prefers outside, for contrast.
    pad = max(vals) * 0.008
    room = max(vals) * 0.09  # width of a value label
    for i, v in enumerate(vals):
        is_open = i == len(vals) - 1
        hits_inside = v - room < OIL_CHANGE_INTERVAL < v
        hits_outside = v <= OIL_CHANGE_INTERVAL < v + room
        inside = v > room and not hits_inside and (not is_open or hits_outside)
        ax.text(v - pad if inside else v + pad, i, "{:,.0f}".format(v),
                va="center", ha="right" if inside else "left", fontsize=9,
                weight="bold", zorder=6,
                color=CARD if inside and not is_open else INK,
                bbox=backing(1) if inside and is_open else None)

    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)
    ax.set_ylim(len(vals) - 0.4, -1.2)
    ax.set_xlim(0, max(vals) * 1.03)
    heading(ax, "{} of {} oil changes ran past {:,} miles".format(
                late, len(oc), OIL_CHANGE_INTERVAL),
            "Miles since the previous change. Red is over the guideline, hatched is still "
            "running, * uses an estimated odometer.")
    ax.xaxis.set_major_formatter(thousands)
    ax.grid(False, axis="y")
    ax.grid(axis="x", color=GRID, linewidth=0.8)


def panel_cost_per_mile(ax, df):
    """Trailing cost per mile, fuel and non-fuel kept separate and honest."""
    d = df[~df["IsPurchase"]].dropna(subset=["Odo"]).copy()
    d = d[d["MilesOwned"] > 0]

    allin = d["Amount"].fillna(0).cumsum() / d["MilesOwned"]
    nonfuel = d["Amount"].where(d["Group"] != "Gas", 0).fillna(0).cumsum() / d["MilesOwned"]
    shade_unlogged_fuel(ax, d)

    # Before the first gas entry the two series are identical by construction,
    # so draw the blue line only from the entry just before they diverge.
    has_gas = (d["Group"] == "Gas").cumsum() > 0
    split = has_gas | has_gas.shift(-1, fill_value=False)
    ax.plot(arr(d.loc[split, "Odo"]), arr(allin[split]), color=S1_BLUE,
            linewidth=2, zorder=4)
    ax.plot(arr(d["Odo"]), arr(nonfuel), color=S2_ORANGE, linewidth=2, zorder=3)

    end = d["Odo"].iloc[-1]
    for series, color, name in ((allin, S1_BLUE, "with gas"),
                                (nonfuel, S2_ORANGE, "without gas")):
        ax.plot([end], [series.iloc[-1]], marker="o", markersize=7, color=color,
                markeredgecolor=CARD, markeredgewidth=1.2, zorder=5)
        ax.annotate("${:.3f}\n{}".format(series.iloc[-1], name),
                    xy=(end, series.iloc[-1]), xytext=(8, 0),
                    textcoords="offset points", fontsize=9, color=INK, va="center")

    lo = d["Odo"].min()
    ax.set_xlim(lo - (end - lo) * 0.02, end + (end - lo) * 0.17)
    ax.set_ylim(0, max(allin.max(), nonfuel.max()) * 1.12)
    ax.set_xticks([t for t in range(0, int(end) + 1, 10000) if t >= lo])
    ax.text(lo + 700, ax.get_ylim()[1] * 0.97, "No gas logged",
            fontsize=9, color=INK_MUTED, va="top")
    heading(ax, "Logged gas lifts cost per mile from ${:.3f} to ${:.3f}".format(
                nonfuel.iloc[-1], allin.iloc[-1]),
            "Total spend so far / miles owned, purchase excluded. True cost is higher: "
            "some gas is missing.")
    ax.set_xlabel("Odometer (miles)", fontsize=9, color=INK_2)
    ax.xaxis.set_major_formatter(thousands)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: "${:.2f}".format(v)))


def fuel_axes(ax, fl):
    """Shared frame for the two fuel panels: same date span, so they read as a pair."""
    dates = fl.loc[fl["Gallons"].notna(), "Date"]
    start = dates.min() if len(dates) else FUEL_TRACKING_BEGINS
    end = dates.max() if len(dates) else fl["Date"].max()
    if pd.isna(end) or end <= start:
        end = start + pd.Timedelta(days=30)
    span = end - start
    # The extra room on the right holds the latest-value label.
    ax.set_xlim(mdates.date2num((start - span * 0.04).to_pydatetime()),
                mdates.date2num((end + span * 0.14).to_pydatetime()))
    ax.xaxis_date()
    locator = mdates.AutoDateLocator(minticks=3, maxticks=8)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator, show_offset=False))


def fuel_points(ax, fl, col, fmt, average_fmt, average):
    """One series of per-fill dots against its pooled average."""
    pts = fl.dropna(subset=[col])
    if pts.empty:
        ax.text(0.5, 0.5, "No fill-ups with gallons logged yet",
                transform=ax.transAxes, ha="center", va="center",
                fontsize=10, color=INK_MUTED)
        ax.set_yticks([])
        return

    x = mdates.date2num(pts["Date"].dt.to_pydatetime())
    y = arr(pts[col])
    ax.plot(x, y, color=S1_BLUE, linewidth=2, marker="o", markersize=7,
            markerfacecolor=S1_BLUE, markeredgecolor=CARD,
            markeredgewidth=1.2, zorder=3)

    lo, hi = y.min(), y.max()
    pad = max((hi - lo) * 0.2, hi * 0.05)
    ax.set_ylim(max(0, lo - pad), hi + pad)

    if len(pts) >= 2:
        ax.axhline(average, color=INK_MUTED, linewidth=1, linestyle="--", zorder=2)
        # Label at the left edge, on whichever side the first point is not.
        above = y[0] < average
        ax.annotate(average_fmt.format(average), xy=(ax.get_xlim()[0], average),
                    xytext=(4, 5 if above else -5), textcoords="offset points",
                    fontsize=9, color=INK_2, va="bottom" if above else "top",
                    zorder=2.5, bbox=backing(1))

    ax.annotate(fmt.format(y[-1]), xy=(x[-1], y[-1]), xytext=(9, 0),
                textcoords="offset points", fontsize=11, color=INK,
                weight="bold", va="center")


def panel_price_per_gallon(ax, df):
    fl = fuel_log(df)
    fuel_axes(ax, fl)
    g = fl.dropna(subset=["PricePerGal"])
    average = g["Amount"].sum() / g["Gallons"].sum() if len(g) else None
    fuel_points(ax, fl, "PricePerGal", "${:.2f}", "Average ${:.2f}", average)
    title = "Price paid per gallon"
    if len(g) >= 2:
        last = g["PricePerGal"].iloc[-1]
        title = "The last fill-up cost ${:.2f} a gallon, {} average".format(
            last, "below" if last < average else "above")
    heading(ax, title, "Price per gallon at each fill-up; average is weighted by gallons."
                       + since(g))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: "${:.2f}".format(v)))


def panel_mpg(ax, df):
    fl = fuel_log(df)
    fuel_axes(ax, fl)
    m = fl.dropna(subset=["MPG"])
    average = pooled_mpg(df)
    fuel_points(ax, fl, "MPG", "{:.1f}", "Average {:.1f}", average)
    heading(ax, "Fuel economy averages {:.1f} mpg over {} fill-ups".format(average, len(m))
                if len(m) >= 2 else "Fuel economy",
            "Miles per gallon, fill to fill. Single points are exact only when the tank "
            "is topped off.")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: "{:.0f}".format(v)))


def since(pts):
    return " Gallons logged since {:%b %Y}.".format(pts["Date"].min()) if len(pts) else ""


def pooled_mpg(df):
    """Total miles / total gallons, or None until gallons are logged."""
    m = fuel_log(df).dropna(subset=["MPG"])
    return m["Interval"].sum() / m["Gallons"].sum() if len(m) else None


def open_oil_miles(df):
    """Miles driven since the last logged oil change."""
    return df["Odo"].max() - oil_changes(df).iloc[-1]["Odo"]


def kpi_row(fig, df, top, h):
    """Headline figures as text. A single number is not a chart."""
    purchase = df.loc[df["IsPurchase"], "Amount"].sum()
    running = df.loc[~df["IsPurchase"], "Amount"].sum()
    miles = df["Odo"].max() - df["Odo"].min()
    years = (df["Date"].max() - df["Date"].min()).days / 365.25
    rate = current_pace(df)
    mpg = pooled_mpg(df)
    oil_left = OIL_CHANGE_INTERVAL - open_oil_miles(df)

    tiles = [
        ("Miles driven", "{:,.0f}".format(miles),
         "over {:.1f} years of ownership".format(years)),
        ("Running cost", "${:,.0f}".format(running),
         "excludes the ${:,.0f} purchase".format(purchase)),
        ("All-in cost per mile", "${:.3f}".format((purchase + running) / miles),
         "purchase included"),
        ("Current pace", "{:,.0f} mi/mo".format(rate * 30.44),
         "about {:,.0f} mi/yr".format(rate * 365.25)),
        ("Fuel economy", "{:.1f} mpg".format(mpg) if mpg else "\u2013",
         "total miles / total gallons" if mpg else "no gallons logged yet"),
        ("Next oil change", "{:,.0f} mi".format(abs(oil_left)),
         "left of {:,}".format(OIL_CHANGE_INTERVAL) if oil_left >= 0
         else "overdue by this much"),
    ]
    w = (FIG_W - 2 * MARGIN - (len(tiles) - 1) * GUTTER) / len(tiles)
    for i, (label, value, sub) in enumerate(tiles):
        x = MARGIN + i * (w + GUTTER)
        card(fig, x, top, w, h)
        overdue = label == "Next oil change" and oil_left < 0
        fig_text(fig, x + 0.2, top + 0.32, label, fontsize=9.5, color=INK_2)
        fig_text(fig, x + 0.2, top + 0.73, value, fontsize=21, weight="bold",
                 color=CRITICAL if overdue else INK)
        fig_text(fig, x + 0.2, top + 0.98, sub, fontsize=8.5, color=INK_MUTED)


# ---------------------------------------------------------------- report

def table_view(df):
    """Text table behind the charts - the required relief for low-contrast hues."""
    d = df[~df["IsPurchase"]].copy()
    d["Year"] = d["Date"].dt.year
    piv = (d.pivot_table(index="Year", columns="Group", values="Amount", aggfunc="sum")
             .reindex(columns=CAT_ORDER).fillna(0))
    piv["TOTAL"] = piv.sum(axis=1)
    print("\nSpend by year and category ($)")
    print(piv.round(2).to_string())

    oc = oil_changes(df)
    print("\nOil changes  (OdoMeasured False = mileage interpolated, not recorded)")
    print(oc.round(0).fillna({"Interval": 0}).to_string(index=False))

    fl = fuel_log(df).dropna(subset=["Gallons"])
    print("\nFill-ups with gallons  (Interval = miles since previous gas entry)")
    if fl.empty:
        print("  none yet")
    else:
        print(fl[["Date", "Odo", "Vendor", "Amount", "Gallons", "Interval",
                  "PricePerGal", "MPG"]].round(3).to_string(index=False))

    last = oc.iloc[-1]
    open_miles = df["Odo"].max() - last["Odo"]
    if open_miles > OIL_CHANGE_INTERVAL:
        print("\n!! {:,.0f} miles since the last logged oil change ({:,}-mi guideline)."
              "\n   Last logged: {} at {:,.0f} miles."
              .format(open_miles, OIL_CHANGE_INTERVAL,
                      last["Date"].date(), last["Odo"]))


def main():
    df = load()

    fig = plt.figure(figsize=(FIG_W, FIG_H), facecolor=PAGE)
    fig_text(fig, MARGIN, 0.62, "Nissan cost of ownership", fontsize=21,
             color=INK, weight="bold")
    fig_text(fig, MARGIN, 0.9, "{:%b %Y} to {:%b %d, %Y}".format(
                 df["Date"].min(), df["Date"].max()), fontsize=10.5, color=INK_2)
    kpi_row(fig, df, top=KPI_TOP, h=KPI_H)

    full = FIG_W - 2 * MARGIN
    half = (full - GUTTER) / 2
    right = MARGIN + half + GUTTER
    tops = []
    top = KPI_TOP + KPI_H + GUTTER
    for h in ROW_H:
        tops.append(top)
        top += h + GUTTER

    panel_cumulative(chart_card(fig, MARGIN, tops[0], full, ROW_H[0], foot=0.62), df)
    panel_by_category(chart_card(fig, MARGIN, tops[1], half, ROW_H[1], head=1.1), df)
    panel_monthly_miles(chart_card(fig, right, tops[1], half, ROW_H[1], head=1.1), df)
    panel_oil(chart_card(fig, MARGIN, tops[2], half, ROW_H[2], head=0.8, left=1.15), df)
    panel_cost_per_mile(chart_card(fig, right, tops[2], half, ROW_H[2], foot=0.62), df)
    panel_price_per_gallon(chart_card(fig, MARGIN, tops[3], half, ROW_H[3]), df)
    panel_mpg(chart_card(fig, right, tops[3], half, ROW_H[3]), df)

    fig_text(fig, MARGIN, FIG_H - 0.25,
             "Source: Car_Expenses.xlsx, {} entries".format(len(df)),
             fontsize=8.5, color=INK_MUTED)

    fig.savefig(OUT_PNG, dpi=144, facecolor=PAGE)
    print("wrote", OUT_PNG)
    table_view(df)
    if SHOW:
        plt.show()


if __name__ == "__main__":
    main()
