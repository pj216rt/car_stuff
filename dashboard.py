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
from matplotlib.ticker import FuncFormatter

# ---------------------------------------------------------------- config

HERE = Path(__file__).resolve().parent
WORKBOOK = HERE / "Car_Expenses.xlsx"
OUT_PNG = HERE / "dashboard.png"
SHOW = "--no-show" not in sys.argv

# Gas was not logged until 2026-02. Any cost/mile number spanning the earlier
# years is therefore missing its largest component; panels that would imply
# otherwise get shaded or labelled rather than quietly averaged.
FUEL_TRACKING_BEGINS = pd.Timestamp("2026-02-01")

# 2022-04-27 reads 67,091 but is bracketed by 64,225 (Jun 2022) and 66,958
# (Sep 2022) - it cannot be right, and it manufactures a 2,866-mile backward
# jump plus a negative oil-change interval. Dropping just the odometer value
# (the row's dollars are kept) is the smallest fix. Set False to see it raw.
DROP_BAD_ODOMETER = True
BAD_ODOMETER = [(pd.Timestamp("2022-04-27"), 67091)]

OIL_CHANGE_INTERVAL = 5000  # guideline, miles

# Header and footer are placed in inches from the figure edge, so adding a
# panel row (taller figure) doesn't stretch the gaps between the KPI lines.
FIG_W, FIG_H = 15, 14.5


def from_top(inches):
    return 1 - inches / FIG_H

# ---------------------------------------------------------------- palette
# Documented data-viz palette, light mode. Categorical slots assigned in fixed
# order, never cycled. Validated on the adjacent pairlist: worst CVD dE 9.1
# (protan), worst normal-vision dE 19.6. Three hues land under 3:1 against the
# surface, so the direct value labels below are mandatory, not decorative.

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
INK_MUTED = "#8a8984"
GRID = "#e6e5e1"

S1_BLUE = "#2a78d6"
S2_ORANGE = "#eb6834"
S3_AQUA = "#1baf7a"
S4_YELLOW = "#eda100"
S5_MAGENTA = "#e87ba4"
DEEMPHASIS = "#bdbcb6"
CRITICAL = "#e34948"

CAT_ORDER = ["Gas", "Oil Change", "Repair & Maintenance", "Car Wash", "Registration"]
CAT_COLOR = dict(zip(CAT_ORDER, [S1_BLUE, S2_ORANGE, S3_AQUA, S4_YELLOW, S5_MAGENTA]))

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


# ---------------------------------------------------------------- panels

def style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=8, length=3, color=GRID)
    ax.grid(True, color=GRID, linewidth=0.8, alpha=0.9)
    ax.set_axisbelow(True)


def panel_cumulative(ax, df):
    """Headline: running cost accumulating over mileage, all 6.5 years."""
    style(ax)
    d = df[~df["IsPurchase"]].dropna(subset=["Odo"])

    pre = d[d["Date"] < FUEL_TRACKING_BEGINS]
    if len(pre):
        ax.axvspan(d["Odo"].min(), pre["Odo"].max(), color=GRID, alpha=0.55, zorder=0)
        ax.text(d["Odo"].min() + 1200, d["CumRunning"].max() * 0.95,
                "fuel not logged in this era\ncost/mile here is understated",
                fontsize=8, color=INK_MUTED, va="top", linespacing=1.5)

    ax.plot(arr(d["Odo"]), arr(d["CumRunning"]), color=S1_BLUE, linewidth=2,
            marker="o", markersize=4.5, markerfacecolor=S1_BLUE,
            markeredgecolor=SURFACE, markeredgewidth=1.2, zorder=3)

    # Name only the expensive events - a label on every point is noise.
    for _, r in d.nlargest(4, "Amount").iterrows():
        note = r["SubCategory"] if pd.notna(r["SubCategory"]) else r["Group"]
        ax.annotate("${:,.0f}  {}".format(r["Amount"], note),
                    xy=(r["Odo"], r["CumRunning"]), xytext=(9, -15),
                    textcoords="offset points", fontsize=7.5, color=INK_2,
                    arrowprops=dict(arrowstyle="-", color=INK_MUTED, linewidth=0.7))

    last = d.iloc[-1]
    ax.annotate("${:,.0f}".format(last["CumRunning"]),
                xy=(last["Odo"], last["CumRunning"]), xytext=(6, 7),
                textcoords="offset points", fontsize=10.5, color=INK, weight="bold")

    ax.set_title("Running cost accumulates with mileage", fontsize=11,
                 color=INK, weight="bold", loc="left", pad=8)
    ax.set_xlabel("Odometer (miles)", fontsize=8.5, color=INK_2)
    ax.set_ylabel("Cumulative running cost", fontsize=8.5, color=INK_2)
    ax.xaxis.set_major_formatter(thousands)
    ax.yaxis.set_major_formatter(dollars)


def panel_by_category(ax, df):
    """Part-to-whole per year: stacked bars, totals labelled."""
    style(ax)
    d = df[~df["IsPurchase"]].copy()
    d["Year"] = d["Date"].dt.year
    piv = (d.pivot_table(index="Year", columns="Group", values="Amount", aggfunc="sum")
             .reindex(columns=CAT_ORDER).fillna(0))

    years = piv.index.astype(str).to_numpy()
    bottom = np.zeros(len(piv))
    for cat in CAT_ORDER:
        vals = piv[cat].to_numpy()
        # A 2px surface-coloured edge keeps stacked segments from bleeding together.
        ax.bar(years, vals, bottom=bottom, color=CAT_COLOR[cat], label=cat,
               width=0.68, edgecolor=SURFACE, linewidth=2, zorder=3)
        bottom += vals

    for x, total in zip(years, bottom):
        ax.text(x, total + bottom.max() * 0.025, "${:,.0f}".format(total),
                ha="center", fontsize=8, color=INK, weight="bold")

    ax.set_ylim(0, bottom.max() * 1.3)
    ax.set_title("Where the money went, by year", fontsize=11, color=INK,
                 weight="bold", loc="left", pad=8)
    ax.set_ylabel("Spend (excl. purchase)", fontsize=8.5, color=INK_2)
    ax.yaxis.set_major_formatter(dollars)
    ax.legend(fontsize=7.5, frameon=False, loc="upper left", ncol=2,
              handlelength=1.1, columnspacing=1.0).set_zorder(5)


def panel_monthly_miles(ax, df):
    """Emphasis chart: the tracked era in accent, interpolated past in gray."""
    style(ax)
    miles = monthly_miles(df)
    if miles.empty:
        return
    tracked = miles.index >= FUEL_TRACKING_BEGINS
    # matplotlib 3.4 puts a numpy datetime64 array on the axis as raw
    # nanoseconds, which lands the bars far off-scale. Convert to date numbers.
    x = mdates.date2num(miles.index.to_pydatetime())
    ax.bar(x[~tracked], arr(miles[~tracked]), width=26, color=DEEMPHASIS,
           label="interpolated across sparse readings", zorder=3)
    ax.bar(x[tracked], arr(miles[tracked]), width=26, color=S1_BLUE,
           label="densely tracked (2026)", zorder=3)
    ax.xaxis_date()

    pace = current_pace(df) * 30.44
    ax.axhline(pace, color=INK_MUTED, linewidth=1, linestyle="--", zorder=4)
    ax.text(x[0], pace, " {:,.0f} mi/mo current pace".format(pace),
            fontsize=7.5, color=INK_2, va="bottom", ha="left")

    ax.set_ylim(0, miles.max() * 1.32)
    ax.set_title("Miles driven per month", fontsize=11, color=INK,
                 weight="bold", loc="left", pad=8)
    ax.set_ylabel("Miles", fontsize=8.5, color=INK_2)
    ax.yaxis.set_major_formatter(thousands)
    ax.legend(fontsize=7.5, frameon=False, loc="upper left")


def panel_oil(ax, df):
    """Oil-change intervals against the guideline, including the open one."""
    style(ax)
    all_oc = oil_changes(df)
    oc = all_oc.dropna(subset=["Interval"])

    labels = [d.strftime("%b %Y") + (" *" if e else "")
              for d, e in zip(oc["Date"], oc["Estimated"])]
    vals = list(oc["Interval"])
    colors = [CRITICAL if v > OIL_CHANGE_INTERVAL else S2_ORANGE for v in vals]

    # The interval still running: last logged change -> current odometer.
    open_miles = df["Odo"].max() - all_oc.iloc[-1]["Odo"]
    labels.append("now (open)")
    vals.append(open_miles)
    colors.append(CRITICAL if open_miles > OIL_CHANGE_INTERVAL else S2_ORANGE)

    bars = ax.barh(range(len(vals)), vals, color=colors, height=0.62, zorder=3)
    bars[-1].set_hatch("///")
    bars[-1].set_edgecolor(SURFACE)
    if oc["Estimated"].any():
        ax.text(0, len(vals) - 0.15, "* odometer estimated for this interval",
                fontsize=7, color=INK_MUTED, va="top", zorder=5,
                bbox=dict(facecolor=SURFACE, edgecolor="none", pad=1.5))

    ax.axvline(OIL_CHANGE_INTERVAL, color=INK_2, linewidth=1.2,
               linestyle="--", zorder=4)
    # Surface-coloured box so the guideline doesn't strike through its own label.
    ax.text(OIL_CHANGE_INTERVAL, -0.85, "{:,}-mi guideline".format(OIL_CHANGE_INTERVAL),
            fontsize=7.5, color=INK_2, ha="center", zorder=5,
            bbox=dict(facecolor=SURFACE, edgecolor="none", pad=1.5))

    for i, v in enumerate(vals):
        label = "{:,.0f}".format(v)
        # The open bar can be ~0 right after a service; a bare "0" reads as missing.
        if i == len(vals) - 1:
            label += "  since {:%b %d}".format(all_oc.iloc[-1]["Date"])
        ax.text(v + max(vals) * 0.015, i, label, va="center",
                fontsize=7.5, color=INK)

    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=7.5)
    ax.set_ylim(len(vals) + 0.35, -1.3)
    ax.set_xlim(0, max(vals) * 1.16)
    ax.set_title("Miles between oil changes", fontsize=11, color=INK,
                 weight="bold", loc="left", pad=8)
    ax.set_xlabel("Miles", fontsize=8.5, color=INK_2)
    ax.xaxis.set_major_formatter(thousands)
    ax.grid(axis="y", visible=False)


def panel_cost_per_mile(ax, df):
    """Trailing cost per mile, fuel and non-fuel kept separate and honest."""
    style(ax)
    d = df[~df["IsPurchase"]].dropna(subset=["Odo"]).copy()
    d = d[d["MilesOwned"] > 0]

    allin = d["Amount"].fillna(0).cumsum() / d["MilesOwned"]
    nonfuel = d["Amount"].where(d["Group"] != "Gas", 0).fillna(0).cumsum() / d["MilesOwned"]

    pre = d[d["Date"] < FUEL_TRACKING_BEGINS]
    if len(pre):
        ax.axvspan(d["Odo"].min(), pre["Odo"].max(), color=GRID, alpha=0.55, zorder=0)

    # Before fuel was logged the two series are identical by construction, so
    # the blue line would sit hidden under the orange one and read as a glitch.
    # Draw it only where it actually diverges, and say why.
    split = d["Date"] >= FUEL_TRACKING_BEGINS
    ax.plot(arr(d.loc[split, "Odo"]), arr(allin[split]), color=S1_BLUE,
            linewidth=2, label="all logged costs", zorder=4)
    ax.plot(arr(d["Odo"]), arr(nonfuel), color=S2_ORANGE, linewidth=2,
            label="non-fuel only", zorder=3)
    ax.text(d["Odo"].min(), ax.get_ylim()[1] * 0.02,
            " the two series only separate once fuel starts being logged",
            fontsize=7, color=INK_MUTED, va="bottom")

    for series, color in ((allin, S1_BLUE), (nonfuel, S2_ORANGE)):
        ax.annotate("${:.3f}".format(series.iloc[-1]),
                    xy=(d["Odo"].iloc[-1], series.iloc[-1]), xytext=(5, 0),
                    textcoords="offset points", fontsize=8.5, color=color,
                    weight="bold", va="center")

    ax.set_title("Trailing cost per mile", fontsize=11, color=INK,
                 weight="bold", loc="left", pad=8)
    ax.set_xlabel("Odometer (miles)", fontsize=8.5, color=INK_2)
    ax.set_ylabel("$ per mile", fontsize=8.5, color=INK_2)
    ax.xaxis.set_major_formatter(thousands)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: "${:.2f}".format(v)))
    # Upper right sat on top of the 2026 lines; the early years leave room here.
    ax.legend(fontsize=7.5, frameon=False, loc="upper left")


def fuel_axes(ax, df):
    """Shared frame for the two fuel panels: same date span, so they read as a pair."""
    style(ax)
    start = FUEL_TRACKING_BEGINS - pd.Timedelta(days=5)
    end = df["Date"].max() + pd.Timedelta(days=12)
    ax.set_xlim(mdates.date2num(start.to_pydatetime()),
                mdates.date2num(end.to_pydatetime()))
    ax.xaxis_date()
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))


def fuel_points(ax, fl, col, fmt, title, ylabel, pooled=None, pooled_label=""):
    """One series of per-fill dots; sparse by design until gallons pile up."""
    ax.set_title(title, fontsize=11, color=INK, weight="bold", loc="left", pad=8)
    ax.set_ylabel(ylabel, fontsize=8.5, color=INK_2)
    pts = fl.dropna(subset=[col])
    if pts.empty:
        ax.text(0.5, 0.5, "no fill-ups with gallons logged yet",
                transform=ax.transAxes, ha="center", va="center",
                fontsize=9, color=INK_MUTED)
        ax.set_yticks([])
        return

    x = mdates.date2num(pts["Date"].dt.to_pydatetime())
    y = arr(pts[col])
    ax.plot(x, y, color=S1_BLUE, linewidth=2, marker="o", markersize=6,
            markerfacecolor=S1_BLUE, markeredgecolor=SURFACE,
            markeredgewidth=1.2, zorder=3)

    lo, hi = y.min(), y.max()
    pad = max((hi - lo) * 0.35, hi * 0.15)
    ax.set_ylim(max(0, lo - pad), hi + pad)

    if pooled is not None and len(pts) >= 2:
        ax.axhline(pooled, color=INK_MUTED, linewidth=1, linestyle="--", zorder=2)
        ax.text(ax.get_xlim()[0], pooled, " " + pooled_label.format(pooled),
                fontsize=7.5, color=INK_2, va="bottom", ha="left")

    ax.annotate(fmt.format(y[-1]), xy=(x[-1], y[-1]), xytext=(-8, 8),
                textcoords="offset points", fontsize=10, color=INK,
                weight="bold", ha="right")

    first = pts["Date"].min()
    ax.text(0.01, 0.04,
            "{} fill-up{} with gallons, logged from {:%b %d}; earlier fills "
            "have none".format(len(pts), "" if len(pts) == 1 else "s", first),
            transform=ax.transAxes, fontsize=7, color=INK_MUTED, va="bottom")


def panel_price_per_gallon(ax, df):
    fuel_axes(ax, df)
    fl = fuel_log(df)
    g = fl.dropna(subset=["PricePerGal"])
    pooled = g["Amount"].sum() / g["Gallons"].sum() if len(g) else None
    fuel_points(ax, fl, "PricePerGal", "${:.2f}/gal", "Price paid per gallon",
                "$ per gallon", pooled, "${:.2f}/gal average, weighted by gallons")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: "${:.2f}".format(v)))


def panel_mpg(ax, df):
    fuel_axes(ax, df)
    fl = fuel_log(df)
    m = fl.dropna(subset=["MPG"])
    pooled = m["Interval"].sum() / m["Gallons"].sum() if len(m) else None
    fuel_points(ax, fl, "MPG", "{:.1f} mpg", "Fuel economy, fill to fill",
                "Miles per gallon", pooled, "{:.1f} mpg pooled (total miles / total gallons)")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: "{:.0f}".format(v)))
    ax.text(0.99, 0.96, "exact only when each fill tops off the tank",
            transform=ax.transAxes, fontsize=7, color=INK_MUTED,
            ha="right", va="top")


def kpi_row(fig, df):
    """Headline figures as text. A single number is not a chart."""
    purchase = df.loc[df["IsPurchase"], "Amount"].sum()
    running = df.loc[~df["IsPurchase"], "Amount"].sum()
    miles = df["Odo"].max() - df["Odo"].min()
    years = (df["Date"].max() - df["Date"].min()).days / 365.25

    rate = current_pace(df)

    tiles = [
        ("MILES DRIVEN", "{:,.0f}".format(miles),
         "over {:.1f} years of ownership".format(years)),
        ("RUNNING COST", "${:,.0f}".format(running),
         "excludes the ${:,.0f} purchase".format(purchase)),
        ("ALL-IN PER MILE", "${:.3f}".format((purchase + running) / miles),
         "purchase included"),
        ("CURRENT PACE", "{:,.0f} mi/mo".format(rate * 30.44),
         "about {:,.0f} mi/yr".format(rate * 365.25)),
    ]
    for i, (label, value, sub) in enumerate(tiles):
        x = 0.06 + i * 0.235
        fig.text(x, from_top(0.52), label, fontsize=8, color=INK_MUTED)
        fig.text(x, from_top(1.06), value, fontsize=22, color=INK, weight="bold")
        fig.text(x, from_top(1.29), sub, fontsize=7.5, color=INK_2)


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

    fig = plt.figure(figsize=(FIG_W, FIG_H), facecolor=SURFACE)
    gs = fig.add_gridspec(4, 2, height_ratios=[1.15, 1, 1, 0.9],
                          left=0.065, right=0.96, top=from_top(1.78),
                          bottom=0.78 / FIG_H, hspace=0.42, wspace=0.20)

    fig.text(0.06, from_top(0.21), "Nissan \u2014 cost of ownership", fontsize=15,
             color=INK, weight="bold")
    kpi_row(fig, df)

    panel_cumulative(fig.add_subplot(gs[0, :]), df)
    panel_by_category(fig.add_subplot(gs[1, 0]), df)
    panel_monthly_miles(fig.add_subplot(gs[1, 1]), df)
    panel_oil(fig.add_subplot(gs[2, 0]), df)
    panel_cost_per_mile(fig.add_subplot(gs[2, 1]), df)
    panel_price_per_gallon(fig.add_subplot(gs[3, 0]), df)
    panel_mpg(fig.add_subplot(gs[3, 1]), df)

    gal = df.loc[df["Gallons"].notna(), "Date"]
    gal_note = ("gallons logged from {:%b %Y}".format(gal.min())
                if len(gal) else "no gallons logged yet")
    fig.text(0.06, 0.18 / FIG_H,
             "Source: Car_Expenses.xlsx  \u00b7  {} entries, {} to {}  \u00b7  "
             "gas logged from Feb 2026 onward  \u00b7  {}".format(
                 len(df), df["Date"].min().date(), df["Date"].max().date(), gal_note),
             fontsize=7.5, color=INK_MUTED)

    fig.savefig(OUT_PNG, dpi=144, facecolor=SURFACE)
    print("wrote", OUT_PNG)
    table_view(df)
    if SHOW:
        plt.show()


if __name__ == "__main__":
    main()
