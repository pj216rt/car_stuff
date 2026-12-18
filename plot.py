import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

df = pd.read_excel("J:/Nissan Stuff/Car_Expenses.xlsx", header=1)

#need to make sure Date column is actually a date
df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
df["Amount"] = pd.to_numeric(df["Amount ($)"], errors="coerce")
df["Odometer"] = pd.to_numeric(df["Odometer"], errors="coerce")

#filter by date and sort
df = df[df["Date"] >= "2026-01-01"].sort_values("Date").copy()

df = (
    df.dropna(subset=["Date", "Odometer"])
      .loc[lambda x: x["Date"] >= "2026-01-01"]
      .sort_values("Date")
      .copy()
)

if df.empty:
    raise ValueError("No valid rows were found on or after 2026-01-01.")

df["Cumulative Spending"] = df["Amount"].fillna(0).cumsum()
df["Cumulative Mileage"] = df["Odometer"] - df["Odometer"].iloc[0]

df["Cost per Mile"] = (
    df["Cumulative Spending"]
    / df["Cumulative Mileage"].replace(0, np.nan)
)

fig, ax1 = plt.subplots(figsize=(9, 5))

spending_line = ax1.plot(
    df["Date"].to_numpy(),
    df["Cumulative Spending"].to_numpy(dtype=float),
    color="tab:blue",
    marker="o",
    label="Cumulative Spending"
)

ax1.set_xlabel("Date")
ax1.set_ylabel("Cumulative Spending ($)", color="tab:blue")
ax1.tick_params(axis="y", labelcolor="tab:blue")
ax1.grid(True, alpha=0.3)

#Cost per mile on the right-hand axis
ax2 = ax1.twinx()

cost_line = ax2.plot(
    df["Date"].to_numpy(),
    df["Cost per Mile"].to_numpy(dtype=float),
    color="tab:red",
    marker="s",
    label="Cost per Mile"
)

ax2.set_ylabel("Cost per Mile ($/mile)", color="tab:red")
ax2.tick_params(axis="y", labelcolor="tab:red")

#combine the axes
lines = spending_line + cost_line
ax1.legend(
    lines,
    [line.get_label() for line in lines],
    loc="best"
)

ax1.set_title("Car Expenses and Cost per Mile")
fig.autofmt_xdate()
fig.tight_layout()
plt.show()