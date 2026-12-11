import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy import stats

rng = np.random.default_rng(42)

n = 3000

system = rng.choice(
    ["Traditional", "Digital"],
    size=n
)

room_type = rng.choice(
    ["Standard", "Deluxe", "Suite"],
    size=n,
    p=[0.60, 0.30, 0.10]
)

nights = rng.integers(
    1, 15, size=n
)

waiting_time = rng.normal(
    loc=np.where(
        system == "Traditional",
        18,
        12
    ),
    scale=5,
    size=n
)

waiting_time = np.maximum(
    waiting_time, 0.5
)

satisfaction = rng.normal(
    loc=np.where(
        system == "Traditional",
        7.8,
        8.4
    ),
    scale=1.2,
    size=n
)

satisfaction = np.clip(
    satisfaction, 1, 10
)


room_price = np.select(
    [
        room_type == "Standard",
        room_type == "Deluxe",
        room_type == "Suite"
    ],
    [120, 200, 350]
)

extra_spending = rng.normal(
    loc=np.where(
        system == "Traditional",
        95,
        110
    ),
    scale=25,
    size=n
)

extra_spending = np.maximum(
    extra_spending, 0
)

df = pd.DataFrame({
    "Booking_ID": np.arange(1, n + 1),
    "System": system,
    "Room_Type": room_type,
    "Nights": nights,
    "Room_Price": room_price,
    "Waiting_Time": waiting_time.round(2),
    "Satisfaction": satisfaction.round(2),
    "Extra_Spending": extra_spending.round(2)
})

print(df.head())

missing = rng.choice(
    df.index,
    size=50,
    replace=False
)

df.loc[
    missing,
    "Satisfaction"
] = np.nan

df = pd.concat(
    [
        df,
        df.sample(30, random_state=42)
    ],
    ignore_index=True
)

print(df.isnull().sum())

print(df.duplicated().sum())

print(df.shape)

df = df.drop_duplicates()

df = df.dropna()

df = df.reset_index(drop=True)

print(df.shape)
print()
print()



df["Room_Revenue"] = (
    df["Nights"] * df["Room_Price"]
)

df["Total_Revenue"] = (
    df["Room_Revenue"]
    + df["Extra_Spending"]
)

df["Revenue_Per_Night"] = (
    df["Total_Revenue"] / df["Nights"]
)

print(df.head())

print(df.describe().round(2))
print()
print()


x = df["Waiting_Time"].to_numpy()

print("Mean:", np.mean(x))

print("Median:", np.median(x))

print("Variance:", np.var(x, ddof=1))

print("Std:", np.std(x, ddof=1))

print("90th percentile:",
      np.percentile(x, 90))
print()
print()

summary = df.groupby("System").agg(
    Bookings=("Booking_ID", "count"),
    Avg_Waiting=("Waiting_Time", "mean"),
    Avg_Satisfaction=("Satisfaction", "mean"),
    Avg_Spending=("Extra_Spending", "mean"),
    Total_Revenue=("Total_Revenue", "sum")
)

print(summary.round(2))

print(summary.round(2))
print()
print()

pivot = pd.pivot_table(
    df,
    values="Total_Revenue",
    index="Room_Type",
    columns="System",
    aggfunc="mean"
)

print(pivot.round(2))

print()
print()

premium = df[
    (df["Total_Revenue"] > 2000) &
    (df["Satisfaction"] > 8)
]

print(premium.head())

print("Premium customers:",
      len(premium))
print()
print()
digital = df.loc[
    df["System"] == "Digital",
    "Waiting_Time"
]

mean = digital.mean()

std = digital.std()

n = len(digital)

se = std / np.sqrt(n)

t_critical = stats.t.ppf(
    0.975,
    df=n-1
)

margin = t_critical * se

lower = mean - margin

upper = mean + margin

print("Mean:", round(mean, 2))

print("Standard Error:", round(se, 4))

print("Lower Bound:", round(lower, 2))

print("Upper Bound:", round(upper, 2))
print()
print()

traditional = df.loc[
    df["System"] == "Traditional",
    "Waiting_Time"
]

t_stat, p_value = stats.ttest_ind(
    digital,
    traditional,
    equal_var=False
)

print("T-statistic:", t_stat)

print("P-value:", p_value)

alpha = 0.05

if p_value < alpha:
    print("Reject the null hypothesis")
else:
    print("Fail to reject H0")

print()
print()

sat_digital = df.loc[
    df["System"] == "Digital",
    "Satisfaction"
]

sat_traditional = df.loc[
    df["System"] == "Traditional",
    "Satisfaction"
]

result = stats.ttest_ind(
    sat_digital,
    sat_traditional,
    equal_var=False
)

print("T-statistic:", result.statistic)

print("P-value:", result.pvalue)

print("Mean difference:",
      sat_digital.mean()
      - sat_traditional.mean())

print()
print()


spending_digital = df.loc[
    df["System"] == "Digital",
    "Extra_Spending"
]

spending_traditional = df.loc[
    df["System"] == "Traditional",
    "Extra_Spending"
]

result = stats.ttest_ind(
    spending_digital,
    spending_traditional,
    equal_var=False
)

print("T-statistic:", result.statistic)

print("P-value:", result.pvalue)

print("Mean difference:",
      spending_digital.mean()
      - spending_traditional.mean())

print()
ci = result.confidence_interval(
    confidence_level=0.95
)

print("Lower Bound:", round(ci.low, 2))

print("Upper Bound:", round(ci.high, 2))

print()
columns = [
    "Nights",
    "Waiting_Time",
    "Satisfaction",
    "Extra_Spending",
    "Total_Revenue"
]

correlation = df[columns].corr()

print(correlation.round(2))

print()

r, p = stats.pearsonr(
    df["Waiting_Time"],
    df["Satisfaction"]
)

print("Correlation:", r)

print("P-value:", p)

print()

plt.hist(
    traditional,
    bins=30,
    alpha=0.6,
    label="Traditional"
)

plt.hist(
    digital,
    bins=30,
    alpha=0.6,
    label="Digital"
)

plt.xlabel("Waiting Time")

plt.ylabel("Frequency")

plt.title("Hotel Check-in Analysis")

plt.legend()

plt.show()


df.boxplot(
    column="Satisfaction",
    by="System",
    grid=False
)

plt.title("Customer Satisfaction")

plt.suptitle("")

plt.ylabel("Rating")

plt.show()

print()

df.groupby("Room_Type")[
    "Total_Revenue"
].sum().plot(
    kind="bar"
)

plt.title("Revenue by Room Type")

plt.ylabel("Revenue (€)")

plt.xticks(rotation=0)

plt.show()
print()



reduction = (
    (traditional.mean() - digital.mean())
    / traditional.mean()
) * 100

print(round(reduction, 2))

print()

increase = (
    (
        spending_digital.mean()
        - spending_traditional.mean()
    )
    / spending_traditional.mean()
) * 100

print(round(increase, 2))
