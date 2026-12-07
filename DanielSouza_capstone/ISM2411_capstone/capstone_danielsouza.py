"""
ISM2411 Capstone — Small-Business Loan Portfolio Analysis
Author: Daniel Souza
Date:   December 2026

Business Questions:
  1. Which industries make the bank money, and which lose it?
  2. Do riskier borrowers pay enough extra interest to cover the losses?
  3. Do longer-term or larger loans default more often and earn less?
  4. Which Florida region has the best default rate and profit per loan,
     and does its industry mix explain the difference?

AI Disclosure: I used Claude to assist in the topics for questions,
assist in the production of the charts and fixing of code, and overall drafting.
"""

import os

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# Work from the folder this script is in, so the relative paths below
# work no matter where the command is run from.
os.chdir(os.path.dirname(os.path.abspath(__file__)))
os.makedirs("charts", exist_ok=True)

# ── 1. LOAD ───────────────────────────────────────────────────
DATA_FILE = "data/capstone_finance.csv"   # raw file: read only, never overwritten
df = pd.read_csv(DATA_FILE)
print("Raw shape:", df.shape)
print(df.head())
df.info()
print(df.isnull().sum())
print(df.describe())

# Issues observed before cleaning:
#   - column names have spaces and capitals
#   - Loan amount and profit are text with "$", "," and "-$for negatives
#   - Application Date has blanks, other formats, and junk (TBD, pending, ...)
#   - Industry has wrong capitals, extra spaces, and two misspellings
#   - Region (128) and Credit Score (91) have blank cells
#   - 40 duplicate rows
#   - Employees has a maximum of 9999, which is a placeholder

# ── 2. CLEAN ──────────────────────────────────────────────────
# Standardize column names so they are easy to type in code.
df.columns = df.columns.str.lower().str.replace(" ", "_")

# Remove exact duplicate rows: the same loan entered twice would be
# counted twice in every total.
before = len(df)
df = df.drop_duplicates()
print("\nDuplicate rows removed:", before - len(df))

# Money columns: remove "$" and "," so they can be added up.
# The leading minus sign in "-$45.00" is kept.
for col in ["loan_amount", "profit"]:
    df[col] = df[col].str.replace("$", "", regex=False)
    df[col] = df[col].str.replace(",", "", regex=False).astype(float)

# Negative profit is NOT an error here: it is money lost on a default.
# Unlike returns in the retail example, these rows must stay.
print("Loans with negative profit:", (df["profit"] < 0).sum())

# Dates: read all three real formats; junk such as "TBD" becomes blank (NaT).
# These loans are kept because none of the four questions uses the date,
# and dropping them would throw away real money and defaults.
df["application_date"] = pd.to_datetime(
    df["application_date"], format="mixed", errors="coerce"
)
print("Loans with no usable date:", df["application_date"].isna().sum())

# Industry typos: fix spaces and capitals first, then the misspellings.
df["industry"] = df["industry"].str.strip().str.title()
df["industry"] = df["industry"].replace(
    {"Resturants": "Restaurants", "Constrction": "Construction"}
)
print(df["industry"].value_counts())

# Blank region: label "Unknown" so the loan still counts in other questions.
df["region"] = df["region"].fillna("Unknown")

# Blank credit score: left blank on purpose. Filling in the median would put
# invented scores into the middle risk band and distort its default rate.
print("Loans with no credit score:", df["credit_score"].isna().sum())

# Impossible value: 9999 employees is a placeholder. Only the employee count
# is blanked; the rest of the loan record is still usable.
print("Placeholder employee counts:", (df["employees"] == 9999).sum())
df["employees"] = df["employees"].mask(df["employees"] == 9999)

print("Clean shape:", df.shape)

# ── 3. DERIVED COLUMNS ────────────────────────────────────────
# 1 = defaulted, 0 = not, so the average of this column is the default rate.
df["defaulted"] = (df["loan_status"] == "Default").astype(int)
# Split profit into money earned on good loans and money lost on defaults.
df["gain"] = df["profit"].where(df["defaulted"] == 0, 0)
df["loss"] = df["profit"].where(df["defaulted"] == 1, 0)
# Credit score bands (blank scores stay blank and are left out of Question 2).
df["credit_band"] = pd.cut(
    df["credit_score"], bins=[0, 619, 659, 699, 739, 850],
    labels=["Below 620", "620-659", "660-699", "700-739", "740+"],
)
df["size_band"] = pd.cut(
    df["loan_amount"], bins=[0, 49999, 99999, 199999, 500000],
    labels=["Under 50K", "50K-99K", "100K-199K", "200K+"],
)


def summarize(data, column):
    """Loans, default rate and profit for each value of one column."""
    out = data.groupby(column, observed=True).agg(
        loans=("loan_id", "count"),
        default_rate=("defaulted", "mean"),
        avg_rate=("interest_rate", "mean"),
        lent=("loan_amount", "sum"),
        gain=("gain", "sum"),
        loss=("loss", "sum"),
        profit=("profit", "sum"),
        avg_profit=("profit", "mean"),
    )
    out["default_rate"] *= 100
    # Profit per $100 lent lets groups of different sizes be compared fairly.
    out["per_100"] = out["profit"] / out["lent"] * 100
    return out


# Chart colors: blue = money made, red = money lost.
BLUE, RED, GRAY = "#2a78d6", "#e34948", "#8a8984"
sns.set_theme(style="whitegrid")


def finish(filename):
    """Tidy, save BEFORE showing (otherwise the PNG is blank), then show."""
    plt.tight_layout()
    plt.savefig(f"charts/{filename}", dpi=150, bbox_inches="tight")
    plt.show()
    plt.close()


# ── 4. DESCRIPTIVE SUMMARY ───────────────────────────────────
pd.set_option("display.width", 160)
pd.set_option("display.float_format", "{:,.2f}".format)
print("\nDescriptive stats (clean):")
print(df[["loan_amount", "interest_rate", "term_months",
          "credit_score", "employees", "profit"]].describe())
print(f"\nTotal lent:        ${df['loan_amount'].sum():,.0f}")
print(f"Earned (no default): ${df['gain'].sum():,.0f}")
print(f"Lost on defaults:    ${df['loss'].sum():,.0f}")
print(f"Net profit:          ${df['profit'].sum():,.0f}")
print(f"Default rate:        {df['defaulted'].mean():.1%}")
print(df["loan_status"].value_counts())

# ── 5. BUSINESS QUESTION 1 ────────────────────────────────────
# Which industries make the bank money, and which lose it?
q1 = summarize(df, "industry").sort_values("profit")
print("\nQ1: by industry\n", q1)

plt.figure(figsize=(9, 5))
values = q1["profit"] / 1e6
bars = plt.barh(q1.index, values, color=[BLUE if v > 0 else RED for v in values])
plt.bar_label(bars, labels=[f"{'-' if v < 0 else '+'}${abs(v):.2f}M" for v in values],
              padding=4, fontsize=9)
plt.axvline(0, color=GRAY, linewidth=1)
plt.xlim(values.min() * 1.25, values.max() * 1.6)
plt.title("Net Profit by Industry")
plt.xlabel("Net profit to date (millions of dollars)")
plt.ylabel("Industry")
finish("q1_profit_by_industry.png")
# Finding: Restaurants lost $4.61M (19.8% default rate), the largest loss of any
# industry, while Technology earned the most, $1.97M (5.3% default rate).

# ── 6. BUSINESS QUESTION 2 ────────────────────────────────────
# Do riskier borrowers pay enough extra interest to cover the losses?
q2 = summarize(df.dropna(subset=["credit_score"]), "credit_band")
print("\nQ2: by credit score band\n", q2)

fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.8))
bars = left.bar(q2.index.astype(str), q2["default_rate"], color=GRAY)
left.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=9)
left.set_title("Default Rate")
left.set_xlabel("Owner's credit score")
left.set_ylabel("Loans that defaulted (%)")
bars = right.bar(q2.index.astype(str), q2["per_100"],
                 color=[BLUE if v > 0 else RED for v in q2["per_100"]])
right.bar_label(bars, labels=[f"{'-' if v < 0 else '+'}${abs(v):.2f}"
                              for v in q2["per_100"]], padding=3, fontsize=9)
right.axhline(0, color=GRAY, linewidth=1)
right.margins(y=0.12)
right.set_title("Net Profit per $100 Lent")
right.set_xlabel("Owner's credit score")
right.set_ylabel("Net profit per $100 lent (dollars)")
fig.suptitle("Higher Interest Does Not Cover the Losses on Lower-Score Borrowers"
             if (q2["per_100"].iloc[:3] < 0).all() else "Risk and Return by Credit Score")
finish("q2_risk_vs_return.png")
# Finding: No. Scores below 620 paid 13.8% interest (vs. 7.3% for 740+) but
# defaulted 26.6% of the time and lost $6.58 per $100 lent. Every band below
# 700 has lost money so far.

# ── 7. BUSINESS QUESTION 3 ────────────────────────────────────
# Do longer-term or larger loans default more often and earn less?
q3_term = summarize(df, "term_months")
q3_size = summarize(df, "size_band")
print("\nQ3: by term (months)\n", q3_term)
print("\nQ3: by loan size\n", q3_size)

fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
for row, (table, label) in enumerate([(q3_term, "Loan term (months)"),
                                      (q3_size, "Loan size (dollars)")]):
    names = table.index.astype(str)
    left, right = axes[row]
    bars = left.bar(names, table["default_rate"], color=GRAY)
    left.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=9)
    left.set_title(f"Default Rate by {label.split(' (')[0].title()}")
    left.set_ylabel("Loans that defaulted (%)")
    left.margins(y=0.15)
    bars = right.bar(names, table["per_100"],
                     color=[BLUE if v > 0 else RED for v in table["per_100"]])
    right.bar_label(bars, fmt="%.2f", padding=3, fontsize=9)
    right.axhline(0, color=GRAY, linewidth=1)
    right.margins(y=0.15)
    right.set_title(f"Net Profit per $100 Lent by {label.split(' (')[0].title()}")
    right.set_ylabel("Net profit per $100 lent (dollars)")
    left.set_xlabel(label)
    right.set_xlabel(label)
finish("q3_term_and_size.png")
# Finding: No clear pattern. Default rates stay between 9.3% and 11.1% across
# terms and sizes, and profit does not rise or fall steadily with either one.

# ── 8. BUSINESS QUESTION 4 ────────────────────────────────────
# Which region performs best, and does industry mix explain the difference?
q4 = summarize(df, "region")
# "Expected" default rate: what each region would have if every industry in it
# defaulted at the bank-wide rate for that industry. If mix explains the gap,
# expected will be close to actual.
industry_rate = df.groupby("industry")["defaulted"].mean()
df["expected"] = df["industry"].map(industry_rate)
q4["expected_rate"] = df.groupby("region")["expected"].mean() * 100
# "Unknown" is a data gap, not a place, so it is printed but not charted.
print("\nQ4: by region\n", q4)
regions = q4.drop("Unknown").sort_values("default_rate")

fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.8))
x = range(len(regions))
names = [r.replace(" Florida", "\nFlorida") for r in regions.index]
for offset, col, color, label in [(-0.2, "default_rate", BLUE, "Actual"),
                                  (0.2, "expected_rate", "#eda100",
                                   "Expected from industry mix")]:
    bars = left.bar([i + offset for i in x], regions[col], 0.38,
                    color=color, label=label)
    left.bar_label(bars, fmt="%.1f", padding=2, fontsize=9)
left.set_xticks(list(x), names)
left.set_ylim(0, regions[["default_rate", "expected_rate"]].max().max() * 1.35)
left.legend(fontsize=9)
left.set_title("Default Rate: Actual vs. Expected")
left.set_xlabel("Region")
left.set_ylabel("Loans that defaulted (%)")
bars = right.bar(names, regions["avg_profit"],
                 color=[BLUE if v > 0 else RED for v in regions["avg_profit"]])
right.bar_label(bars, labels=[f"{'-' if v < 0 else '+'}${abs(v):,.0f}"
                              for v in regions["avg_profit"]], padding=3, fontsize=9)
right.axhline(0, color=GRAY, linewidth=1)
right.margins(y=0.15)
right.set_title("Average Net Profit per Loan")
right.set_xlabel("Region")
right.set_ylabel("Average net profit per loan (dollars)")
finish("q4_region_performance.png")
# Finding: Tampa Bay is best (9.3% default rate, +$226 per loan). South Florida
# has the highest default rate (11.0%) and Central Florida the lowest profit
# (-$564 per loan). Industry mix predicts only 10.2%-10.5% for every region,
# so it explains little of the gap; the gap is small and could be chance.

# ── 9. SAVE CLEAN DATA ────────────────────────────────────────
df.drop(columns=["gain", "loss", "expected"]).to_csv("data/clean_data.csv", index=False)
print("\nCapstone complete. Clean data saved to data/clean_data.csv")
