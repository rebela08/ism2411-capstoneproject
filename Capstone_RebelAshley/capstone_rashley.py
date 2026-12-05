"""
ISM2411 - Accounts Payable Ledger Analysis
Author: Rebel Ashley
Date: 12-4-26

Business Questions: 
    1. How dependent is the company's spending on a small number of vendors?
    2. Do higher value invoices take longer to process than lower value invoices?
    3. Which expense categories and vendors have the most credit transactions?

"""

from pathlib import Path
import re
import pandas as pd
import matplotlib.pyplot as plt

# ── PATHS / SETTINGS ──────────────────────────────────────────
PROJECT_DIR = Path(__file__).resolve().parent
DATA_FILE = PROJECT_DIR / "data" / "capstone_accounting.csv"
CLEAN_FILE = PROJECT_DIR / "data" / "clean_data.csv"
CHART_DIR = PROJECT_DIR / "charts"
CHART_DIR.mkdir(exist_ok=True)

# ── 1. LOAD ───────────────────────────────────────────────────
df = pd.read_csv(DATA_FILE)
print("Raw shape:", df.shape)
print("\nFirst five rows:")
print(df.head())
print("\nData types and non-null counts:")
df.info()
print("\nMissing values:")
print(df.isna().sum())
print("\nRaw descriptive statistics:")
print(df.describe(include="all").T)

# ── 2. CLEAN ──────────────────────────────────────────────────

#Observed Issues: Column names are inconsistently capitalized and spaced, invoice dates are inconsistent in format and contain blank values, as well as invalid entries that cannot be parsed. Invoice amounts are also stored as text, including the dollar signs and commas, as opposed to numeric values. Furthermore, some invoice amounts are negative, yet do represent credit memos and should be preserved. Expense categories also contain inconsistent capitilization, spacing, and typos. Some text and numeric fields also contain missing values, including department and days_to_pay. The dataset also contains exact duplicate records, as well as impossible placeholders.

# Standardize column names so the script can use organized names.
df.columns = df.columns.str.strip().str.lower().str.replace(r"\s+", "_", regex=True)

# Remove exact duplicate invoice records. The dataset only needs one row in order to hold the data
duplicates_removed = int(df.duplicated().sum())
df = df.drop_duplicates().copy()

# Parse dates using mixed-format inference. This handles the normal ISO-like dates and the occasional alternate date format. Real invalid strings and blanks become NaT rather than being poorly guessed.
df["invoice_date"] = pd.to_datetime(
    df["invoice_date"].astype("string").str.strip(),
    errors="coerce",
    format="mixed"
)

# Convert currency text to numeric, it's important to preserve negative values because negative amounts are credit memos, not automatically bad data.
def parse_money(value):
    if pd.isna(value):
        return float("nan")
    value = str(value).strip().replace("$", "").replace(",", "")
    # Handle the specified form -$45.00 as well as standard negative numbers.
    value = value.replace("-$", "-")
    return pd.to_numeric(value, errors="coerce")

df["amount"] = df["amount"].apply(parse_money)

# Standardized category capitalization and whitespace, then repair the two misspellings identified in the raw frequency counts.
df["expense_category"] = df["expense_category"].astype("string").str.strip().str.title()
df["expense_category"] = df["expense_category"].replace({
    "Office Suplies": "Office Supplies",
    "Sofware": "Software",
})

# Normalize text fields without creating missing department values.
for column in ["vendor", "department", "payment_terms"]:
    df[column] = df[column].astype("string").str.strip()

# Convert days to pay to numeric, as the value 9999 is an impossible placeholder for a normal invoice payment interval in this dataset, so it is easier to mark it missing.
df["days_to_pay"] = pd.to_numeric(df["days_to_pay"], errors="coerce")
impossible_days = int((df["days_to_pay"] == 9999).sum())
df.loc[df["days_to_pay"] == 9999, "days_to_pay"] = pd.NA
# Negative elapsed payment days are also invalid, so it is better to retain the invoice but mark the invalid measurement missing rather than deleting the entire record.
negative_days = int((df["days_to_pay"] < 0).sum())
df.loc[df["days_to_pay"] < 0, "days_to_pay"] = pd.NA

# Keep rows with missing dates/departments/days so valid invoice amounts and vendor/category information are not discarded. Date-based analysis should exclude NaT only within that specific analysis.
df["payment_terms_days"] = (
    df["payment_terms"].astype("string").str.extract(r"(\d+)", expand=False)
)
df["payment_terms_days"] = pd.to_numeric(df["payment_terms_days"], errors="coerce")

# Create useful fields, negative amounts remain in net-spend calculations as credits, and gross invoice and credit memo totals can also be examined separately.
df["invoice_month"] = df["invoice_date"].dt.month
df["invoice_year"] = df["invoice_date"].dt.year
df["invoice_quarter"] = df["invoice_date"].dt.to_period("Q").astype("string")
df["is_credit_memo"] = df["amount"] < 0
df["is_late"] = (
    df["days_to_pay"].notna()
    & df["payment_terms_days"].notna()
    & (df["days_to_pay"] > df["payment_terms_days"])
)

print("\nClean shape:", df.shape)
print("\nClean missing values:")
print(df.isna().sum())
print("\nClean descriptive statistics:")
print(df.describe(include="all").T)
print("\nExpense category counts after standardization:")
print(df["expense_category"].value_counts(dropna=False))
print("\nCleaning audit:")
print({
    "exact_duplicates_removed": duplicates_removed,
    "invalid_or_missing_invoice_dates": int(df["invoice_date"].isna().sum()),
    "missing_amounts_after_conversion": int(df["amount"].isna().sum()),
    "impossible_9999_days_to_pay_replaced": impossible_days,
    "negative_days_to_pay_replaced": negative_days,
})

# ── 3. DERIVED COLUMNS ────────────────────────────────────────

# Extract month and quarter from invoice dates.
df["invoice_month"] = df["invoice_date"].dt.month
df["invoice_quarter"] = df["invoice_date"].dt.quarter

# Identify credit transactions, negative amounts represent credits or adjustments.
df["is_credit_memo"] = df["amount"] < 0

# Extract payment terms in days (Net 15, Net 30, Net 60).
df["payment_terms_days"] = (
    df["payment_terms"]
    .astype(str)
    .str.extract(r"(\d+)")
    .astype(float)
)

# Identify late payments, I considered a payment as late when days to pay exceeds the payment terms.
df["is_late"] = (
    df["days_to_pay"].notna() &
    df["payment_terms_days"].notna() &
    (df["days_to_pay"] > df["payment_terms_days"])
)

# Create invoice amount ranges to answer Question 2.
df["invoice_amount_range"] = pd.cut(
    df["amount"].clip(lower=0),
    bins=[0, 500, 2000, 10000, float("inf")],
    labels=["$0-$500", "$500-$2,000",
            "$2,000-$10,000", "Over $10,000"],
    include_lowest=True
)

# Create absolute credit values to answer Question 3.
df["credit_value"] = df["amount"].where(
    df["amount"] < 0, 0
).abs()

# ── 4. DESCRIPTIVE SUMMARY ────────────────────────────────────

print("\nDescriptive statistics (clean):")
print(df.describe(include="all"))

print("\nNet spending by department:")
print(
    df.groupby("department")["amount"]
    .sum()
    .sort_values(ascending=False)
)

print("\nSpending by expense category:")
print(
    df.groupby("expense_category")["amount"]
    .sum()
    .sort_values(ascending=False)
)

print("\nCredit transactions:")
print(df["is_credit_memo"].value_counts())

print("\nLate payment summary:")
print(df["is_late"].value_counts())

# ── 5. REUSABLE CHART HELPER ──────────────────────────────────
def save_bar_chart(series, title, xlabel, ylabel, filename, rotate=30):
    """Save a labeled bar chart for a Series with categories in its index."""
    ax = series.plot(kind="bar", figsize=(10, 6))
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    plt.xticks(rotation=rotate, ha="right")
    plt.tight_layout()
    plt.savefig(CHART_DIR / filename, dpi=150, bbox_inches="tight")
    plt.show()
    plt.close()

# ── 6. BUSINESS QUESTION 1 ────────────────────────────────────
# How dependent is the company's spending on a small number of vendors?

# Use positive invoice amounts to measure gross spending by vendor, this prevents credit transactions from reducing vendor spending totals.
vendor_spending = (
    df[df["amount"] > 0]
    .groupby("vendor")["amount"]
    .sum()
    .sort_values(ascending=False)
)

# Calculate the share of total spending represented by the top five vendors.
total_gross_spending = vendor_spending.sum()
top_five_vendors = vendor_spending.head(5)
top_five_spending = top_five_vendors.sum()
top_five_percentage = (top_five_spending / total_gross_spending) * 100

print("\nQUESTION 1: VENDOR SPENDING CONCENTRATION")
print("\nTop five vendors by gross spending:")
print(top_five_vendors.round(2))
print(f"\nTotal gross spending: ${total_gross_spending:,.2f}")
print(f"Top five vendor spending: ${top_five_spending:,.2f}")
print(f"Percentage of spending from top five vendors: "
      f"{top_five_percentage:.1f}%")

# Create a chart showing the ten highest-spending vendors.
save_bar_chart(
    vendor_spending.head(10).sort_values(ascending=True),
    "Top 10 Vendors by Gross Invoice Spending",
    "Vendor",
    "Gross Invoice Spending ($)",
    "question_1_vendor_concentration.png",
    rotate=30
)
# ── 7. BUSINESS QUESTION 2 ────────────────────────────────────
# Do higher-value invoices take longer to process than lower-value invoices?

# Keep positive invoices with valid payment processing times.
invoice_processing = df[
    (df["amount"] > 0) &
    (df["days_to_pay"].notna())
].copy()

# Divide invoices into dollar value ranges.
amount_bins = [0, 500, 2000, 10000, float("inf")]

amount_labels = [
    "$0-$500",
    "$500-$2,000",
    "$2,000-$10,000",
    "Over $10,000"
]

invoice_processing["invoice_amount_range"] = pd.cut(
    invoice_processing["amount"],
    bins=amount_bins,
    labels=amount_labels,
    include_lowest=True
)

# Calculate invoice counts, average processing time, and median processing time.
processing_summary = (
    invoice_processing
    .groupby("invoice_amount_range", observed=False)
    .agg(
        invoice_count=("days_to_pay", "count"),
        average_days=("days_to_pay", "mean"),
        median_days=("days_to_pay", "median")
    )
)

print("\nQUESTION 2: INVOICE SIZE AND PROCESSING TIME")
print(processing_summary.round(2))

# Calculate the correlation between invoice amount and processing time.
invoice_correlation = invoice_processing[
    ["amount", "days_to_pay"]
].corr().iloc[0, 1]

print(f"\nCorrelation between invoice amount and days to pay: "
      f"{invoice_correlation:.3f}")

# Create a chart comparing median processing times.
save_bar_chart(
    processing_summary["median_days"],
    "Median Payment Processing Time by Invoice Amount",
    "Invoice Amount Range",
    "Median Days to Pay",
    "question_2_invoice_processing.png",
    rotate=20
)

# ── 8. BUSINESS QUESTION 3 ────────────────────────────────────
# Which expense categories and vendors have the most credit transactions?

# Identify credit transactions using negative invoice amounts.
credit_transactions = df[df["amount"] < 0].copy()

# Summarize credit transactions by expense category.
credit_by_category = (
    credit_transactions
    .groupby("expense_category")
    .agg(
        credit_count=("amount", "count"),
        total_credit_value=("amount", lambda x: x.abs().sum())
    )
    .sort_values("credit_count", ascending=False)
)

# Summarize credit transactions by vendor.
credit_by_vendor = (
    credit_transactions
    .groupby("vendor")
    .agg(
        credit_count=("amount", "count"),
        total_credit_value=("amount", lambda x: x.abs().sum())
    )
    .sort_values("credit_count", ascending=False)
)

print("\nQUESTION 3: CREDIT TRANSACTIONS BY EXPENSE CATEGORY")
print(credit_by_category.round(2))

print("\nQUESTION 3: CREDIT TRANSACTIONS BY VENDOR")
print(credit_by_vendor.round(2))

print(f"\nTotal credit transactions: {len(credit_transactions)}")
print(f"Total credit transaction value: "
      f"${credit_transactions['amount'].abs().sum():,.2f}")

# Create a chart showing credit transaction counts by expense category.
save_bar_chart(
    credit_by_category["credit_count"].sort_values(ascending=True),
    "Credit Transaction Count by Expense Category",
    "Expense Category",
    "Number of Credit Transactions",
    "question_3_credits_by_category.png",
    rotate=30
)

# Create a chart showing the ten vendors with the most credit transactions.
save_bar_chart(
    credit_by_vendor["credit_count"].head(10).sort_values(ascending=True),
    "Top 10 Vendors by Credit Transaction Count",
    "Vendor",
    "Number of Credit Transactions",
    "question_3_credits_by_vendor.png",
    rotate=30
)

# ── 9. SAVE CLEAN DATA ────────────────────────────────────────
df.to_csv(CLEAN_FILE, index=False)
print(f"\\nCapstone cleaning complete. Clean data saved to: {CLEAN_FILE}")
