# -*- coding: utf-8 -*-
"""
Created on Thu Nov 26 22:08:36 2026

@author: HP
"""


import pandas as pd
import numpy as np
import re
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================
# STEP 1: LOAD DATASET
# ==========================================

#df = pd.read_csv("C:/Users/HP/Downloads/synthetic_indian_jobs.csv")
df = pd.read_csv("synthetic_indian_jobs.csv")

print("Original Dataset Shape:", df.shape)
print("\nFirst 5 Rows:")
print(df.head())

# ==========================================
# STEP 2: DATA CLEANING
# ==========================================

# Remove duplicate rows
df = df.drop_duplicates()

# Fill missing text values
text_columns = [
    "title", "company", "location", "salary",
    "description", "requirements", "contact",
    "archetype", "source"
]

for col in text_columns:
    df[col] = df[col].fillna("")

# ==========================================
# STEP 3: COMBINE TEXT COLUMNS
# ==========================================

df["full_text"] = (
    df["title"] + " " +
    df["company"] + " " +
    df["location"] + " " +
    df["salary"] + " " +
    df["description"] + " " +
    df["requirements"] + " " +
    df["contact"]
).str.lower()

# ==========================================
# STEP 4: TEXT FEATURES
# ==========================================

df["desc_length"] = df["description"].str.len()

df["word_count"] = df["description"].str.split().str.len()

df["exclamation_count"] = df["description"].str.count("!")

def uppercase_ratio(text):
    letters = [c for c in str(text) if c.isalpha()]

    if len(letters) == 0:
        return 0

    upper = sum(c.isupper() for c in letters)

    return upper / len(letters)

df["uppercase_ratio"] = df["description"].apply(
    uppercase_ratio
)

# ==========================================
# STEP 5: FRAUD KEYWORD FEATURES
# ==========================================

def contains_keyword(text, keywords):
    text = str(text).lower()

    for word in keywords:
        if word in text:
            return 1

    return 0

df["has_fee"] = df["full_text"].apply(
    lambda x: contains_keyword(
        x, ["registration fee", "consultancy charges",
            "processing fee", "training fee", "placement fee",
            "payment required"]
    )
)

df["has_upfront_payment"] = df["full_text"].apply(
    lambda x: contains_keyword(
        x, ["pay before joining", "advance payment",
            "upfront payment", "pay first", "deposit fee"]
    )
)

df["has_guarantee"] = df["full_text"].apply(
    lambda x: contains_keyword(
        x, ["guaranteed job", "job guarantee",
            "100% placement", "placement guarantee",
            "guaranteed placement"]
    )
)

df["has_mnc_claim"] = df["full_text"].apply(
    lambda x: contains_keyword(
        x, ["mnc", "fortune 500", "top companies",
            "multinational company"]
    )
)

df["has_urgent_hiring"] = df["full_text"].apply(
    lambda x: contains_keyword(
        x, ["urgent hiring", "immediate joining",
            "limited seats", "apply immediately"]
    )
)

df["has_no_experience"] = df["full_text"].apply(
    lambda x: contains_keyword(
        x, ["no experience", "freshers",
            "fresher", "experience not required"]
    )
)

df["has_aadhaar_pan"] = df["full_text"].apply(
    lambda x: contains_keyword(
        x, ["aadhaar", "aadhar", "pan card",
            "passport", "kyc"]
    )
)

df["has_bank_details"] = df["full_text"].apply(
    lambda x: contains_keyword(
        x, ["bank details", "bank account",
            "ifsc", "upi", "debit card"]
    )
)

df["has_whatsapp"] = df["full_text"].apply(
    lambda x: contains_keyword(
        x, ["whatsapp", "wa.me"]
    )
)

df["has_personal_email"] = df["contact"].str.contains(
    r"@(gmail|yahoo|outlook|hotmail)\.",
    case=False,
    regex=True
).astype(int)

df["has_phone_number"] = df["contact"].str.contains(
    r"\b\d{10}\b",
    regex=True
).astype(int)

# ==========================================
# STEP 6: SALARY FEATURE ENGINEERING
# ==========================================

def extract_salary(text):
    text = str(text)

    amounts = re.findall(
        r"\d[\d,]*",
        text
    )

    return [int(x.replace(",", "")) for x in amounts]

df["salary_amounts"] = df["salary"].apply(
    extract_salary
)

df["salary_min"] = df["salary_amounts"].apply(
    lambda x: min(x) if len(x) > 0 else 0
)

df["salary_max"] = df["salary_amounts"].apply(
    lambda x: max(x) if len(x) > 0 else 0
)

df["salary_range_width"] = (
    df["salary_max"] - df["salary_min"]
)

df["salary_monthly"] = df["salary"].str.contains(
    r"month|monthly|per month|/month",
    case=False,
    regex=True
).astype(int)

df["salary_lpa"] = df["salary"].str.contains(
    r"lpa|lakhs|lakh|per annum",
    case=False,
    regex=True
).astype(int)

# High salary claim: ₹50,000+ monthly for low-skill roles
low_skill_pattern = (
    r"data entry|tele.?caller|work from home|"
    r"typing|form filling"
)

df["has_high_salary_claim"] = (
    (df["salary_monthly"] == 1) &
    (df["salary_max"] >= 50000) &
    (df["title"].str.contains(
        low_skill_pattern, case=False, regex=True
    ))
).astype(int)

# ==========================================
# STEP 7: FRAUD RISK SCORE
# ==========================================

risk_columns = [
    "has_fee",
    "has_upfront_payment",
    "has_guarantee",
    "has_mnc_claim",
    "has_urgent_hiring",
    "has_no_experience",
    "has_aadhaar_pan",
    "has_bank_details",
    "has_whatsapp",
    "has_personal_email",
    "has_phone_number",
    "has_high_salary_claim"
]

df["fraud_risk_score"] = df[risk_columns].sum(axis=1)

# ==========================================
# STEP 8: SAVE FEATURE-ENGINEERED DATASET
# ==========================================

df.to_csv("processed_indian_jobs.csv", index=False)

print("\nProcessed Dataset Shape:", df.shape)
print("\nNew Columns:")
print(df.columns.tolist())

print("\nFeature Engineering Completed!")

# ==========================================
# STEP 9: PREPARE DATA FOR CORRELATION
# ==========================================

# Reload processed dataset
df = pd.read_csv("processed_indian_jobs.csv")

# Remove columns that cannot be directly correlated
# full_text and salary_amounts contain text/lists
df = df.drop(
    columns=["full_text", "salary_amounts"],
    errors="ignore"
)

# Convert categorical columns into numerical columns
df_encoded = pd.get_dummies(
    df,
    columns=["archetype", "source"],
    drop_first=True,
    dtype=int
)

# Select all numerical columns
numeric_df = df_encoded.select_dtypes(
    include=["number"]
)

# ==========================================
# STEP 10: CORRELATION MATRIX
# ==========================================

correlation_matrix = numeric_df.corr()

print("\nComplete Correlation Matrix:")
print(correlation_matrix.round(2))

# Save complete correlation matrix
correlation_matrix.to_csv(
    "correlation_matrix.csv"
)

# ==========================================
# STEP 11: COMPLETE CORRELATION HEATMAP
# ==========================================

plt.figure(figsize=(6, 5))

sns.heatmap(
    correlation_matrix,
    cmap="coolwarm",
    annot=False,
    center=0,
    linewidths=0.3
)

plt.title(
    "Correlation Matrix - Indian Job Fraud Dataset",
    fontsize=16
)

plt.tight_layout()
plt.savefig(
    "complete_correlation_heatmap.png",
    dpi=300
)

plt.show()

# ==========================================
# STEP 12: CORRELATION WITH OUTPUT LABEL
# ==========================================

label_correlation = (
    correlation_matrix["label"]
    .drop("label")
    .sort_values(
        key=abs,
        ascending=False
    )
)

print("\nCorrelation of All Features with Label:")
print(label_correlation.round(3))

# ==========================================
# STEP 12: CORRELATION MATRIX
# ==========================================

# Calculate correlation matrix
correlation_matrix = numeric_df.corr()

# Save correlation matrix
correlation_matrix.to_csv("correlation_matrix.csv")

# Plot correlation heatmap
plt.figure(figsize=(5, 4))

sns.heatmap(
    correlation_matrix,
    cmap="coolwarm",
    annot=False,
    fmt=".2f"
)

plt.title("Feature Correlation Matrix")
plt.tight_layout()
plt.savefig("correlation_matrix.png", dpi=300)
plt.show()



# ==========================================
# STEP 13: FIND TOP 5 FEATURES
# ==========================================

label_correlation = correlation_matrix["label"].drop("label")

# Remove possible data leakage columns
label_correlation = label_correlation[
    ~label_correlation.index.str.startswith("archetype_")
]

label_correlation = label_correlation[
    ~label_correlation.index.str.startswith("source_")
]

label_correlation = label_correlation.drop(
    "fraud_risk_score", errors="ignore"
)

# Find top 5 features
top_5 = label_correlation.reindex(
    label_correlation.abs().sort_values(
        ascending=False
    ).index
).head(5)

print("\nTOP 5 MOST CORRELATED FEATURES:")
print(top_5.round(3))


# ==========================================
# STEP 14: TOP 5 CORRELATION GRAPH
# ==========================================

plt.figure(figsize=(5, 3))

sns.barplot(
    x=top_5.values,
    y=top_5.index
)

plt.title("Top 5 Features Correlated with Fake Job Output")
plt.xlabel("Correlation with Label")
plt.ylabel("Features")

plt.tight_layout()

plt.savefig(
    "top_5_correlation.png",
    dpi=300
)

plt.show()


# ==========================================
# STEP 15: COMPLETION
# ==========================================

print("\nCorrelation Analysis Completed!")

print("\nFiles Saved:")
print("1. correlation_matrix.csv")
print("2. correlation_matrix.png")
print("3. top_5_correlation.png")
