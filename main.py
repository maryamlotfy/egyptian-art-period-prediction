import pandas as pd

from config import OUTPUT_DIR, PROCESSED_DIR, require_raw_csv

# Paths come from config.py (the raw file is never stored in the project)
RAW_PATH = require_raw_csv()
OUT_DIR = OUTPUT_DIR
OUT_DIR.mkdir(exist_ok=True)
PROCESSED_DIR.mkdir(exist_ok=True)

# 1) Load the full Met collection
met_all = pd.read_csv(RAW_PATH, low_memory=False)
print("Full collection:", met_all.shape)

# 2) Keep only the Egyptian Art department
met = met_all[met_all["Department"].str.contains("Egyptian", case=False, na=False)].copy()
print("Egyptian subset:", met.shape)

# 3) Column profile: missing %, unique values, example value
profile = pd.DataFrame({
    "missing_%": (met.isna().mean() * 100).round(1),
    "unique": met.nunique(),
    "example": met.apply(lambda c: c.dropna().iloc[0] if c.notna().any() else None),
}).sort_values("missing_%")
print(profile.to_string())
print("Duplicate rows:", met.duplicated().sum())
profile.to_csv(OUT_DIR / "met_egyptian_profile.csv")

# 4) Top values of the key columns
for col in ["Period", "Dynasty", "Classification", "Medium"]:
    if col in met.columns:
        print(f"\n--- {col} ---")
        print(met[col].value_counts(dropna=False).head(15))
    else:
        print(f"\nColumn not found: {col}")

# 5) Save the Egyptian subset (the original CSV stays untouched)
met.to_csv(PROCESSED_DIR / "met_egyptian_raw_subset.csv", index=False)