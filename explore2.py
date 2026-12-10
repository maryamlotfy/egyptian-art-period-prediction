from pathlib import Path
import pandas as pd

pd.set_option("display.width", 200)
pd.set_option("display.max_colwidth", 80)

BASE_DIR = Path(__file__).resolve().parent
met = pd.read_csv(BASE_DIR / "processed" / "met_egyptian_raw_subset.csv", low_memory=False)

# ---- A) First-pass major period from the Period text ----
PERIODS = ["Predynastic", "Early Dynastic", "Old Kingdom", "First Intermediate",
           "Middle Kingdom", "Second Intermediate", "New Kingdom",
           "Third Intermediate", "Late Period", "Ptolemaic", "Roman",
           "Coptic", "Byzantine"]

def major_period(text):
    if pd.isna(text):
        return "Unknown"
    found = [p for p in PERIODS if p.lower() in str(text).lower()]
    if len(found) == 1:
        return found[0]
    if len(found) > 1:
        return "Multi-period"
    return "Unmatched"

met["major_period"] = met["Period"].apply(major_period)
print("\n=== A) Major period ===")
print(met["major_period"].value_counts())
print("Unmatched examples:")
print(met.loc[met["major_period"] == "Unmatched", "Period"].value_counts().head(10))

# ---- B) Dating precision ----
met["date_span"] = met["Object End Date"] - met["Object Begin Date"]
print("\n=== B) Date span (years) ===")
print(met["date_span"].describe())
print("Records with span > 500 years:", (met["date_span"] > 500).sum())
print("Records with End < Begin:", (met["date_span"] < 0).sum())

# ---- C) Object Name: what does it look like? ----
print("\n=== C) Object Name samples ===")
print(met["Object Name"].dropna().sample(25, random_state=1).to_string())
first_token = met["Object Name"].dropna().str.split(r"[,;]").str[0].str.strip().str.lower()
print("\nTop first tokens:")
print(first_token.value_counts().head(25))

# ---- D) Medium: raw samples and first material ----
print("\n=== D) Medium samples ===")
print(met["Medium"].dropna().sample(20, random_state=1).to_string())
first_mat = met["Medium"].dropna().str.split(",").str[0].str.strip().str.lower()
print("\nTop first materials:")
print(first_mat.value_counts().head(20))

# ---- E) Missingness by major period (%) ----
cols = ["Dynasty", "Excavation", "Locale", "Region", "Reign", "Dimensions"]
miss = met.groupby("major_period")[cols].apply(lambda g: (g.isna().mean() * 100).round(1))
miss["n"] = met.groupby("major_period").size()
print("\n=== E) Missing % by major period ===")
print(miss.sort_values("n", ascending=False))

# ---- F) Gallery Number vs Is Highlight ----
met["on_gallery"] = met["Gallery Number"].notna()
print("\n=== F) On gallery (has Gallery Number) vs Is Highlight ===")
print(pd.crosstab(met["on_gallery"], met["Is Highlight"]))

# ---- G) Credit Line samples ----
print("\n=== G) Credit Line samples ===")
print(met["Credit Line"].dropna().sample(15, random_state=1).to_string())