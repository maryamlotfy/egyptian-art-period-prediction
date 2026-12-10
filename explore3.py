from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
met = pd.read_csv(BASE_DIR / "processed" / "met_egyptian_raw_subset.csv", low_memory=False)

# 1) Facsimiles (possibly modern copies of ancient works)
is_fac = met["Object Name"].str.contains("facsimile", case=False, na=False)
print("Facsimile records:", is_fac.sum())
print(met.loc[is_fac, ["Object Name", "Medium", "Period", "Object Date", "Artist Display Name"]].head(8).to_string())
print("Facsimiles with an artist name:", met.loc[is_fac, "Artist Display Name"].notna().sum())

# 2) Accession lots: do records from the same lot share a period?
met["lot"] = met["Object Number"].astype(str).str.split(".").str[:2].str.join(".")
sizes = met.groupby("lot").size()
print("\nNumber of lots:", len(sizes))
print(sizes.describe())
big = sizes[sizes >= 5].index
sub = met[met["lot"].isin(big)]
agree = sub.groupby("lot")["Period"].agg(lambda s: s.value_counts().iloc[0]).sum() / len(sub)
print("Records in lots with >= 5 records:", len(sub))
print("Share of those whose Period matches their lot's most common Period:", round(agree, 2))

# 3) Records where End Date < Begin Date
bad = met[met["Object End Date"] < met["Object Begin Date"]]
print("\nEnd < Begin:", len(bad))
print(bad[["Object Number", "Object Name", "Object Date", "Object Begin Date", "Object End Date"]].head(10).to_string())