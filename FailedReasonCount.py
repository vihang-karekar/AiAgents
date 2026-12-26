import pandas as pd

"""
Failed rule reasons
"""
f = pd.read_csv("screen_runs/2026-12-26/failed.csv")
reasons = f["failed_rules"].dropna().str.split("; ").explode()
reasons = reasons.str.replace(r" -?[\d.]+ \(.*\)$", "", regex=True)
print(reasons.value_counts().head(15))

raw = pd.read_csv("screen_runs/2026-12-26/raw_metrics.csv")
gap = raw["mcap_cr"].isna()
print("missing mcap:", gap.sum())
print("also missing P/E:", (gap & raw["pe"].isna()).sum())
print("sales growth still present:", (gap & raw["sales_g"].notna()).sum())