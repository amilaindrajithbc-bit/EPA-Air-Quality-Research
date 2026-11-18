
import pandas as pd
from pathlib import Path

source = Path(
    r"reports\spatial_modeling\spatial_predictions.csv"
)
output = Path(
    r"reports\spatial_modeling\extreme_site_predictions.csv"
)

site_state = "12"
site_county = "086"
site_number = "6002"

chunksize = 500_000
total_rows = 0
matched_rows = 0
first_write = True

print("Scanning prediction file in chunks...", flush=True)

for chunk in pd.read_csv(source, chunksize=chunksize):
    total_rows += len(chunk)

    state = chunk["state_key"].astype(str).str.zfill(2)
    county = chunk["county_key"].astype(str).str.zfill(3)
    site = chunk["site_key"].astype(str).str.zfill(4)

    mask = (
        (state == site_state)
        & (county == site_county)
        & (site == site_number)
        & (chunk["actual"] >= 500)
    )

    matches = chunk.loc[mask]

    if not matches.empty:
        matches.to_csv(
            output,
            mode="w" if first_write else "a",
            header=first_write,
            index=False,
        )
        first_write = False
        matched_rows += len(matches)

    if total_rows % 2_000_000 < chunksize:
        print(f"Rows scanned: {total_rows:,}", flush=True)

print("\nScan complete.")
print(f"Total rows scanned: {total_rows:,}")
print(f"Matching prediction rows: {matched_rows:,}")

if matched_rows:
    result = pd.read_csv(output)
    print("\nExtracted predictions:")
    print(result.to_string(index=False))
    print(f"\nSaved to: {output}")
else:
    print("No matching predictions found.")


