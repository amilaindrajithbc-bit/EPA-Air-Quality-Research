
import pandas as pd

input_file = (
    "reports/data_quality_audit/"
    "physical_site_comparison_2024_2025.csv"
)

df = pd.read_csv(input_file)

site_keys = ["state_code", "county_code", "site_num"]

only_2024 = df[df["_merge"] == "left_only"].copy()
only_2025 = df[df["_merge"] == "right_only"].copy()

print("\n========== SITES ONLY IN 2024 ==========")
print(f"Count: {len(only_2024)}")
print(
    only_2024[
        site_keys + ["latitude_2024", "longitude_2024"]
    ].to_string(index=False)
)

print("\n========== SITES ONLY IN 2025 ==========")
print(f"Count: {len(only_2025)}")
print(
    only_2025[
        site_keys + ["latitude_2025", "longitude_2025"]
    ].to_string(index=False)
)
