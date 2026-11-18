
from pathlib import Path
import duckdb

ROOT = Path(r"D:\EPA_Air_Quality_Research")
PARQUET_DIR = ROOT / "data" / "processed" / "parquet_2025"

files = sorted(PARQUET_DIR.glob("part-*.parquet"))

if not files:
    raise FileNotFoundError(f"No Parquet files found in {PARQUET_DIR}")

file_list = "[" + ", ".join(
    "'" + str(path).replace("\\", "/") + "'"
    for path in files
) + "]"

con = duckdb.connect()

try:
    query = f"""
    WITH selected AS (
        SELECT
            TRIM(CAST("State Code" AS VARCHAR)) AS state_code,
            TRIM(CAST("County Code" AS VARCHAR)) AS county_code,
            TRIM(CAST("Site Num" AS VARCHAR)) AS site_num,
            TRIM(CAST("Parameter Code" AS VARCHAR)) AS parameter_code,
            TRIM(CAST("POC" AS VARCHAR)) AS poc,
            TRY_CAST(
                CONCAT(
                    TRIM(CAST("Date GMT" AS VARCHAR)),
                    ' ',
                    TRIM(CAST("Time GMT" AS VARCHAR))
                ) AS TIMESTAMP
            ) AS timestamp_gmt,
            TRIM(CAST("Sample Measurement" AS VARCHAR)) AS measurement,
            TRIM(CAST("Qualifier" AS VARCHAR)) AS qualifier,
            TRIM(CAST("Method Code" AS VARCHAR)) AS method_code
        FROM read_parquet({file_list})
        WHERE TRIM(CAST("State Code" AS VARCHAR)) = '06'
          AND TRIM(CAST("County Code" AS VARCHAR)) = '027'
          AND TRIM(CAST("Site Num" AS VARCHAR)) = '1033'
          AND TRIM(CAST("Parameter Code" AS VARCHAR)) = '88101'
          AND TRIM(CAST("POC" AS VARCHAR)) IN ('2', '22')
    ),
    year_selected AS (
        SELECT *
        FROM selected
        WHERE timestamp_gmt IS NOT NULL
          AND EXTRACT(YEAR FROM timestamp_gmt) = 2025
    )
    SELECT *
    FROM year_selected
    ORDER BY timestamp_gmt, poc
    """

    df = con.execute(query).df()

    print(f"Total selected rows: {len(df):,}")

    if df.empty:
        print("No matching records found.")
        raise SystemExit(0)

    for poc, group in df.groupby("poc"):
        print(f"\nPOC {poc}")
        print(f"Rows: {len(group):,}")
        print(f"Distinct timestamps: {group['timestamp_gmt'].nunique():,}")
        print(f"Missing timestamp values: {group['timestamp_gmt'].isna().sum():,}")

    p2 = df[df["poc"] == "2"].copy()
    p22 = df[df["poc"] == "22"].copy()

    keys = ["timestamp_gmt"]

    comparison = p2.merge(
        p22,
        on=keys,
        how="outer",
        suffixes=("_poc2", "_poc22"),
        indicator=True,
    )

    print("\nTimestamp comparison:")
    print(comparison["_merge"].value_counts().to_string())

    matched = comparison[comparison["_merge"] == "both"].copy()

    if not matched.empty:
        print("\nMatched timestamp count:", f"{len(matched):,}")

        for column in ["measurement", "qualifier", "method_code"]:
            left = f"{column}_poc2"
            right = f"{column}_poc22"

            equal = (
                matched[left].fillna("<NULL>")
                == matched[right].fillna("<NULL>")
            )

            print(
                f"Identical {column} values: "
                f"{equal.sum():,} / {len(matched):,}"
            )

        print("\nFirst 10 matched comparisons:")
        print(
            matched[
                [
                    "timestamp_gmt",
                    "measurement_poc2",
                    "measurement_poc22",
                    "qualifier_poc2",
                    "qualifier_poc22",
                    "method_code_poc2",
                    "method_code_poc22",
                ]
            ].head(10).to_string(index=False)
        )

finally:
    con.close()

