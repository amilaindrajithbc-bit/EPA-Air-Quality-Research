
from pathlib import Path
import duckdb

ROOT = Path(r"D:\EPA_Air_Quality_Research")

FILES = {
    "2024": ROOT / "data/processed/method_filtered/"
            / "pm25_2024_method_filtered.parquet",

    "2025": ROOT / "data/processed/method_filtered/"
            / "pm25_2025_method_filtered.parquet",
}

con = duckdb.connect()

try:
    for year, file in FILES.items():

        print("\n" + "=" * 75)
        print(f"{year} PARQUET SCHEMA")
        print("=" * 75)

        if not file.exists():
            raise FileNotFoundError(file)

        schema = con.execute(
            "DESCRIBE SELECT * FROM read_parquet(?)",
            [str(file)]
        ).fetchdf()

        print("\nAll columns:")
        print(schema[["column_name", "column_type"]].to_string(index=False))

        qualifier_columns = schema[
            schema["column_name"].str.contains(
                "qualifier", case=False, na=False
            )
        ]

        print("\nQualifier-related columns:")
        print(
            qualifier_columns[
                ["column_name", "column_type"]
            ].to_string(index=False)
        )

finally:
    con.close()
