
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
con.execute("SET memory_limit = '4GB'")
con.execute("SET threads = 4")

try:
    for year, file in FILES.items():

        print("\n" + "=" * 75)
        print(f"{year} SOURCE QUALIFIER AUDIT")
        print("=" * 75)

        if not file.exists():
            raise FileNotFoundError(file)

        path = file.as_posix().replace("'", "''")

        # Distinct raw qualifier values
        result = con.execute(f"""
            SELECT
                "Qualifier" AS qualifier,
                COUNT(*) AS observations
            FROM read_parquet('{path}')
            GROUP BY "Qualifier"
            ORDER BY observations DESC
        """).fetchdf()

        print("\nDistinct qualifier values:")
        print(result.to_string(index=False))

        # Values containing multiple characters/codes
        print("\nPotential multi-code qualifier values:")

        result = con.execute(f"""
            SELECT DISTINCT "Qualifier"
            FROM read_parquet('{path}')
            WHERE "Qualifier" IS NOT NULL
              AND LENGTH(TRIM("Qualifier")) > 2
            LIMIT 100
        """).fetchall()

        for row in result:
            print(repr(row[0]))

finally:
    con.close()
