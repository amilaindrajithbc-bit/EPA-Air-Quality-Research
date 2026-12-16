
from pathlib import Path
import duckdb

ROOT = Path(r"D:\EPA_Air_Quality_Research")

FILES = [
    ROOT / "data/processed/method_filtered/pm25_2024_method_filtered.parquet",
    ROOT / "data/processed/method_filtered/pm25_2025_method_filtered.parquet",
]

OUT = ROOT / "reports/environmental_data_audit"
OUT.mkdir(parents=True, exist_ok=True)

con = duckdb.connect()
con.execute("SET memory_limit='2GB'")
con.execute("SET threads=4")

report = []

def log(value=""):
    print(value)
    report.append(str(value))

for file in FILES:
    log("\n" + "=" * 70)
    log(f"FILE: {file.name}")

    if not file.exists():
        log("FILE NOT FOUND")
        continue

    path = str(file).replace("\\", "/").replace("'", "''")
    source = f"read_parquet('{path}')"

    schema = con.execute(
        f"DESCRIBE SELECT * FROM {source}"
    ).fetchdf()

    log("\nSCHEMA:")
    log(schema.to_string(index=False))

    columns = schema["column_name"].tolist()
    log("\nROW COUNT:")

    count = con.execute(
        f"SELECT COUNT(*) FROM {source}"
    ).fetchone()[0]
    log(f"{count:,}")

    required = [
        "State Code", "County Code", "Site Num",
        "Latitude", "Longitude"
    ]

    # Identify actual column names without assuming
    # that every source uses identical naming.
    lower = {c.lower(): c for c in columns}

    log("\nPOSSIBLE LOCATION / TIME COLUMNS:")
    for c in columns:
        if any(term in c.lower() for term in [
            "state", "county", "site", "latitude",
            "longitude", "date", "time", "gmt"
        ]):
            log(c)

    latitude = next(
        (lower[c] for c in lower if "latitude" in c),
        None
    )
    longitude = next(
        (lower[c] for c in lower if "longitude" in c),
        None
    )

    if latitude and longitude:
        lat = '"' + latitude + '"'
        lon = '"' + longitude + '"'

        stats = con.execute(f"""
            SELECT
                COUNT(DISTINCT ({lat}, {lon})) AS coordinate_pairs,
                COUNT(*) FILTER (
                    WHERE {lat} IS NULL OR {lon} IS NULL
                ) AS missing_coordinates,
                MIN({lat}) AS min_latitude,
                MAX({lat}) AS max_latitude,
                MIN({lon}) AS min_longitude,
                MAX({lon}) AS max_longitude
            FROM {source}
        """).fetchdf()

        log("\nCOORDINATE COVERAGE:")
        log(stats.to_string(index=False))

        sites = con.execute(f"""
            SELECT
                {lat} AS latitude,
                {lon} AS longitude,
                COUNT(*) AS observations
            FROM {source}
            WHERE {lat} IS NOT NULL
              AND {lon} IS NOT NULL
            GROUP BY 1, 2
            ORDER BY observations DESC
        """).fetchdf()

        output = OUT / f"{file.stem}_site_coordinates.csv"
        sites.to_csv(output, index=False)

        log(f"Coordinate file: {output}")

    else:
        log("Latitude/longitude fields not identified.")

report_file = OUT / "environmental_data_requirements.txt"
report_file.write_text("\n".join(report), encoding="utf-8")

con.close()

print("\nAUDIT COMPLETE")
print(f"Report: {report_file}")
