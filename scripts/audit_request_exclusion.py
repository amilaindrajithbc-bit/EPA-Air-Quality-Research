
from pathlib import Path

import duckdb
import pandas as pd


# ============================================================
# 1. PROJECT PATHS
# ============================================================

ROOT = Path(r"D:\EPA_Air_Quality_Research")

DATA_DIR = ROOT / "data" / "processed" / "method_filtered"

OUTPUT_DIR = (
    ROOT
    / "reports"
    / "data_quality_audit"
    / "request_exclusion_audit"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. INPUT FILES
# ============================================================

FILES = {
    2024: DATA_DIR / "pm25_2024_method_filtered.parquet",
    2025: DATA_DIR / "pm25_2025_method_filtered.parquet",
}


# ============================================================
# 3. EPA REQUEST EXCLUSION QUALIFIER CODES
#
# Based on the EPA qualifier reference table.
# The audit checks the codes against the actual dataset.
# ============================================================

REQUEST_EXCLUSION_CODES = [
    "RA",  # African Dust
    "RB",  # Asian Dust
    "RC",  # Chemical Spills & Industrial Accidents
    "RD",  # Cleanup After a Major Disaster
    "RE",  # Demolition
    "RF",  # Fire - Canadian
    "RG",  # Fire - Mexico/Central America
    "RH",  # Fireworks
    "RI",  # High Pollen Count
    "RJ",  # High Winds
    "RK",  # Infrequent Large Gatherings
    "RL",  # Other
    "RM",  # Prescribed Fire
    "RN",  # Seismic Activity
    "RO",  # Stratospheric Ozone Intrusion
    "RP",  # Structural Fire
    "RQ",  # Terrorist Act
    "RR",  # Unique Traffic Disruption
    "RS",  # Volcanic Eruptions
    "RT",  # Wildfire - U.S.
]

REQUEST_EXCLUSION_DESCRIPTIONS = {
    "RA": "African Dust",
    "RB": "Asian Dust",
    "RC": "Chemical Spills & Industrial Accidents",
    "RD": "Cleanup After a Major Disaster",
    "RE": "Demolition",
    "RF": "Fire - Canadian",
    "RG": "Fire - Mexico/Central America",
    "RH": "Fireworks",
    "RI": "High Pollen Count",
    "RJ": "High Winds",
    "RK": "Infrequent Large Gatherings",
    "RL": "Other",
    "RM": "Prescribed Fire",
    "RN": "Seismic Activity",
    "RO": "Stratospheric Ozone Intrusion",
    "RP": "Structural Fire",
    "RQ": "Terrorist Act",
    "RR": "Unique Traffic Disruption",
    "RS": "Volcanic Eruptions",
    "RT": "Wildfire - U.S.",
}


# ============================================================
# 4. AUDIT EACH YEAR
# ============================================================

def audit_year(con, year, file_path):

    if not file_path.exists():
        raise FileNotFoundError(
            f"Input file not found: {file_path}"
        )

    print(f"\nAuditing {year}...")
    print(f"Input file: {file_path.name}")

    # Escape the path for SQL.
    source = (
        str(file_path)
        .replace("\\", "/")
        .replace("'", "''")
    )

    codes_sql = ", ".join(
        "'" + code + "'"
        for code in REQUEST_EXCLUSION_CODES
    )

    # IMPORTANT:
    # This assumes the Parquet column "Qualifier" contains
    # one qualifier code per row. If the source field contains
    # multiple codes in one string, inspect that format before
    # interpreting the results.

    query = f"""
        WITH source_data AS (
            SELECT
                TRIM(CAST("Qualifier" AS VARCHAR))
                    AS qualifier_code,

                TRIM(CAST("Method Code" AS VARCHAR))
                    AS method_code,

                TRY_CAST(
                    "Sample Measurement" AS DOUBLE
                ) AS measurement

            FROM read_parquet('{source}')

            WHERE TRY_CAST(
                "Parameter Code" AS INTEGER
            ) = 88101

              AND TRY_CAST("Date GMT" AS DATE)
                    >= DATE '{year}-01-01'

              AND TRY_CAST("Date GMT" AS DATE)
                    < DATE '{year + 1}-01-01'
        )

        SELECT
            {year} AS year,
            qualifier_code,
            method_code,

            COUNT(*) AS record_count,

            SUM(
                CASE
                    WHEN measurement < 0 THEN 1
                    ELSE 0
                END
            ) AS negative_count,

            SUM(
                CASE
                    WHEN measurement = 0 THEN 1
                    ELSE 0
                END
            ) AS zero_count,

            SUM(
                CASE
                    WHEN measurement > 0 THEN 1
                    ELSE 0
                END
            ) AS positive_count,

            SUM(
                CASE
                    WHEN measurement IS NULL THEN 1
                    ELSE 0
                END
            ) AS unparseable_count,

            MIN(measurement) AS minimum_value,
            MAX(measurement) AS maximum_value

        FROM source_data

        WHERE qualifier_code IN ({codes_sql})

        GROUP BY
            qualifier_code,
            method_code

        ORDER BY
            negative_count DESC,
            record_count DESC
    """

    result = con.execute(query).df()

    if result.empty:
        print(
            f"No matching Request Exclusion codes found "
            f"in {year}."
        )
        return result

    result["official_description"] = (
        result["qualifier_code"].map(
            REQUEST_EXCLUSION_DESCRIPTIONS
        )
    )

    result["negative_percentage"] = (
        result["negative_count"]
        / result["record_count"]
        * 100
    ).round(3)

    output_file = (
        OUTPUT_DIR
        / f"request_exclusion_detail_{year}.csv"
    )

    result.to_csv(output_file, index=False)

    print(f"Saved: {output_file}")
    print(
        f"Qualifier-method combinations: "
        f"{len(result):,}"
    )

    print("\nResults by qualifier code:")

    qualifier_summary = (
        result.groupby(
            [
                "qualifier_code",
                "official_description",
            ],
            as_index=False,
        )
        .agg(
            record_count=("record_count", "sum"),
            negative_count=("negative_count", "sum"),
            zero_count=("zero_count", "sum"),
            positive_count=("positive_count", "sum"),
        )
    )

    qualifier_summary["negative_percentage"] = (
        qualifier_summary["negative_count"]
        / qualifier_summary["record_count"]
        * 100
    ).round(3)

    print(
        qualifier_summary.sort_values(
            "record_count",
            ascending=False,
        ).to_string(index=False)
    )

    summary_file = (
        OUTPUT_DIR
        / f"request_exclusion_summary_{year}.csv"
    )

    qualifier_summary.to_csv(
        summary_file,
        index=False,
    )

    print(f"\nSaved: {summary_file}")

    return result


# ============================================================
# 5. MAIN
# ============================================================

def main():

    con = duckdb.connect()

    try:
        results = []

        for year, file_path in FILES.items():

            result = audit_year(
                con,
                year,
                file_path,
            )

            if not result.empty:
                results.append(result)

    finally:
        con.close()

    if results:
        combined = pd.concat(
            results,
            ignore_index=True,
        )

        combined_file = (
            OUTPUT_DIR
            / "request_exclusion_detail_all_years.csv"
        )

        combined.to_csv(
            combined_file,
            index=False,
        )

        print(
            "\nCombined report saved:"
            f"\n{combined_file}"
        )

    print(
        "\nAudit completed. "
        "No source Parquet files were modified."
    )


if __name__ == "__main__":
    main()
