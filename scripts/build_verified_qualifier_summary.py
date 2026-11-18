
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
    / "verified_qualifier_summary"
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
# 3. QUALIFIER DEFINITIONS
#
# These mappings are based on the EPA qualifier table
# referenced during this audit.
#
# IMPORTANT:
# Verify descriptions against the official EPA table
# before treating this dictionary as a complete mapping
# of every qualifier that may appear in the dataset.
# ============================================================

VERIFIED = {
    # Quality Assurance Qualifiers
    "1": (
        "Deviation from a CFR/Critical Criteria Requirement",
        "Quality Assurance Qualifier",
    ),
    "1V": (
        "Data reviewed and validated",
        "Quality Assurance Qualifier",
    ),
    "2": (
        "Operational Deviation",
        "Quality Assurance Qualifier",
    ),
    "3": (
        "Field Issue",
        "Quality Assurance Qualifier",
    ),
    "4": (
        "Lab Issue",
        "Quality Assurance Qualifier",
    ),
    "5": (
        "Outlier",
        "Quality Assurance Qualifier",
    ),
    "6": (
        "QAPP Issue",
        "Quality Assurance Qualifier",
    ),
    "MD": (
        "Value less than MDL",
        "Quality Assurance Qualifier",
    ),
    "NS": (
        "Influenced by nearby source",
        "Quality Assurance Qualifier",
    ),
    "QX": (
        "Does not meet QC criteria",
        "Quality Assurance Qualifier",
    ),
    "QT": (
        "Temperature Sensor Questionable",
        "Quality Assurance Qualifier",
    ),
    "SX": (
        "Does Not Meet Siting Criteria",
        "Quality Assurance Qualifier",
    ),
    "TT": (
        "Transport Temperature is Out of Specs",
        "Quality Assurance Qualifier",
    ),
    "V": (
        "Validated Value",
        "Quality Assurance Qualifier",
    ),
    "VB": (
        "Value below normal; no reason to invalidate",
        "Quality Assurance Qualifier",
    ),
    "W": (
        "Flow Rate Average out of Spec",
        "Quality Assurance Qualifier",
    ),
    "Y": (
        "Elapsed Sample Time out of Spec",
        "Quality Assurance Qualifier",
    ),

    # Informational Only
    "IA": ("African Dust", "Informational Only"),
    "IC": (
        "Chemical Spills & Industrial Accidents",
        "Informational Only",
    ),
    "ID": (
        "Cleanup After a Major Disaster",
        "Informational Only",
    ),
    "IE": ("Demolition", "Informational Only"),
    "IF": ("Fire - Canadian", "Informational Only"),
    "IG": (
        "Fire - Mexico/Central America",
        "Informational Only",
    ),
    "IH": ("Fireworks", "Informational Only"),
    "II": ("High Pollen Count", "Informational Only"),
    "IJ": ("High Winds", "Informational Only"),
    "IK": (
        "Infrequent Large Gatherings",
        "Informational Only",
    ),
    "IL": ("Other", "Informational Only"),
    "IM": ("Prescribed Fire", "Informational Only"),
    "IP": ("Structural Fire", "Informational Only"),
    "IR": (
        "Unique Traffic Disruption",
        "Informational Only",
    ),
    "IS": ("Volcanic Eruptions", "Informational Only"),
    "IT": ("Wildfire-U. S.", "Informational Only"),
    "J": ("Construction", "Informational Only"),

    # Request Exclusion
    "RA": ("African Dust", "Request Exclusion"),
    "RF": ("Fire - Canadian", "Request Exclusion"),
    "RG": (
        "Fire - Mexico/Central America",
        "Request Exclusion",
    ),
    "RH": ("Fireworks", "Request Exclusion"),
    "RI": ("High Pollen Count", "Request Exclusion"),
    "RJ": ("High Winds", "Request Exclusion"),
    "RL": ("Other", "Request Exclusion"),
    "RM": ("Prescribed Fire", "Request Exclusion"),
    "RP": ("Structural Fire", "Request Exclusion"),
    "RR": (
        "Unique Traffic Disruption",
        "Request Exclusion",
    ),
    "RT": ("Wildfire-U. S.", "Request Exclusion"),
}


# ============================================================
# 4. HELPER FUNCTIONS
# ============================================================

def get_qualifier_description(code):
    """Return a mapped description or an unverified label."""

    if code == "(blank)":
        return "No qualifier recorded"

    return VERIFIED.get(
        code,
        ("Not yet verified", "Pending verification"),
    )[0]


def get_qualifier_category(code):
    """Return a mapped category or a pending label."""

    if code == "(blank)":
        return "No qualifier recorded"

    return VERIFIED.get(
        code,
        ("Not yet verified", "Pending verification"),
    )[1]


def get_verification_status(code):
    """Identify the status of each qualifier mapping."""

    if code == "(blank)":
        return "Blank qualifier"

    if code in VERIFIED:
        return (
            "Mapped against EPA qualifier table; "
            "confirm current entry before final reporting"
        )

    return "Pending official verification"


# ============================================================
# 5. AUDIT EACH YEAR
# ============================================================

def audit_year(con, year, file_path):
    """Summarise qualifier counts and measurement status."""

    if not file_path.exists():
        raise FileNotFoundError(
            f"Input file does not exist: {file_path}"
        )

    print(f"\nProcessing {year}...")
    print(f"Input: {file_path}")

    # Escape the file path for use in the SQL query.
    source = (
        str(file_path)
        .replace("\\", "/")
        .replace("'", "''")
    )

    query = f"""
        SELECT
            CASE
                WHEN "Qualifier" IS NULL
                  OR TRIM(CAST("Qualifier" AS VARCHAR)) = ''
                THEN '(blank)'
                ELSE TRIM(CAST("Qualifier" AS VARCHAR))
            END AS qualifier_code,

            COUNT(*) AS record_count,

            SUM(
                CASE
                    WHEN TRY_CAST(
                        "Sample Measurement" AS DOUBLE
                    ) < 0
                    THEN 1 ELSE 0
                END
            ) AS negative_count,

            SUM(
                CASE
                    WHEN TRY_CAST(
                        "Sample Measurement" AS DOUBLE
                    ) = 0
                    THEN 1 ELSE 0
                END
            ) AS zero_count,

            SUM(
                CASE
                    WHEN TRY_CAST(
                        "Sample Measurement" AS DOUBLE
                    ) > 0
                    THEN 1 ELSE 0
                END
            ) AS positive_count,

            SUM(
                CASE
                    WHEN TRY_CAST(
                        "Sample Measurement" AS DOUBLE
                    ) IS NULL
                    THEN 1 ELSE 0
                END
            ) AS unparseable_count

        FROM read_parquet('{source}')

        WHERE TRY_CAST("Parameter Code" AS INTEGER) = 88101
          AND TRY_CAST("Date GMT" AS DATE)
              >= DATE '{year}-01-01'
          AND TRY_CAST("Date GMT" AS DATE)
              < DATE '{year + 1}-01-01'

        GROUP BY 1
    """

    result = con.execute(query).df()

    # Attach the year and qualifier descriptions.
    result.insert(0, "year", year)

    result["official_description"] = (
        result["qualifier_code"].map(
            get_qualifier_description
        )
    )

    result["official_category"] = (
        result["qualifier_code"].map(
            get_qualifier_category
        )
    )

    result["verification_status"] = (
        result["qualifier_code"].map(
            get_verification_status
        )
    )

    # Calculate the percentage of negative measurements
    # within each qualifier group.
    result["negative_percentage"] = (
        result["negative_count"]
        / result["record_count"]
        * 100
    ).round(3)

    # Add the percentage of each qualifier group
    # relative to the year's total records.
    year_total = result["record_count"].sum()

    result["percentage_of_year_records"] = (
        result["record_count"]
        / year_total
        * 100
    ).round(3)

    return result


# ============================================================
# 6. MAIN EXECUTION
# ============================================================

def main():
    all_results = []

    con = duckdb.connect()

    try:
        for year, file_path in FILES.items():
            year_result = audit_year(
                con,
                year,
                file_path,
            )

            all_results.append(year_result)

    finally:
        con.close()

    # Combine the 2024 and 2025 summaries.
    summary = pd.concat(
        all_results,
        ignore_index=True,
    )

    # Put the most important fields first.
    columns = [
        "year",
        "qualifier_code",
        "official_description",
        "official_category",
        "verification_status",
        "record_count",
        "percentage_of_year_records",
        "negative_count",
        "negative_percentage",
        "zero_count",
        "positive_count",
        "unparseable_count",
    ]

    summary = summary[columns]

    summary = summary.sort_values(
        by=[
            "year",
            "negative_count",
            "record_count",
        ],
        ascending=[
            True,
            False,
            False,
        ],
    )

    # Save the detailed report.
    output_file = (
        OUTPUT_DIR / "verified_qualifier_summary.csv"
    )

    summary.to_csv(
        output_file,
        index=False,
    )

    print("\n" + "=" * 75)
    print("QUALIFIER AUDIT COMPLETED")
    print("=" * 75)

    print(f"\nSaved report:\n{output_file}")

    # Show the 15 groups with the most negative values
    # for each year.
    print("\nTop qualifier groups by negative count:")

    for year in sorted(summary["year"].unique()):
        year_summary = summary[
            summary["year"] == year
        ].head(15)

        print(f"\n--- {year} ---")

        print(
            year_summary[
                [
                    "qualifier_code",
                    "official_description",
                    "official_category",
                    "verification_status",
                    "record_count",
                    "negative_count",
                    "negative_percentage",
                ]
            ].to_string(index=False)
        )

    # Reconciliation of record counts and measurement status.
    print("\nMeasurement totals by year:")

    totals = (
        summary.groupby("year")[
            [
                "record_count",
                "negative_count",
                "zero_count",
                "positive_count",
                "unparseable_count",
            ]
        ]
        .sum()
    )

    print(totals.to_string())

    # Check whether measurement categories reconcile.
    for year, row in totals.iterrows():
        classified = (
            row["negative_count"]
            + row["zero_count"]
            + row["positive_count"]
            + row["unparseable_count"]
        )

        if classified != row["record_count"]:
            print(
                f"\nWARNING: {year} measurement categories "
                "do not reconcile with total records."
            )
        else:
            print(
                f"{year}: measurement counts reconcile."
            )

    # Identify codes still requiring official verification.
    pending = summary[
        summary["verification_status"]
        == "Pending official verification"
    ]

    print("\nQualifier codes requiring verification:")

    if pending.empty:
        print("No unmapped qualifier codes found.")
    else:
        pending_codes = (
            pending.groupby("qualifier_code")["record_count"]
            .sum()
            .sort_values(ascending=False)
        )

        print(pending_codes.to_string())

    print(
        "\nNo source Parquet files were modified."
    )


if __name__ == "__main__":
    main()
