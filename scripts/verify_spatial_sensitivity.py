from pathlib import Path
import duckdb
import sys


# =========================================================
# 1. PROJECT PATHS
# =========================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed"

PRIMARY_TRAIN = (
    DATA_DIR / "spatial_dataset"
    / "spatial_train_2024.parquet"
)

PRIMARY_TEST = (
    DATA_DIR / "spatial_dataset"
    / "spatial_test_2024.parquet"
)

SENSITIVITY_TRAIN = (
    DATA_DIR / "spatial_sensitivity"
    / "spatial_train_2024_sensitivity.parquet"
)

SENSITIVITY_TEST = (
    DATA_DIR / "spatial_sensitivity"
    / "spatial_test_2024_sensitivity.parquet"
)

SOURCE = (
    DATA_DIR / "method_filtered"
    / "pm25_2024_method_filtered.parquet"
)

MANIFEST = (
    DATA_DIR / "spatial_split"
    / "site_split_2024.csv"
)


def check_file(path):
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")


def main():

    print("=" * 72)
    print("SPATIAL SENSITIVITY DATASET VERIFICATION")
    print("=" * 72)

    for path in [
        PRIMARY_TRAIN,
        PRIMARY_TEST,
        SENSITIVITY_TRAIN,
        SENSITIVITY_TEST,
        SOURCE,
        MANIFEST,
    ]:
        check_file(path)

    con = duckdb.connect()
    con.execute("SET threads = 4")

    def sql_path(path):
        return str(path).replace("\\", "/").replace("'", "''")

    # -----------------------------------------------------
    # 2. LOAD DATA AS VIEWS
    # -----------------------------------------------------

    datasets = {
        "primary_train": PRIMARY_TRAIN,
        "primary_test": PRIMARY_TEST,
        "sensitivity_train": SENSITIVITY_TRAIN,
        "sensitivity_test": SENSITIVITY_TEST,
    }

    for name, path in datasets.items():
        con.execute(f"""
            CREATE VIEW {name} AS
            SELECT *
            FROM read_parquet('{sql_path(path)}')
        """)

    print("\n1. ROW COUNTS")
    print("-" * 72)

    counts = {}

    for name in datasets:
        count = con.execute(
            f"SELECT COUNT(*) FROM {name}"
        ).fetchone()[0]

        counts[name] = count
        print(f"{name:22s}: {count:,}")

    expected_counts = {
        "primary_train": 6_284_118,
        "primary_test": 1_530_264,
        "sensitivity_train": 6_274_282,
        "sensitivity_test": 1_528_143,
    }

    row_count_pass = True

    for name, expected in expected_counts.items():
        if counts[name] != expected:
            row_count_pass = False
            print(
                f"WARNING: {name} expected {expected:,}, "
                f"found {counts[name]:,}"
            )

    print("Row counts:", "PASS" if row_count_pass else "CHECK")

    # -----------------------------------------------------
    # 3. FEATURE COLUMNS
    # -----------------------------------------------------

    print("\n2. FEATURE COLUMNS")
    print("-" * 72)

    for name in datasets:
        columns = [
            row[0]
            for row in con.execute(
                f"DESCRIBE {name}"
            ).fetchall()
        ]

        print(f"\n{name}:")
        print(columns)

    primary_columns = {
        row[0]
        for row in con.execute(
            "DESCRIBE primary_train"
        ).fetchall()
    }

    sensitivity_columns = {
        row[0]
        for row in con.execute(
            "DESCRIBE sensitivity_train"
        ).fetchall()
    }

    print(
        "\nColumns in primary but not sensitivity:",
        sorted(primary_columns - sensitivity_columns),
    )

    print(
        "Columns in sensitivity but not primary:",
        sorted(sensitivity_columns - primary_columns),
    )

    # Expected model feature columns in sensitivity dataset.
    expected_features = {
        "target_pm25",
        "hour",
        "day_of_week",
        "month",
        "latitude",
        "longitude",
    }

    missing_features = (
        expected_features - sensitivity_columns
    )

    print(
        "Required sensitivity features:",
        "PASS" if not missing_features else "CHECK",
    )

    if missing_features:
        print("Missing features:", sorted(missing_features))

    # -----------------------------------------------------
    # 4. TARGET QUALITY
    # -----------------------------------------------------

    print("\n3. TARGET QUALITY")
    print("-" * 72)

    target_checks_pass = True

    for name in [
        "primary_train",
        "primary_test",
        "sensitivity_train",
        "sensitivity_test",
    ]:
        columns = {
            row[0]
            for row in con.execute(
                f"DESCRIBE {name}"
            ).fetchall()
        }

        target_col = (
            "target_pm25"
            if "target_pm25" in columns
            else "target_pm25"
        )

        result = con.execute(f"""
            SELECT
                COUNT(*) AS total_rows,

                COUNT(*) FILTER (
                    WHERE TRY_CAST(
                        "{target_col}" AS DOUBLE
                    ) IS NULL
                ) AS missing_targets,

                COUNT(*) FILTER (
                    WHERE TRY_CAST(
                        "{target_col}" AS DOUBLE
                    ) < 0
                ) AS negative_targets,

                MIN(TRY_CAST(
                    "{target_col}" AS DOUBLE
                )) AS minimum_target,

                MAX(TRY_CAST(
                    "{target_col}" AS DOUBLE
                )) AS maximum_target

            FROM {name}
        """).fetchone()

        total, missing, negative, minimum, maximum = result

        print(f"\n{name}:")
        print(f"  Rows: {total:,}")
        print(f"  Missing targets: {missing:,}")
        print(f"  Negative targets: {negative:,}")
        print(f"  Minimum: {minimum}")
        print(f"  Maximum: {maximum}")

        if missing or negative:
            target_checks_pass = False

    print(
        "\nTarget checks:",
        "PASS" if target_checks_pass else "CHECK",
    )

    # -----------------------------------------------------
    # 5. SITE OVERLAP
    # -----------------------------------------------------

    print("\n4. TRAIN/TEST SITE OVERLAP")
    print("-" * 72)

    train_columns = {
        row[0]
        for row in con.execute(
            "DESCRIBE sensitivity_train"
        ).fetchall()
    }

    site_columns = [
        col
        for col in ["state_key", "county_key", "site_key"]
        if col in train_columns
    ]

    if len(site_columns) != 3:
        print(
            "CHECK: Expected normalized site keys were not "
            "found in sensitivity datasets."
        )
        overlap_pass = False

    else:
        join_condition = " AND ".join(
            f"tr.{col} = te.{col}"
            for col in site_columns
        )

        overlap = con.execute(f"""
            SELECT COUNT(*)
            FROM (
                SELECT DISTINCT
                    {", ".join("tr." + c for c in site_columns)}
                FROM sensitivity_train tr
                INNER JOIN (
                    SELECT DISTINCT
                        {", ".join(site_columns)}
                    FROM sensitivity_test
                ) te
                ON {join_condition}
            ) AS shared_sites
        """).fetchone()[0]

        print(f"Shared physical sites: {overlap:,}")

        overlap_pass = overlap == 0

        print(
            "Site separation:",
            "PASS" if overlap_pass else "FAIL",
        )

    # -----------------------------------------------------
    # 6. CHECK EXPECTED ROW REDUCTIONS
    # -----------------------------------------------------

    print("\n5. ROW REDUCTION CHECK")
    print("-" * 72)

    train_removed = (
        counts["primary_train"] - counts["sensitivity_train"]
    )

    test_removed = (
        counts["primary_test"] - counts["sensitivity_test"]
    )

    print(f"Training rows removed: {train_removed:,}")
    print(f"Testing rows removed: {test_removed:,}")
    print(f"Total rows removed: {train_removed + test_removed:,}")

    reduction_pass = (
        train_removed == 9_836
        and test_removed == 2_121
    )

    print(
        "Expected reductions:",
        "PASS" if reduction_pass else "CHECK",
    )

    # -----------------------------------------------------
    # 7. FINAL RESULT
    # -----------------------------------------------------

    print("\n" + "=" * 72)
    print("VERIFICATION SUMMARY")
    print("=" * 72)

    checks = {
        "Expected row counts": row_count_pass,
        "Required model features": not missing_features,
        "Target quality": target_checks_pass,
        "Train/test site separation": overlap_pass,
        "Expected row reductions": reduction_pass,
    }

    for name, passed in checks.items():
        print(f"{name:32s}: {'PASS' if passed else 'CHECK'}")

    if all(checks.values()):
        print(
            "\nAll implemented checks passed. "
            "Proceed to the next methodological review."
        )
    else:
        print(
            "\nOne or more checks need investigation before "
            "model training."
        )

    con.close()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nVERIFICATION ERROR: {exc}", file=sys.stderr)
        sys.exit(1)