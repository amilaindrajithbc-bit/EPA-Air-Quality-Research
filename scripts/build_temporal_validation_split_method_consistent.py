
from pathlib import Path
import duckdb
from datetime import datetime

# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

PRIMARY_INPUT = (
    PROJECT_ROOT
    / "data/processed/matched_temporal_dataset_method_consistent"
    / "matched_train_2024.parquet"
)

SENSITIVITY_INPUT = (
    PROJECT_ROOT
    / "data/processed/request_exclusion_sensitivity_method_consistent"
    / "2024_request_exclusion_filtered.parquet"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data/processed/temporal_validation_split_method_consistent"
)

REPORT_DIR = (
    PROJECT_ROOT
    / "reports/matched_temporal_analysis_method_consistent"
)

REPORT_FILE = REPORT_DIR / "temporal_validation_split_build_report.txt"

SPLIT_DATE = "2024-10-01"

EXPECTED_PRIMARY_ROWS = 7_650_989
EXPECTED_SENSITIVITY_ROWS = 7_638_887

REQUEST_EXCLUSION_CODES = [
    "RA", "RB", "RC", "RD", "RE",
    "RF", "RG", "RH", "RI", "RJ",
    "RK", "RL", "RM", "RN", "RO",
    "RP", "RQ", "RR", "RS", "RT",
]

# ============================================================
# INITIALISE
# ============================================================

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILES = [
    OUTPUT_DIR / "primary_train_jan_sep.parquet",
    OUTPUT_DIR / "primary_validation_oct_dec.parquet",
    OUTPUT_DIR / "sensitivity_train_jan_sep.parquet",
    OUTPUT_DIR / "sensitivity_validation_oct_dec.parquet",
]

existing_files = [p for p in OUTPUT_FILES if p.exists()]

if existing_files:
    raise FileExistsError(
        "Output files already exist. To avoid overwriting previous "
        "results, move or rename these files before rerunning:\n"
        + "\n".join(str(p) for p in existing_files)
    )

if not PRIMARY_INPUT.exists():
    raise FileNotFoundError(f"Primary input not found: {PRIMARY_INPUT}")

if not SENSITIVITY_INPUT.exists():
    raise FileNotFoundError(
        f"Sensitivity input not found: {SENSITIVITY_INPUT}"
    )

con = duckdb.connect()
con.execute("SET memory_limit = '4GB'")
con.execute("SET threads = 4")

report_lines = []


def log(message=""):
    print(message)
    report_lines.append(str(message))


def sql_path(path):
    return "'" + str(path).replace("\\", "/").replace("'", "''") + "'"


def parquet_count(path):
    return con.execute(
        f"SELECT COUNT(*) FROM read_parquet({sql_path(path)})"
    ).fetchone()[0]


def method_consistency_count(path):
    return con.execute(
        f"""
        SELECT COUNT(*)
        FROM read_parquet({sql_path(path)})
        WHERE
            "target_method_code" IS NULL
            OR "lag_method_code" IS NULL
            OR TRIM(CAST("target_method_code" AS VARCHAR)) = ''
            OR TRIM(CAST("lag_method_code" AS VARCHAR)) = ''
            OR TRIM(CAST("target_method_code" AS VARCHAR))
               <> TRIM(CAST("lag_method_code" AS VARCHAR))
        """
    ).fetchone()[0]


def request_exclusion_count(path):
    codes_sql = ", ".join(
        "'" + code.replace("'", "''") + "'"
        for code in REQUEST_EXCLUSION_CODES
    )

    return con.execute(
        f"""
        SELECT COUNT(*)
        FROM read_parquet({sql_path(path)})
        WHERE
            UPPER(TRIM(COALESCE(CAST(target_qualifier AS VARCHAR), '')))
                IN ({codes_sql})
            OR
            UPPER(TRIM(COALESCE(CAST(lag_qualifier AS VARCHAR), '')))
                IN ({codes_sql})
        """
    ).fetchone()[0]


def date_summary(path):
    return con.execute(
        f"""
        SELECT
            MIN(CAST(date_local AS DATE)),
            MAX(CAST(date_local AS DATE)),
            COUNT(*)
        FROM read_parquet({sql_path(path)})
        """
    ).fetchone()


def physical_site_count(path):
    return con.execute(
        f"""
        SELECT COUNT(*)
        FROM (
            SELECT DISTINCT
                state_code,
                county_code,
                site_num
            FROM read_parquet({sql_path(path)})
        )
        """
    ).fetchone()[0]


def site_overlap_count(train_path, validation_path):
    return con.execute(
        f"""
        SELECT COUNT(*)
        FROM (
            SELECT DISTINCT
                state_code,
                county_code,
                site_num
            FROM read_parquet({sql_path(train_path)})
        ) train_sites
        INNER JOIN (
            SELECT DISTINCT
                state_code,
                county_code,
                site_num
            FROM read_parquet({sql_path(validation_path)})
        ) validation_sites
        USING (state_code, county_code, site_num)
        """
    ).fetchone()[0]


# ============================================================
# SOURCE VALIDATION
# ============================================================

def validate_source(name, path, expected_rows, is_sensitivity=False):
    log()
    log(f"VALIDATING SOURCE: {name}")
    log("-" * 65)

    rows = parquet_count(path)
    method_errors = method_consistency_count(path)
    min_date, max_date, _ = date_summary(path)

    log(f"Source rows: {rows:,}")
    log(f"Expected rows: {expected_rows:,}")
    log(f"Date range: {min_date} to {max_date}")
    log(f"Method Code errors: {method_errors:,}")

    if rows != expected_rows:
        raise ValueError(
            f"{name}: row count mismatch. "
            f"Expected {expected_rows:,}, found {rows:,}."
        )

    if method_errors != 0:
        raise ValueError(
            f"{name}: found {method_errors:,} invalid Method Code pairs."
        )

    if is_sensitivity:
        remaining = request_exclusion_count(path)
        log(f"Remaining listed Request Exclusion pairs: {remaining:,}")

        if remaining != 0:
            raise ValueError(
                f"{name}: {remaining:,} pairs still contain a listed "
                "Request Exclusion code."
            )

    log("SOURCE VALIDATION: PASS")


validate_source(
    "Primary 2024 method-consistent dataset",
    PRIMARY_INPUT,
    EXPECTED_PRIMARY_ROWS,
)

validate_source(
    "Request Exclusion sensitivity 2024 dataset",
    SENSITIVITY_INPUT,
    EXPECTED_SENSITIVITY_ROWS,
    is_sensitivity=True,
)

# ============================================================
# CHRONOLOGICAL SPLIT
# ============================================================

def create_split(name, source, train_output, validation_output):
    log()
    log(f"CREATING SPLIT: {name}")
    log("-" * 65)

    source_sql = sql_path(source)
    train_sql = sql_path(train_output)
    validation_sql = sql_path(validation_output)

    con.execute(
        f"""
        COPY (
            SELECT *
            FROM read_parquet({source_sql})
            WHERE CAST(date_local AS DATE) < DATE '{SPLIT_DATE}'
        )
        TO {train_sql}
        (FORMAT PARQUET)
        """
    )

    con.execute(
        f"""
        COPY (
            SELECT *
            FROM read_parquet({source_sql})
            WHERE CAST(date_local AS DATE) >= DATE '{SPLIT_DATE}'
        )
        TO {validation_sql}
        (FORMAT PARQUET)
        """
    )

    source_rows = parquet_count(source)
    train_rows = parquet_count(train_output)
    validation_rows = parquet_count(validation_output)

    train_min, train_max, _ = date_summary(train_output)
    val_min, val_max, _ = date_summary(validation_output)

    train_method_errors = method_consistency_count(train_output)
    val_method_errors = method_consistency_count(validation_output)

    overlap = site_overlap_count(train_output, validation_output)

    log(f"Source rows: {source_rows:,}")
    log(f"Training rows: {train_rows:,}")
    log(f"Validation rows: {validation_rows:,}")
    log(f"Reconciled rows: {train_rows + validation_rows:,}")
    log(f"Training date range: {train_min} to {train_max}")
    log(f"Validation date range: {val_min} to {val_max}")
    log(f"Physical sites in training: {physical_site_count(train_output):,}")
    log(
        "Physical sites in validation: "
        f"{physical_site_count(validation_output):,}"
    )
    log(f"Physical sites appearing in both periods: {overlap:,}")
    log(f"Training Method Code errors: {train_method_errors:,}")
    log(f"Validation Method Code errors: {val_method_errors:,}")

    if train_rows + validation_rows != source_rows:
        raise ValueError(f"{name}: row reconciliation failed.")

    if train_rows == 0 or validation_rows == 0:
        raise ValueError(f"{name}: an output dataset is empty.")

    if train_max is None or train_max >= datetime.strptime(
        SPLIT_DATE, "%Y-%m-%d"
    ).date():
        raise ValueError(f"{name}: training dates cross the split boundary.")

    if val_min is None or val_min < datetime.strptime(
        SPLIT_DATE, "%Y-%m-%d"
    ).date():
        raise ValueError(
            f"{name}: validation dates cross the split boundary."
        )

    if train_method_errors != 0 or val_method_errors != 0:
        raise ValueError(f"{name}: Method Code validation failed.")

    log(f"{name}: PASS")


# ============================================================
# BUILD PRIMARY AND SENSITIVITY SPLITS
# ============================================================

create_split(
    "PRIMARY DATASET",
    PRIMARY_INPUT,
    OUTPUT_FILES[0],
    OUTPUT_FILES[1],
)

create_split(
    "REQUEST EXCLUSION SENSITIVITY DATASET",
    SENSITIVITY_INPUT,
    OUTPUT_FILES[2],
    OUTPUT_FILES[3],
)

# ============================================================
# REQUEST EXCLUSION OUTPUT VALIDATION
# ============================================================

log()
log("REQUEST EXCLUSION OUTPUT VALIDATION")
log("-" * 65)

for path in OUTPUT_FILES[2:]:
    remaining = request_exclusion_count(path)
    log(f"{path.name}: remaining listed codes = {remaining:,}")

    if remaining != 0:
        raise ValueError(
            f"Request Exclusion validation failed for {path.name}."
        )

# ============================================================
# FINAL REPORT
# ============================================================

log()
log("=" * 65)
log("FINAL VERIFICATION")
log("=" * 65)

log("Primary source and sensitivity source validated.")
log("All four chronological datasets created.")
log("Row reconciliation passed.")
log("Date boundary validation passed.")
log("Method Code consistency passed.")
log("Listed Request Exclusion checks passed.")
log("Original input datasets were not modified.")

log()
log("OUTPUT FILES")
for path in OUTPUT_FILES:
    log(f"{path}")

log()
log("OVERALL RESULT: PASS")

REPORT_FILE.write_text(
    "\n".join(report_lines),
    encoding="utf-8",
)

log()
print(f"Report saved to: {REPORT_FILE}")

con.close()
