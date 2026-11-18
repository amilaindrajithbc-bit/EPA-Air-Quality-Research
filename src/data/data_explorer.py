
import duckdb
import pandas as pd
import streamlit as st


# ============================================================
# 1. DATABASE CONNECTION
# ============================================================

def get_connection():
    """Create an in-memory DuckDB connection."""
    return duckdb.connect(":memory:")


def get_date_expression():
    """Return the local date conversion expression."""
    return 'TRY_CAST("Date Local" AS DATE)'


def get_measurement_expression():
    """Return the PM2.5 measurement conversion expression."""
    return 'TRY_CAST("Sample Measurement" AS DOUBLE)'


# ============================================================
# 2. DATE COVERAGE
# ============================================================

@st.cache_data(show_spinner="Reading dataset date coverage...")
def get_date_coverage(path_string):

    con = get_connection()

    try:

        query = f"""
            SELECT
                MIN({get_date_expression()}) AS min_date,
                MAX({get_date_expression()}) AS max_date,
                COUNT(*) AS total_records,
                COUNT({get_measurement_expression()})
                    AS valid_measurements
            FROM read_parquet(?)
        """

        return con.execute(
            query,
            [path_string]
        ).df()

    finally:
        con.close()


# ============================================================
# 3. MONITORING LOCATIONS
# ============================================================

@st.cache_data(show_spinner="Loading monitoring locations...")
def get_locations(path_string):

    con = get_connection()

    try:

        query = """
            SELECT DISTINCT
                "State Code" AS state_code,
                "County Code" AS county_code,
                "Site Num" AS site_num,
                "State Name" AS state_name,
                "County Name" AS county_name,

                CONCAT(
                    COALESCE("State Code", ''),
                    '-',
                    COALESCE("County Code", ''),
                    '-',
                    COALESCE("Site Num", '')
                ) AS site_id

            FROM read_parquet(?)

            ORDER BY site_id
        """

        return con.execute(
            query,
            [path_string]
        ).df()

    finally:
        con.close()


# ============================================================
# 4. FILTER BUILDER
# ============================================================

def build_filters(
    start_date,
    end_date,
    selected_sites,
    min_value,
    max_value
):
    """
    Build parameterised SQL conditions for filtering.

    Returns:
        where_clause, parameters
    """

    conditions = [
        f"{get_date_expression()} BETWEEN ? AND ?",
        f"{get_measurement_expression()} BETWEEN ? AND ?"
    ]

    parameters = [
        start_date,
        end_date,
        min_value,
        max_value
    ]

    if selected_sites:

        placeholders = ", ".join(
            ["?"] * len(selected_sites)
        )

        site_expression = """
            CONCAT(
                COALESCE("State Code", ''),
                '-',
                COALESCE("County Code", ''),
                '-',
                COALESCE("Site Num", '')
            )
        """

        conditions.append(
            f"{site_expression} IN ({placeholders})"
        )

        parameters.extend(selected_sites)

    return " AND ".join(conditions), parameters


# ============================================================
# 5. PM2.5 MEASUREMENT RANGE
# ============================================================

@st.cache_data(show_spinner="Calculating concentration statistics...")
def get_measurement_range(
    path_string,
    start_date,
    end_date,
    selected_sites
):

    con = get_connection()

    try:

        conditions = [
            f"{get_date_expression()} BETWEEN ? AND ?",
            f"{get_measurement_expression()} IS NOT NULL"
        ]

        parameters = [
            start_date,
            end_date
        ]

        if selected_sites:

            placeholders = ", ".join(
                ["?"] * len(selected_sites)
            )

            site_expression = """
                CONCAT(
                    COALESCE("State Code", ''),
                    '-',
                    COALESCE("County Code", ''),
                    '-',
                    COALESCE("Site Num", '')
                )
            """

            conditions.append(
                f"{site_expression} IN ({placeholders})"
            )

            parameters.extend(selected_sites)

        query = f"""
            SELECT
                MIN({get_measurement_expression()}) AS min_value,
                MAX({get_measurement_expression()}) AS max_value

            FROM read_parquet(?)

            WHERE {" AND ".join(conditions)}
        """

        return con.execute(
            query,
            [path_string] + parameters
        ).df()

    finally:
        con.close()


# ============================================================
# 6. SUMMARY STATISTICS
# ============================================================

@st.cache_data(show_spinner="Calculating summary statistics...")
def get_summary(
    path_string,
    start_date,
    end_date,
    selected_sites,
    min_value,
    max_value
):

    con = get_connection()

    try:

        where_clause, parameters = build_filters(
            start_date,
            end_date,
            selected_sites,
            min_value,
            max_value
        )

        query = f"""
            SELECT
                COUNT(*) AS observations,

                COUNT(DISTINCT CONCAT(
                    COALESCE("State Code", ''),
                    '-',
                    COALESCE("County Code", ''),
                    '-',
                    COALESCE("Site Num", '')
                )) AS physical_sites,

                AVG({get_measurement_expression()})
                    AS mean_pm25,

                MEDIAN({get_measurement_expression()})
                    AS median_pm25,

                MIN({get_measurement_expression()})
                    AS minimum_pm25,

                MAX({get_measurement_expression()})
                    AS maximum_pm25

            FROM read_parquet(?)

            WHERE {where_clause}
        """

        return con.execute(
            query,
            [path_string] + parameters
        ).df()

    finally:
        con.close()


# ============================================================
# 7. DAILY CONCENTRATION TREND
# ============================================================

@st.cache_data(show_spinner="Creating daily trend...")
def get_daily_trend(
    path_string,
    start_date,
    end_date,
    selected_sites,
    min_value,
    max_value
):

    con = get_connection()

    try:

        where_clause, parameters = build_filters(
            start_date,
            end_date,
            selected_sites,
            min_value,
            max_value
        )

        query = f"""
            SELECT
                {get_date_expression()} AS observation_date,

                AVG({get_measurement_expression()})
                    AS average_pm25,

                COUNT(*) AS observations

            FROM read_parquet(?)

            WHERE {where_clause}

            GROUP BY observation_date

            ORDER BY observation_date
        """

        return con.execute(
            query,
            [path_string] + parameters
        ).df()

    finally:
        con.close()


# ============================================================
# 8. HOURLY CONCENTRATION TREND
# ============================================================

@st.cache_data(show_spinner="Creating hourly trend...")
def get_hourly_trend(
    path_string,
    start_date,
    end_date,
    selected_sites,
    min_value,
    max_value
):

    con = get_connection()

    try:

        where_clause, parameters = build_filters(
            start_date,
            end_date,
            selected_sites,
            min_value,
            max_value
        )

        query = f"""
            SELECT

                TRY_CAST(
                    SUBSTRING("Time Local", 1, 2)
                    AS INTEGER
                ) AS observation_hour,

                AVG({get_measurement_expression()})
                    AS average_pm25,

                COUNT(*) AS observations

            FROM read_parquet(?)

            WHERE {where_clause}

            GROUP BY observation_hour

            ORDER BY observation_hour
        """

        return con.execute(
            query,
            [path_string] + parameters
        ).df()

    finally:
        con.close()


# ============================================================
# 9. PAGINATED OBSERVATION RECORDS
# ============================================================

@st.cache_data(show_spinner="Retrieving observation records...")
def get_observations(
    path_string,
    start_date,
    end_date,
    selected_sites,
    min_value,
    max_value,
    page_number,
    page_size
):

    if page_number < 0:
        raise ValueError("Page number cannot be negative.")

    if page_size <= 0:
        raise ValueError("Page size must be greater than zero.")

    con = get_connection()

    try:

        where_clause, parameters = build_filters(
            start_date,
            end_date,
            selected_sites,
            min_value,
            max_value
        )

        offset = page_number * page_size

        query = f"""
            SELECT
                "State Name" AS state,
                "County Name" AS county,
                "State Code" AS state_code,
                "County Code" AS county_code,
                "Site Num" AS site_num,
                "Date Local" AS date_local,
                "Time Local" AS time_local,

                {get_measurement_expression()}
                    AS pm25,

                "Units of Measure" AS units,
                "Qualifier" AS qualifier,
                "Method Code" AS method_code,
                "Method Name" AS method_name

            FROM read_parquet(?)

            WHERE {where_clause}

            ORDER BY
                {get_date_expression()},
                "Time Local"

            LIMIT ? OFFSET ?
        """

        return con.execute(
            query,
            [path_string] + parameters + [
                page_size,
                offset
            ]
        ).df()

    finally:
        con.close()
