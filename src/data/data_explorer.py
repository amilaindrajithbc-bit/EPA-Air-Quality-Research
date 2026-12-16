
import duckdb
import pandas as pd
import streamlit as st


# ============================================================
# 1. DATABASE CONNECTION AND SQL EXPRESSIONS
# ============================================================

def get_connection():
    """Create an in-memory DuckDB connection."""
    return duckdb.connect(":memory:")


def get_date_expression(time_basis="Local"):
    """Return the selected local or UTC date expression."""

    if time_basis == "UTC":
        return 'TRY_CAST("Date GMT" AS DATE)'

    if time_basis == "Local":
        return 'TRY_CAST("Date Local" AS DATE)'

    raise ValueError("Time basis must be Local or UTC.")


def get_time_expression(time_basis="Local"):
    """Return the selected local or UTC time expression."""

    if time_basis == "UTC":
        return 'TRY_CAST("Time GMT" AS TIME)'

    if time_basis == "Local":
        return 'TRY_CAST("Time Local" AS TIME)'

    raise ValueError("Time basis must be Local or UTC.")


def get_measurement_expression():
    """Return the PM2.5 measurement conversion expression."""
    return 'TRY_CAST("Sample Measurement" AS DOUBLE)'


def get_site_expression():
    """Return the complete physical monitoring-site identifier."""

    return """
        CONCAT(
            COALESCE("State Code", ''),
            '-',
            COALESCE("County Code", ''),
            '-',
            COALESCE("Site Num", '')
        )
    """


# ============================================================
# 2. DATE COVERAGE
# ============================================================

@st.cache_data(show_spinner="Reading dataset date coverage...")
def get_date_coverage(path_string):

    con = get_connection()

    try:
        query = f"""
            SELECT
                MIN({get_date_expression("Local")}) AS min_date,
                MAX({get_date_expression("Local")}) AS max_date,
                COUNT(*) AS total_records,
                COUNT({get_measurement_expression()})
                    AS valid_measurements
            FROM read_parquet(?)
        """

        return con.execute(query, [path_string]).df()

    finally:
        con.close()


@st.cache_data(show_spinner="Reading UTC date coverage...")
def get_utc_date_coverage(path_string):

    con = get_connection()

    try:
        query = f"""
            SELECT
                MIN({get_date_expression("UTC")}) AS min_date,
                MAX({get_date_expression("UTC")}) AS max_date,
                COUNT(*) AS total_records,
                COUNT({get_date_expression("UTC")})
                    AS valid_utc_dates
            FROM read_parquet(?)
        """

        return con.execute(query, [path_string]).df()

    finally:
        con.close()


# ============================================================
# 3. MONITORING LOCATIONS
# ============================================================

@st.cache_data(show_spinner="Loading monitoring locations...")
def get_locations(path_string):

    con = get_connection()

    try:
        query = f"""
            SELECT DISTINCT
                "State Code" AS state_code,
                "County Code" AS county_code,
                "Site Num" AS site_num,
                "State Name" AS state_name,
                "County Name" AS county_name,

                TRY_CAST("Latitude" AS DOUBLE) AS latitude,
                TRY_CAST("Longitude" AS DOUBLE) AS longitude,

                {get_site_expression()} AS site_id

            FROM read_parquet(?)

            ORDER BY site_id
        """

        return con.execute(query, [path_string]).df()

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
    max_value,
    time_basis="Local"
):
    """
    Build parameterised SQL conditions.

    The selected date basis is consistently applied to
    the date filter.
    """

    date_expression = get_date_expression(time_basis)

    conditions = [
        f"{date_expression} BETWEEN ? AND ?",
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

        conditions.append(
            f"{get_site_expression()} IN ({placeholders})"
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
    selected_sites,
    time_basis="Local"
):

    con = get_connection()

    try:
        conditions = [
            f"{get_date_expression(time_basis)} BETWEEN ? AND ?",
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

            conditions.append(
                f"{get_site_expression()} IN ({placeholders})"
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
    max_value,
    time_basis="Local"
):

    con = get_connection()

    try:
        where_clause, parameters = build_filters(
            start_date,
            end_date,
            selected_sites,
            min_value,
            max_value,
            time_basis
        )

        query = f"""
            SELECT
                COUNT(*) AS observations,

                COUNT(DISTINCT {get_site_expression()})
                    AS physical_sites,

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
    max_value,
    time_basis="Local"
):

    con = get_connection()

    try:
        where_clause, parameters = build_filters(
            start_date,
            end_date,
            selected_sites,
            min_value,
            max_value,
            time_basis
        )

        date_expression = get_date_expression(time_basis)

        query = f"""
            SELECT
                {date_expression} AS observation_date,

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
    max_value,
    time_basis="Local"
):

    con = get_connection()

    try:
        where_clause, parameters = build_filters(
            start_date,
            end_date,
            selected_sites,
            min_value,
            max_value,
            time_basis
        )

        time_expression = get_time_expression(time_basis)

        query = f"""
            SELECT
                EXTRACT(
                    HOUR FROM {time_expression}
                ) AS observation_hour,

                AVG({get_measurement_expression()})
                    AS average_pm25,

                COUNT(*) AS observations

            FROM read_parquet(?)

            WHERE
                {where_clause}
                AND {time_expression} IS NOT NULL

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
    page_size,
    time_basis="Local"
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
            max_value,
            time_basis
        )

        date_expression = get_date_expression(time_basis)
        time_expression = get_time_expression(time_basis)

        offset = page_number * page_size

        query = f"""
            SELECT
                "State Name" AS state,
                "County Name" AS county,
                "State Code" AS state_code,
                "County Code" AS county_code,
                "Site Num" AS site_num,

                TRY_CAST("Latitude" AS DOUBLE) AS latitude,
                TRY_CAST("Longitude" AS DOUBLE) AS longitude,

                "Date Local" AS date_local,
                "Time Local" AS time_local,

                "Date GMT" AS date_gmt,
                "Time GMT" AS time_gmt,

                {date_expression} AS selected_date,
                {time_expression} AS selected_time,

                {get_measurement_expression()} AS pm25,

                "Units of Measure" AS units,
                "Qualifier" AS qualifier,
                "Method Code" AS method_code,
                "Method Name" AS method_name

            FROM read_parquet(?)

            WHERE {where_clause}

            ORDER BY
                {date_expression},
                {time_expression},
                "State Code",
                "County Code",
                "Site Num"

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


# ============================================================
# 10. TIMESTAMP AND GEOGRAPHIC SUMMARY
# ============================================================

@st.cache_data(show_spinner="Calculating timestamp and geographic coverage...")
def get_timestamp_geography_summary(path_string):

    con = get_connection()

    try:
        query = """
            SELECT
                COUNT(*) AS total_records,

                COUNT(
                    TRY_CAST("Date Local" AS DATE)
                ) AS valid_local_dates,

                COUNT(
                    TRY_CAST(
                        CONCAT("Date GMT", ' ', "Time GMT")
                        AS TIMESTAMP
                    )
                ) AS valid_gmt_timestamps,

                COUNT(
                    TRY_CAST("Latitude" AS DOUBLE)
                ) AS valid_latitudes,

                COUNT(
                    TRY_CAST("Longitude" AS DOUBLE)
                ) AS valid_longitudes,

                COUNT(
                    DISTINCT CONCAT(
                        COALESCE("State Code", ''),
                        '-',
                        COALESCE("County Code", ''),
                        '-',
                        COALESCE("Site Num", '')
                    )
                ) AS physical_sites,

                COUNT(
                    DISTINCT CONCAT(
                        TRY_CAST("Latitude" AS DOUBLE),
                        '-',
                        TRY_CAST("Longitude" AS DOUBLE)
                    )
                ) AS coordinate_pairs,

                MIN(
                    TRY_CAST("Date GMT" AS DATE)
                ) AS first_gmt_date,

                MAX(
                    TRY_CAST("Date GMT" AS DATE)
                ) AS last_gmt_date

            FROM read_parquet(?)
        """

        return con.execute(
            query,
            [path_string]
        ).df()

    finally:
        con.close()


# ============================================================
# 11. GEOGRAPHIC MONITORING SITES
# ============================================================

@st.cache_data(show_spinner="Loading geographic monitoring sites...")
def get_geographic_sites(path_string):

    con = get_connection()

    try:
        query = f"""
            SELECT
                "State Code" AS state_code,
                "County Code" AS county_code,
                "Site Num" AS site_num,
                "State Name" AS state_name,
                "County Name" AS county_name,

                TRY_CAST("Latitude" AS DOUBLE) AS latitude,
                TRY_CAST("Longitude" AS DOUBLE) AS longitude,

                {get_site_expression()} AS site_id

            FROM read_parquet(?)

            WHERE
                TRY_CAST("Latitude" AS DOUBLE)
                    BETWEEN -90 AND 90

                AND
                TRY_CAST("Longitude" AS DOUBLE)
                    BETWEEN -180 AND 180

            QUALIFY ROW_NUMBER() OVER (
                PARTITION BY
                    "State Code",
                    "County Code",
                    "Site Num"

                ORDER BY
                    "Date Local",
                    "Time Local"
            ) = 1

            ORDER BY site_id
        """

        return con.execute(
            query,
            [path_string]
        ).df()

    finally:
        con.close()


# ============================================================
# 12. LOCAL AND UTC TIMESTAMP COMPARISON
# ============================================================

@st.cache_data(show_spinner="Comparing local and GMT timestamps...")
def get_timestamp_comparison(path_string):

    con = get_connection()

    try:
        query = """
            SELECT
                COUNT(*) AS total_records,

                COUNT(
                    TRY_CAST(
                        CONCAT("Date Local", ' ', "Time Local")
                        AS TIMESTAMP
                    )
                ) AS valid_local_timestamps,

                COUNT(
                    TRY_CAST(
                        CONCAT("Date GMT", ' ', "Time GMT")
                        AS TIMESTAMP
                    )
                ) AS valid_gmt_timestamps,

                COUNT(*) FILTER (
                    WHERE
                        TRY_CAST(
                            CONCAT("Date Local", ' ', "Time Local")
                            AS TIMESTAMP
                        ) IS NOT NULL

                        AND

                        TRY_CAST(
                            CONCAT("Date GMT", ' ', "Time GMT")
                            AS TIMESTAMP
                        ) IS NOT NULL
                ) AS comparable_timestamps

            FROM read_parquet(?)
        """

        return con.execute(
            query,
            [path_string]
        ).df()

    finally:
        con.close()


# ============================================================
# 13. UTC DAILY AND HOURLY TRENDS
# ============================================================

@st.cache_data(show_spinner="Creating UTC daily trend...")
def get_daily_trend_utc(
    path_string,
    start_date,
    end_date,
    selected_sites,
    min_value,
    max_value
):

    return get_daily_trend(
        path_string,
        start_date,
        end_date,
        selected_sites,
        min_value,
        max_value,
        time_basis="UTC"
    )


@st.cache_data(show_spinner="Creating UTC hourly trend...")
def get_hourly_trend_utc(
    path_string,
    start_date,
    end_date,
    selected_sites,
    min_value,
    max_value
):

    return get_hourly_trend(
        path_string,
        start_date,
        end_date,
        selected_sites,
        min_value,
        max_value,
        time_basis="UTC"
    )
