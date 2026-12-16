
from pathlib import Path
import importlib.util

import duckdb
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]

SCRIPT_PATH = (
    PROJECT_ROOT
    / "scripts"
    / "build_temporal_datasets_method_consistent.py"
)

# Import the actual research functions without executing main().
spec = importlib.util.spec_from_file_location(
    "temporal_builder",
    SCRIPT_PATH,
)

temporal_builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(temporal_builder)


def create_synthetic_observations(con):
    """Create observations containing valid and invalid temporal pairs."""

    con.execute("""
        CREATE TEMP TABLE observations_2024 (
            state_code VARCHAR,
            county_code VARCHAR,
            site_num VARCHAR,
            poc VARCHAR,
            timestamp_gmt TIMESTAMP,
            date_local DATE,
            time_local TIME,
            measurement DOUBLE,
            latitude DOUBLE,
            longitude DOUBLE,
            qualifier VARCHAR,
            method_code VARCHAR,
            method_name VARCHAR
        )
    """)

    con.execute("""
        INSERT INTO observations_2024 VALUES

        -- Valid pair: same site, POC, method and exact one-hour interval.
        ('12', '086', '6002', '1',
         '2024-01-01 00:00:00', '2023-12-31', '19:00:00',
         10.0, 28.5, -81.2, NULL, 'A', 'Method A'),

        ('12', '086', '6002', '1',
         '2024-01-01 01:00:00', '2023-12-31', '20:00:00',
         12.0, 28.5, -81.2, NULL, 'A', 'Method A'),

        -- Different POC: must not form a pair.
        ('12', '086', '6002', '2',
         '2024-01-01 00:00:00', '2023-12-31', '19:00:00',
         10.0, 28.5, -81.2, NULL, 'A', 'Method A'),

        ('12', '086', '6002', '3',
         '2024-01-01 01:00:00', '2023-12-31', '20:00:00',
         12.0, 28.5, -81.2, NULL, 'A', 'Method A'),

        -- Different Method Codes: must not form a pair.
        ('12', '086', '6003', '1',
         '2024-01-01 00:00:00', '2023-12-31', '19:00:00',
         10.0, 28.5, -81.2, NULL, 'A', 'Method A'),

        ('12', '086', '6003', '1',
         '2024-01-01 01:00:00', '2023-12-31', '20:00:00',
         12.0, 28.5, -81.2, NULL, 'B', 'Method B'),

        -- Thirty-minute interval: must not form a pair.
        ('12', '086', '6004', '1',
         '2024-01-01 00:00:00', '2023-12-31', '19:00:00',
         10.0, 28.5, -81.2, NULL, 'A', 'Method A'),

        ('12', '086', '6004', '1',
         '2024-01-01 00:30:00', '2023-12-31', '19:30:00',
         12.0, 28.5, -81.2, NULL, 'A', 'Method A'),

        -- Negative target measurement: pair is ineligible.
        ('12', '086', '6005', '1',
         '2024-01-01 00:00:00', '2023-12-31', '19:00:00',
         10.0, 28.5, -81.2, NULL, 'A', 'Method A'),

        ('12', '086', '6005', '1',
         '2024-01-01 01:00:00', '2023-12-31', '20:00:00',
         -2.0, 28.5, -81.2, NULL, 'A', 'Method A'),

        -- Negative lag measurement: pair is ineligible.
        ('12', '086', '6006', '1',
         '2024-01-01 00:00:00', '2023-12-31', '19:00:00',
         -1.0, 28.5, -81.2, NULL, 'A', 'Method A'),

        ('12', '086', '6006', '1',
         '2024-01-01 01:00:00', '2023-12-31', '20:00:00',
         12.0, 28.5, -81.2, NULL, 'A', 'Method A')
    """)


@pytest.fixture
def matching_database():

    con = duckdb.connect(":memory:")

    create_synthetic_observations(con)

    temporal_builder.create_pair_views(con, "2024")

    yield con

    con.close()


def test_exact_one_hour_matching(matching_database):

    result = matching_database.execute("""
        SELECT COUNT(*)
        FROM eligible_pairs_2024
    """).fetchone()[0]

    assert result == 1


def test_valid_pair_has_exact_one_hour_difference(
    matching_database,
):

    result = matching_database.execute("""
        SELECT
            target_timestamp_gmt - lag_timestamp_gmt
        FROM eligible_pairs_2024
    """).fetchone()[0]

    assert result.total_seconds() == 3600


def test_valid_pair_uses_same_site_and_poc(
    matching_database,
):

    result = matching_database.execute("""
        SELECT
            state_code,
            county_code,
            site_num,
            poc
        FROM eligible_pairs_2024
    """).fetchone()

    assert result == ("12", "086", "6002", "1")


def test_valid_pair_has_identical_method_codes(
    matching_database,
):

    result = matching_database.execute("""
        SELECT
            target_method_code,
            lag_method_code
        FROM eligible_pairs_2024
    """).fetchone()

    assert result == ("A", "A")


def test_negative_measurements_are_excluded(
    matching_database,
):

    all_pairs = matching_database.execute("""
        SELECT COUNT(*)
        FROM all_pairs_2024
    """).fetchone()[0]

    eligible_pairs = matching_database.execute("""
        SELECT COUNT(*)
        FROM eligible_pairs_2024
    """).fetchone()[0]

    assert all_pairs == 3
    assert eligible_pairs == 1


def test_shared_and_new_sites_are_classified_by_physical_site():

    with duckdb.connect(":memory:") as con:

        con.execute("""
            CREATE TEMP TABLE observations_2024 (
                state_code VARCHAR,
                county_code VARCHAR,
                site_num VARCHAR
            )
        """)

        con.execute("""
            INSERT INTO observations_2024 VALUES
            ('12', '086', '6002'),
            ('12', '086', '6003')
        """)

        con.execute("""
            CREATE TEMP TABLE eligible_pairs_2025 (
                state_code VARCHAR,
                county_code VARCHAR,
                site_num VARCHAR,
                poc VARCHAR
            )
        """)

        con.execute("""
            INSERT INTO eligible_pairs_2025 VALUES
            ('12', '086', '6002', '9'),
            ('12', '086', '6004', '1')
        """)

        temporal_builder.create_site_classification(con)

        results = con.execute("""
            SELECT
                site_num,
                poc,
                site_category
            FROM eligible_2025_classified
            ORDER BY site_num
        """).fetchall()

    assert results == [
        ("6002", "9", "shared_site"),
        ("6004", "1", "new_site"),
    ]


def test_shared_and_new_site_groups_do_not_overlap():

    with duckdb.connect(":memory:") as con:

        con.execute("""
            CREATE TEMP TABLE observations_2024 AS
            SELECT *
            FROM (
                VALUES
                    ('12', '086', '6002'),
                    ('12', '086', '6003')
            ) AS t(state_code, county_code, site_num)
        """)

        con.execute("""
            CREATE TEMP TABLE eligible_pairs_2025 AS
            SELECT *
            FROM (
                VALUES
                    ('12', '086', '6002', '1'),
                    ('12', '086', '6004', '1')
            ) AS t(state_code, county_code, site_num, poc)
        """)

        temporal_builder.create_site_classification(con)

        overlap = con.execute("""
            SELECT COUNT(*)
            FROM (
                SELECT DISTINCT
                    state_code,
                    county_code,
                    site_num
                FROM eligible_2025_classified
                WHERE site_category = 'shared_site'

                INTERSECT

                SELECT DISTINCT
                    state_code,
                    county_code,
                    site_num
                FROM eligible_2025_classified
                WHERE site_category = 'new_site'
            )
        """).fetchone()[0]

    assert overlap == 0
