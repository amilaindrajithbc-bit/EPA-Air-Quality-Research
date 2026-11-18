
from pathlib import Path
import duckdb

ROOT = Path(__file__).resolve().parents[1]

TRAIN = ROOT / "data/processed/spatial_dataset/spatial_train_2024.parquet"
TEST = ROOT / "data/processed/spatial_dataset/spatial_test_2024.parquet"

con = duckdb.connect()

train = str(TRAIN).replace("\\", "/")
test = str(TEST).replace("\\", "/")

query = f"""
WITH train_sites AS (
    SELECT DISTINCT state_code, county_code, site_num
    FROM read_parquet('{train}')
),
test_sites AS (
    SELECT DISTINCT state_code, county_code, site_num
    FROM read_parquet('{test}')
)
SELECT
    (SELECT COUNT(*) FROM test_sites) AS test_physical_sites,
    COUNT(*) AS shared_physical_sites,
    (SELECT COUNT(*) FROM test_sites) - COUNT(*) AS unseen_physical_sites
FROM test_sites t
INNER JOIN train_sites tr
    ON t.state_code = tr.state_code
    AND t.county_code = tr.county_code
    AND t.site_num = tr.site_num;
"""

print("PHYSICAL SITE OVERLAP ANALYSIS")
print(con.execute(query).df().to_string(index=False))

con.close()

