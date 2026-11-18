
from pathlib import Path
import pandas as pd

# 1. Find the project directory
PROJECT_DIR = Path(__file__).resolve().parent.parent

# 2. Find the raw data folder
RAW_DIR = PROJECT_DIR / "data" / "raw"

# 3. Define the 2024 CSV file
csv_path = RAW_DIR / "hourly_88101_2024.csv"

# 4. Check whether the file exists
if not csv_path.exists():
    raise FileNotFoundError(
        f"Dataset not found: {csv_path}"
    )

print("Dataset found:", csv_path.name)

# 5. Display the file size
size_gb = csv_path.stat().st_size / (1024 ** 3)
print(f"File size: {size_gb:.2f} GB")

# 6. Read only 1,000 rows
df = pd.read_csv(csv_path, nrows=1000)

# 7. Inspect the data
print("\nFirst five rows:")
print(df.head())

print("\nColumn names:")
print(df.columns.tolist())

print("\nData types:")
print(df.dtypes)

print("\nSample shape:", df.shape)
