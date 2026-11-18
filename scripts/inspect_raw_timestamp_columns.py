
from pathlib import Path
import csv

ROOT = Path(r"D:\EPA_Air_Quality_Research")
filename = "hourly_88101_2024.csv"

matches = list(ROOT.rglob(filename))

if not matches:
    print(f"Could not find {filename} under {ROOT}")
    print("Please locate the original CSV and update the path in this script.")
    raise SystemExit(1)

path = matches[0]
print(f"Original CSV: {path}")
print(f"File size: {path.stat().st_size / (1024**3):.2f} GB")

with path.open("r", encoding="utf-8-sig", newline="") as f:
    reader = csv.DictReader(f)
    print("\nCSV columns:")
    print(reader.fieldnames)

    print("\nFirst 10 timestamp examples:")
    for i, row in enumerate(reader):
        print(
            f"Date GMT={row.get('Date GMT')!r}, "
            f"Time GMT={row.get('Time GMT')!r}, "
            f"Date Local={row.get('Date Local')!r}, "
            f"Time Local={row.get('Time Local')!r}"
        )
        if i == 9:
            break
