
from pathlib import Path
import hashlib

files = [
    "data/processed/temporal_validation_split_method_consistent/primary_train_jan_sep.parquet",
    "data/processed/temporal_validation_split_method_consistent/primary_validation_oct_dec.parquet",
    "data/processed/temporal_validation_split_method_consistent/sensitivity_train_jan_sep.parquet",
    "data/processed/temporal_validation_split_method_consistent/sensitivity_validation_oct_dec.parquet",
    "data/processed/temporal_transfer_2025_utc_strict/train_2024_before_2025_utc_cutoff.parquet",
    "data/processed/matched_temporal_dataset_method_consistent/matched_test_2025_shared.parquet",
    "data/processed/matched_temporal_dataset_method_consistent/matched_test_2025_new.parquet",
    "scripts/train_temporal_models.py",
    "scripts/build_temporal_validation_split_method_consistent.py",
    "scripts/train_temporal_transfer_2025_utc_strict.py",
]

results = []

for filename in files:
    path = Path(filename)

    if not path.is_file():
        line = f"MISSING | {filename}"
    else:
        digest = hashlib.sha256()

        with path.open("rb") as file:
            for chunk in iter(lambda: file.read(8 * 1024 * 1024), b""):
                digest.update(chunk)

        line = (
            f"{digest.hexdigest()} | "
            f"{path.stat().st_size} bytes | {filename}"
        )

    print(line)
    results.append(line)

output = Path(
    "reports/temporal_analysis/temporal_experiment_sha256.txt"
)

output.write_text("\n".join(results) + "\n", encoding="utf-8")

print("\nFingerprint report saved:", output)
