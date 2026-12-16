
import requests
import json
from pathlib import Path

url = "https://power.larc.nasa.gov/api/temporal/hourly/point"

params = {
    "parameters": "T2M,RH2M,WS10M,WD10M,PRECTOTCORR",
    "community": "RE",
    "longitude": -87.880258,
    "latitude": 30.497478,
    "start": "20240101",
    "end": "20240107",
    "format": "JSON",
    "time-standard": "UTC"
}

print("Requesting NASA POWER sample data...")

try:
    response = requests.get(
        url,
        params=params,
        timeout=120
    )

    print("HTTP status:", response.status_code)
    response.raise_for_status()

    data = response.json()

    if "properties" not in data:
        raise ValueError("Unexpected API response structure.")

    parameters = data["properties"]["parameter"]

    print("\nAVAILABLE PARAMETERS:")
    for name, values in parameters.items():
        print(
            name,
            "observations:",
            len(values),
            "sample:",
            list(values.items())[:3]
        )

    output_dir = Path(
        r"D:\EPA_Air_Quality_Research\data\raw\nasa_power"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / "nasa_power_pilot_2024.json"

    output_file.write_text(
        json.dumps(data, indent=2),
        encoding="utf-8"
    )

    print("\nSUCCESS")
    print("Saved:", output_file)

except requests.RequestException as exc:
    print("\nNETWORK/API ERROR:", exc)

except (ValueError, KeyError, TypeError) as exc:
    print("\nDATA VALIDATION ERROR:", exc)
