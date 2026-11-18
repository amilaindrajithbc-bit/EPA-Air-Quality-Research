

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from src.data.data_explorer import (
    get_date_coverage,
    get_locations,
    get_measurement_range,
    get_summary,
    get_daily_trend,
    get_hourly_trend,
    get_observations,
)


# ============================================================
# 1. DATASET CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATASETS = {
    "2024": (
        ROOT / "data" / "processed"
        / "method_filtered"
        / "pm25_2024_method_filtered.parquet"
    ),
    "2025": (
        ROOT / "data" / "processed"
        / "method_filtered"
        / "pm25_2025_method_filtered.parquet"
    )
}


# ============================================================
# 2. PAGE HEADER
# ============================================================

st.title("🔎 EPA PM2.5 Data Explorer")

st.caption(
    "Explore method-filtered U.S. EPA PM2.5 observations "
    "for 2024 and 2025."
)

st.info(
    "This page uses the existing method-filtered Parquet "
    "datasets. It does not apply the separate temporal "
    "modelling eligibility rule that excludes negative values."
)


# ============================================================
# 3. DATASET SELECTION
# ============================================================

selected_year = st.selectbox(
    "Select EPA dataset year",
    ["2024", "2025"]
)

dataset_path = DATASETS[selected_year]

if not dataset_path.exists():

    st.error(f"Dataset not found: {dataset_path}")

    st.stop()

path_string = str(dataset_path)


# ============================================================
# 4. DATASET COVERAGE
# ============================================================

coverage = get_date_coverage(path_string)

if (
    coverage.empty
    or pd.isna(coverage.iloc[0]["min_date"])
):

    st.error("Unable to determine the dataset date coverage.")

    st.stop()

min_date = pd.Timestamp(
    coverage.iloc[0]["min_date"]
).date()

max_date = pd.Timestamp(
    coverage.iloc[0]["max_date"]
).date()

total_records = int(
    coverage.iloc[0]["total_records"]
)

valid_measurements = int(
    coverage.iloc[0]["valid_measurements"]
)

st.subheader(f"{selected_year} Dataset Information")

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Total Records",
    f"{total_records:,}"
)

c2.metric(
    "Valid Numeric Measurements",
    f"{valid_measurements:,}"
)

c3.metric(
    "First Local Date",
    str(min_date)
)

c4.metric(
    "Last Local Date",
    str(max_date)
)


# ============================================================
# 5. LOCATION AND DATE FILTERS
# ============================================================

st.divider()

st.subheader("Filter EPA Observations")

locations = get_locations(path_string)

if locations.empty:

    st.warning("No monitoring locations were found.")

    st.stop()

with st.expander(
    "Location and date filters",
    expanded=True
):

    date_selection = st.date_input(
        "Select local date range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date
    )

    location_labels = (
        locations["site_id"].astype(str)
        + " | "
        + locations["state_name"].fillna("").astype(str)
        + " | "
        + locations["county_name"].fillna("").astype(str)
    )

    label_to_id = dict(
        zip(
            location_labels,
            locations["site_id"]
        )
    )

    selected_location_labels = st.multiselect(
        "Select monitoring sites (leave empty for all sites)",
        options=location_labels.tolist(),
        default=[]
    )

    selected_sites = [
        label_to_id[label]
        for label in selected_location_labels
    ]


# ============================================================
# 6. VALIDATE DATE SELECTION
# ============================================================

if (
    not isinstance(date_selection, (tuple, list))
    or len(date_selection) != 2
):

    st.warning(
        "Please select both a start date and an end date."
    )

    st.stop()

start_date, end_date = date_selection

if start_date > end_date:

    st.error("Start date must not be after end date.")

    st.stop()


# ============================================================
# 7. CONCENTRATION FILTER
# ============================================================

measurement_range = get_measurement_range(
    path_string,
    start_date,
    end_date,
    selected_sites
)

if (
    measurement_range.empty
    or pd.isna(measurement_range.iloc[0]["min_value"])
):

    st.warning(
        "No numeric measurements were found for these filters."
    )

    st.stop()

absolute_min = float(
    measurement_range.iloc[0]["min_value"]
)

absolute_max = float(
    measurement_range.iloc[0]["max_value"]
)

if absolute_min == absolute_max:

    selected_min = absolute_min
    selected_max = absolute_max

    st.write(
        f"All available measurements equal "
        f"{absolute_min:.3f} µg/m³."
    )

else:

    selected_min, selected_max = st.slider(
        "PM2.5 concentration range (µg/m³)",
        min_value=absolute_min,
        max_value=absolute_max,
        value=(absolute_min, absolute_max)
    )


# ============================================================
# 8. SUMMARY STATISTICS
# ============================================================

summary = get_summary(
    path_string,
    start_date,
    end_date,
    selected_sites,
    selected_min,
    selected_max
)

st.divider()

st.subheader("Filtered Observation Summary")

if summary.empty or int(summary.iloc[0]["observations"]) == 0:

    st.warning(
        "No observations match the selected filters. "
        "Please adjust your date, site or concentration range."
    )

    st.stop()

row = summary.iloc[0]

m1, m2, m3, m4 = st.columns(4)

m1.metric(
    "Observations",
    f"{int(row['observations']):,}"
)

m2.metric(
    "Physical Sites",
    f"{int(row['physical_sites']):,}"
)

m3.metric(
    "Mean PM2.5",
    f"{row['mean_pm25']:.2f}"
)

m4.metric(
    "Maximum PM2.5",
    f"{row['maximum_pm25']:.2f}"
)

m5, m6 = st.columns(2)

m5.metric(
    "Median PM2.5",
    f"{row['median_pm25']:.2f}"
)

m6.metric(
    "Minimum PM2.5",
    f"{row['minimum_pm25']:.2f}"
)


# ============================================================
# 9. DAILY CONCENTRATION TREND
# ============================================================

st.divider()

st.subheader("Daily PM2.5 Concentration Trend")

daily_data = get_daily_trend(
    path_string,
    start_date,
    end_date,
    selected_sites,
    selected_min,
    selected_max
)

if not daily_data.empty:

    fig_daily = px.line(
        daily_data,
        x="observation_date",
        y="average_pm25",
        markers=True,
        title="Daily Average PM2.5 Concentration"
    )

    fig_daily.update_layout(
        xaxis_title="Local Date",
        yaxis_title="Average PM2.5 (µg/m³)",
        height=430
    )

    st.plotly_chart(
        fig_daily,
        use_container_width=True
    )

    st.caption(
        "Daily averages are calculated from observations "
        "matching the selected filters."
    )

else:

    st.info("No daily observations available.")


# ============================================================
# 10. HOURLY CONCENTRATION TREND
# ============================================================

st.subheader("Hourly PM2.5 Concentration Pattern")

hourly_data = get_hourly_trend(
    path_string,
    start_date,
    end_date,
    selected_sites,
    selected_min,
    selected_max
)

if not hourly_data.empty:

    hourly_data["Hour Label"] = (
        hourly_data["observation_hour"]
        .astype(int)
        .astype(str)
        .str.zfill(2)
        + ":00"
    )

    fig_hourly = px.bar(
        hourly_data,
        x="Hour Label",
        y="average_pm25",
        title="Average PM2.5 Concentration by Local Hour",
        hover_data=["observations"]
    )

    fig_hourly.update_layout(
        xaxis_title="Local Hour",
        yaxis_title="Average PM2.5 (µg/m³)",
        height=420
    )

    st.plotly_chart(
        fig_hourly,
        use_container_width=True
    )

else:

    st.info("No hourly observations available.")


# ============================================================
# 11. OBSERVATION TABLE
# ============================================================

st.divider()

st.subheader("EPA Observation Records")

page_size = st.selectbox(
    "Records per page",
    [25, 50, 100, 250],
    index=1
)

page_number = st.number_input(
    "Page number (starting from 1)",
    min_value=1,
    value=1,
    step=1
)

observations = get_observations(
    path_string,
    start_date,
    end_date,
    selected_sites,
    selected_min,
    selected_max,
    int(page_number) - 1,
    page_size
)

st.write(
    f"Displaying {len(observations):,} records "
    f"on page {int(page_number)}."
)

st.dataframe(
    observations,
    use_container_width=True,
    hide_index=True
)


# ============================================================
# 12. CSV EXPORT
# ============================================================

st.subheader("Download Filtered Observations")

st.caption(
    "The download contains the records displayed on the "
    "current page, not the complete filtered dataset."
)

st.download_button(
    label="Download displayed page as CSV",
    data=observations.to_csv(index=False).encode("utf-8"),
    file_name=(
        f"epa_pm25_{selected_year}_page_"
        f"{int(page_number)}.csv"
    ),
    mime="text/csv"
)


# ============================================================
# 13. FOOTER
# ============================================================

st.divider()

st.caption(
    "EPA PM2.5 Research & Prediction System | "
    "Data Explorer | U.S. EPA Parameter 88101"
)
