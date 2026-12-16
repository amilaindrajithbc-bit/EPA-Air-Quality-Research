
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from src.data.data_explorer import (
    get_date_coverage,
    get_utc_date_coverage,
    get_locations,
    get_geographic_sites,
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
    ),
}


# ============================================================
# 2. PAGE HEADER
# ============================================================

st.title("🔎 EPA PM2.5 Data Explorer")

st.caption(
    "Explore method-filtered U.S. EPA PM2.5 observations "
    "for 2024 and 2025 using local or UTC timestamps."
)

st.info(
    "This page uses the existing method-filtered Parquet datasets. "
    "It does not apply the separate temporal modelling eligibility "
    "rule that excludes negative values. Local and UTC selections "
    "use the EPA-provided Date Local/Time Local and "
    "Date GMT/Time GMT fields respectively."
)


# ============================================================
# 3. DATASET AND TIME-BASIS SELECTION
# ============================================================

selection_col1, selection_col2 = st.columns(2)

with selection_col1:
    selected_year = st.radio(
        "Select EPA dataset year",
        options=["2024", "2025"],
        horizontal=True,
        key="epa_explorer_year_v3",
    )

with selection_col2:
    time_basis = st.radio(
        "Timestamp basis",
        options=["Local", "UTC"],
        horizontal=True,
        help=(
            "Local uses Date Local and Time Local. "
            "UTC uses the EPA-provided Date GMT and Time GMT."
        ),
        key="epa_explorer_time_basis_v1",
    )

dataset_path = DATASETS[selected_year]

if not dataset_path.is_file():
    st.error(f"Dataset not found: {dataset_path}")
    st.stop()

path_string = str(dataset_path)

with st.expander("Dataset diagnostic", expanded=False):
    st.write("Selected year:", selected_year)
    st.write("Timestamp basis:", time_basis)
    st.write("Dataset path:", path_string)
    st.write("Dataset exists:", dataset_path.is_file())


# ============================================================
# 4. DATASET COVERAGE
# ============================================================

try:
    # Local coverage retains the dataset-wide record and
    # numeric-measurement counts for the information metrics.
    local_coverage = get_date_coverage(path_string)

    if time_basis == "UTC":
        coverage = get_utc_date_coverage(path_string)
        coverage_date_label = "First UTC Date"
        coverage_end_label = "Last UTC Date"
    else:
        coverage = local_coverage
        coverage_date_label = "First Local Date"
        coverage_end_label = "Last Local Date"

except Exception as exc:
    st.error(f"Unable to read dataset coverage: {exc}")
    st.stop()

if (
    coverage.empty
    or pd.isna(coverage.iloc[0]["min_date"])
    or pd.isna(coverage.iloc[0]["max_date"])
):
    st.error(
        f"Unable to determine {time_basis} date coverage "
        "for the selected dataset."
    )
    st.stop()

min_date = pd.Timestamp(coverage.iloc[0]["min_date"]).date()
max_date = pd.Timestamp(coverage.iloc[0]["max_date"]).date()

if (
    local_coverage.empty
    or pd.isna(local_coverage.iloc[0]["total_records"])
):
    st.error("Unable to determine the dataset record count.")
    st.stop()

total_dataset_records = int(
    local_coverage.iloc[0]["total_records"]
)
valid_measurements = int(
    local_coverage.iloc[0]["valid_measurements"]
)

st.subheader(f"{selected_year} Dataset Information")

c1, c2, c3, c4 = st.columns(4)

c1.metric("Total Records", f"{total_dataset_records:,}")
c2.metric("Numeric PM2.5 Measurements", f"{valid_measurements:,}")
c3.metric(coverage_date_label, str(min_date))
c4.metric(coverage_end_label, str(max_date))

st.caption(
    f"The date range above reflects the selected {time_basis} "
    "timestamp basis. Dataset-wide record and numeric measurement "
    "counts are independent of the selected timestamp basis."
)


# ============================================================
# 5. LOCATION AND DATE FILTERS
# ============================================================

st.divider()
st.subheader("Filter EPA Observations")

try:
    locations = get_locations(path_string)
except Exception as exc:
    st.error(f"Unable to load monitoring locations: {exc}")
    st.stop()

if locations.empty:
    st.warning("No monitoring locations were found.")
    st.stop()

with st.expander("Location and date filters", expanded=True):

    date_selection = st.date_input(
        f"Select {time_basis.lower()} date range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
        key=f"epa_date_range_v3_{selected_year}_{time_basis.lower()}",
    )

    location_labels = (
        locations["site_id"].astype(str)
        + " | "
        + locations["state_name"].fillna("").astype(str)
        + " | "
        + locations["county_name"].fillna("").astype(str)
    )

    label_to_id = dict(zip(location_labels, locations["site_id"]))

    selected_location_labels = st.multiselect(
        "Select monitoring sites (leave empty for all sites)",
        options=location_labels.tolist(),
        default=[],
        key=f"epa_sites_v3_{selected_year}",
    )

    selected_sites = [
        label_to_id[label] for label in selected_location_labels
    ]


# ============================================================
# 6. VALIDATE DATE SELECTION
# ============================================================

if (
    not isinstance(date_selection, (tuple, list))
    or len(date_selection) != 2
):
    st.warning("Please select both a start date and an end date.")
    st.stop()

start_date, end_date = date_selection

if start_date > end_date:
    st.error("Start date must not be after end date.")
    st.stop()


# ============================================================
# 7. CONCENTRATION FILTER
# ============================================================

try:
    measurement_range = get_measurement_range(
        path_string,
        start_date,
        end_date,
        selected_sites,
        time_basis=time_basis,
    )
except Exception as exc:
    st.error(f"Unable to calculate measurement range: {exc}")
    st.stop()

if (
    measurement_range.empty
    or pd.isna(measurement_range.iloc[0]["min_value"])
    or pd.isna(measurement_range.iloc[0]["max_value"])
):
    st.warning(
        f"No numeric measurements were found for the selected "
        f"{time_basis} dates and sites."
    )
    st.stop()

absolute_min = float(measurement_range.iloc[0]["min_value"])
absolute_max = float(measurement_range.iloc[0]["max_value"])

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
        value=(absolute_min, absolute_max),
        key=(
            f"epa_concentration_v3_{selected_year}_"
            f"{time_basis.lower()}"
        ),
    )


# ============================================================
# 8. FILTERED SUMMARY STATISTICS
# ============================================================

try:
    summary = get_summary(
        path_string,
        start_date,
        end_date,
        selected_sites,
        selected_min,
        selected_max,
        time_basis=time_basis,
    )
except Exception as exc:
    st.error(f"Unable to calculate summary statistics: {exc}")
    st.stop()

st.divider()
st.subheader("Filtered Observation Summary")

if summary.empty or int(summary.iloc[0]["observations"]) == 0:
    st.warning(
        "No observations match the selected filters. "
        "Please adjust your date, site or concentration range."
    )
    st.stop()

row = summary.iloc[0]
filtered_total_records = int(row["observations"])

m1, m2, m3, m4 = st.columns(4)
m1.metric("Observations", f"{filtered_total_records:,}")
m2.metric("Physical Sites", f"{int(row['physical_sites']):,}")
m3.metric("Mean PM2.5", f"{row['mean_pm25']:.2f} µg/m³")
m4.metric("Maximum PM2.5", f"{row['maximum_pm25']:.2f} µg/m³")

m5, m6 = st.columns(2)
m5.metric("Median PM2.5", f"{row['median_pm25']:.2f} µg/m³")
m6.metric("Minimum PM2.5", f"{row['minimum_pm25']:.2f} µg/m³")


# ============================================================
# 9. DAILY CONCENTRATION TREND
# ============================================================

st.divider()
st.subheader(f"Daily PM2.5 Concentration Trend ({time_basis})")

try:
    daily_data = get_daily_trend(
        path_string,
        start_date,
        end_date,
        selected_sites,
        selected_min,
        selected_max,
        time_basis=time_basis,
    )
except Exception as exc:
    st.error(f"Unable to calculate the daily trend: {exc}")
    daily_data = pd.DataFrame()

if not daily_data.empty:
    fig_daily = px.line(
        daily_data,
        x="observation_date",
        y="average_pm25",
        markers=True,
        title=f"Daily Average PM2.5 Concentration ({time_basis})",
        hover_data=["observations"],
    )

    fig_daily.update_layout(
        xaxis_title=f"{time_basis} Date",
        yaxis_title="Average PM2.5 (µg/m³)",
        height=430,
    )

    st.plotly_chart(fig_daily, width="stretch")
    st.caption(
        f"Daily averages are calculated using the selected "
        f"{time_basis} dates and the active site/concentration filters."
    )
else:
    st.info("No daily observations available for these filters.")


# ============================================================
# 10. HOURLY CONCENTRATION PATTERN
# ============================================================

st.subheader(f"Hourly PM2.5 Concentration Pattern ({time_basis})")

try:
    hourly_data = get_hourly_trend(
        path_string,
        start_date,
        end_date,
        selected_sites,
        selected_min,
        selected_max,
        time_basis=time_basis,
    )
except Exception as exc:
    st.error(f"Unable to calculate the hourly pattern: {exc}")
    hourly_data = pd.DataFrame()

if not hourly_data.empty:
    hourly_data = hourly_data.dropna(
        subset=["observation_hour"]
    ).copy()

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
            title=(
                f"Average PM2.5 Concentration by {time_basis} Hour"
            ),
            hover_data=["observations"],
        )

        fig_hourly.update_layout(
            xaxis_title=f"{time_basis} Hour",
            yaxis_title="Average PM2.5 (µg/m³)",
            height=420,
        )

        st.plotly_chart(fig_hourly, width="stretch")
    else:
        st.info("No valid hour values are available.")
else:
    st.info("No hourly observations available for these filters.")


# ============================================================
# 11. GEOGRAPHIC COVERAGE
# ============================================================

st.divider()
st.subheader("Geographic Coverage of EPA Monitoring Sites")

try:
    geographic_sites = get_geographic_sites(path_string)
except Exception as exc:
    st.error(f"Unable to load geographic monitoring-site data: {exc}")
    geographic_sites = pd.DataFrame()

if not geographic_sites.empty:
    geographic_sites = geographic_sites.copy()

    # Ensure the map receives numeric coordinates and valid points.
    geographic_sites["latitude"] = pd.to_numeric(
        geographic_sites["latitude"], errors="coerce"
    )
    geographic_sites["longitude"] = pd.to_numeric(
        geographic_sites["longitude"], errors="coerce"
    )

    geographic_sites = geographic_sites.dropna(
        subset=["latitude", "longitude"]
    )

    geographic_sites = geographic_sites[
        geographic_sites["latitude"].between(-90, 90)
        & geographic_sites["longitude"].between(-180, 180)
    ]

if geographic_sites.empty:
    st.info("No valid geographic coordinates are available to map.")
else:
    geographic_site_count = (
        geographic_sites["site_id"].nunique()
        if "site_id" in geographic_sites.columns
        else len(geographic_sites)
    )

    geo_col1, geo_col2 = st.columns(2)
    geo_col1.metric(
        "Mapped Physical Monitoring Sites",
        f"{geographic_site_count:,}",
    )
    geo_col2.metric(
        "Valid Coordinate Records",
        f"{len(geographic_sites):,}",
    )

    hover_columns = [
        column
        for column in ["site_id", "state_name", "county_name"]
        if column in geographic_sites.columns
    ]

    fig_map = px.scatter_geo(
        geographic_sites,
        lat="latitude",
        lon="longitude",
        hover_name=(
            "site_id" if "site_id" in geographic_sites.columns else None
        ),
        hover_data=hover_columns,
        scope="usa",
        title=f"{selected_year} EPA PM2.5 Monitoring Site Locations",
    )

    fig_map.update_traces(
        marker={
            "size": 6,
            "opacity": 0.7,
        }
    )
    fig_map.update_layout(
        height=560,
        margin={"l": 0, "r": 0, "t": 55, "b": 0},
        geo={
            "showland": True,
            "landcolor": "rgb(235, 235, 235)",
            "showlakes": True,
            "lakecolor": "rgb(255, 255, 255)",
        },
    )

    st.plotly_chart(fig_map, width="stretch")

    st.caption(
        "The map shows physical monitoring-site coordinates from "
        "the selected year's method-filtered dataset. It is a site "
        "coverage map, not a concentration surface or pollution "
        "interpolation map."
    )


# ============================================================
# 12. OBSERVATION TABLE WITH AUTOMATIC PAGINATION
# ============================================================

st.divider()
st.subheader("EPA Observation Records")

total_records = filtered_total_records

page_size = st.selectbox(
    "Records per page",
    [25, 50, 100, 250],
    index=1,
    key=f"epa_page_size_v4_{selected_year}",
)

total_pages = max(
    1,
    (total_records + page_size - 1) // page_size,
)

page_key = (
    f"epa_current_page_{selected_year}_{time_basis.lower()}"
)

if page_key not in st.session_state:
    st.session_state[page_key] = 1

filter_signature = (
    selected_year,
    time_basis,
    str(start_date),
    str(end_date),
    tuple(sorted(str(site) for site in selected_sites)),
    selected_min,
    selected_max,
    page_size,
)

signature_key = (
    f"epa_filter_signature_{selected_year}_{time_basis.lower()}"
)

if st.session_state.get(signature_key) != filter_signature:
    st.session_state[signature_key] = filter_signature
    st.session_state[page_key] = 1

current_page = max(
    1,
    min(int(st.session_state[page_key]), total_pages),
)
st.session_state[page_key] = current_page


# ------------------------------------------------------------
# 12.1 PAGINATION CONTROLS
# ------------------------------------------------------------

previous_col, page_info_col, next_col = st.columns([1, 2, 1])

with previous_col:
    if st.button(
        "← Previous",
        disabled=current_page <= 1,
        width="stretch",
        key=f"epa_previous_{selected_year}_{time_basis.lower()}",
    ):
        st.session_state[page_key] = current_page - 1
        st.rerun()

with page_info_col:
    st.markdown(
        (
            "<div style='text-align:center; padding-top:8px;'>"
            f"<b>Page {current_page} of {total_pages}</b>"
            "</div>"
        ),
        unsafe_allow_html=True,
    )

with next_col:
    if st.button(
        "Next →",
        disabled=current_page >= total_pages,
        width="stretch",
        key=f"epa_next_{selected_year}_{time_basis.lower()}",
    ):
        st.session_state[page_key] = current_page + 1
        st.rerun()


# ------------------------------------------------------------
# 12.2 RECORD COUNTS
# ------------------------------------------------------------

start_record = (
    (current_page - 1) * page_size + 1
    if total_records > 0
    else 0
)
end_record = min(current_page * page_size, total_records)

count_col1, count_col2, count_col3 = st.columns(3)
count_col1.metric("Total Matching Records", f"{total_records:,}")
count_col2.metric("Records Per Page", f"{page_size:,}")
count_col3.metric(
    "Currently Displayed",
    f"{start_record:,}–{end_record:,}",
)

st.caption(
    f"Showing records {start_record:,}–{end_record:,} "
    f"of {total_records:,} matching records."
)


# ------------------------------------------------------------
# 12.3 RETRIEVE CURRENT PAGE
# ------------------------------------------------------------

try:
    observations = get_observations(
        path_string,
        start_date,
        end_date,
        selected_sites,
        selected_min,
        selected_max,
        current_page - 1,
        page_size,
        time_basis=time_basis,
    )
except Exception as exc:
    st.error(f"Unable to retrieve observation records: {exc}")
    observations = pd.DataFrame()

if observations.empty:
    st.info("No observation records are available for this page.")
else:
    st.dataframe(
        observations,
        width="stretch",
        hide_index=True,
    )


# ============================================================
# 13. CSV EXPORT
# ============================================================

st.subheader("Download Filtered Observations")

st.caption(
    "The download contains the records displayed on the current "
    "page, not the complete filtered dataset. Both Local and GMT "
    "timestamp columns are included in the observation output."
)

st.download_button(
    label="Download displayed page as CSV",
    data=observations.to_csv(index=False).encode("utf-8"),
    file_name=(
        f"epa_pm25_{selected_year}_{time_basis.lower()}_page_"
        f"{current_page}.csv"
    ),
    mime="text/csv",
    disabled=observations.empty,
)


# ============================================================
# 14. FOOTER
# ============================================================

st.divider()

st.caption(
    "EPA PM2.5 Research & Prediction System | "
    "Data Explorer | U.S. EPA Parameter 88101"
)
