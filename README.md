# EPA PM2.5 Air Quality Research and Prediction Application

## Evaluating the Robustness of PM2.5 Prediction Across Time and Monitoring Locations Using U.S. EPA Regulatory Data

---

## 1. Project Overview

This project investigates the robustness of PM2.5 prediction across time and monitoring locations using hourly observations obtained from the United States Environmental Protection Agency (US EPA) Air Quality System (AQS).

The research uses the EPA PM2.5 parameter code `88101` for 2024 and 2025. It combines large-scale data processing and quality auditing with separate temporal-transfer and held-out-site spatial experiments. It also examines qualifier handling, measurement-method consistency, concentration-dependent prediction errors, and supplementary environmental-data matching.

The project includes:

- Large-scale EPA CSV processing and Parquet conversion.
- Data-quality, measurement-method, timestamp, qualifier and negative-value audits.
- Physical monitoring-site and monitoring-series identification.
- Matched one-hour temporal dataset construction.
- Strict UTC temporal-transfer evaluation.
- Held-out physical-site spatial modelling.
- Persistence and training-mean baseline comparisons.
- Concentration-band and site-level error analysis.
- Cross-EPA-region proximity analysis.
- Supplementary NASA POWER pilot matching and ERA5 site-to-grid mapping.
- An interactive Streamlit research application.

The application provides three principal pages: **Project Overview**, **Data Explorer**, and **Model Analysis**. It supports exploration of processed EPA data and inspection of the research model analyses. The application is a research exploration tool; it does not establish operational forecasting capability.

### Research title

**Evaluating the Robustness of PM2.5 Prediction Across Time and Monitoring Locations Using U.S. EPA Regulatory Data**

## 2. Research Objectives

The main objectives are to:

1. Process and analyse large-scale hourly EPA PM2.5 datasets.
2. Investigate the quality, coverage and characteristics of regulatory air-quality observations.
3. Examine measurement methods, qualifier information and temporal observation eligibility.
4. Construct spatial and temporally matched datasets for machine-learning experiments.
5. Evaluate model generalisation across held-out physical monitoring locations.
6. Investigate temporal prediction performance using 2024 training observations and 2025 evaluation observations.
7. Compare performance between monitoring sites represented in both years and sites newly represented in 2025.
8. Evaluate model performance across different PM2.5 concentration levels.
9. Investigate prediction bias, underprediction and errors associated with elevated PM2.5 concentrations.
10. Explore supplementary environmental-data matching without conflating exploratory data integration with demonstrated predictive improvement.
11. Develop an interactive application to support dataset exploration and model-result inspection.

## 3. Data Sources and Dataset Preparation

### 3.1 EPA data source

| Item | Description |
|---|---|
| Provider | U.S. Environmental Protection Agency |
| Database | Air Quality System (AQS) |
| Parameter code | `88101` |
| Measurement | Fine particulate matter (PM2.5) |
| Study period | 2024 and 2025 |
| Frequency | Hourly observations |
| Official source | [EPA Air Quality System](https://www.epa.gov/aqs) |

### 3.2 Original and converted datasets

The original source files are:

- `data/raw/hourly_88101_2024.csv`
- `data/raw/hourly_88101_2025.csv`

The original CSV datasets were converted into partitioned Parquet datasets to support efficient analytical processing.

| Year | Original records | Parquet files | Verified Parquet records |
|---|---:|---:|---:|
| 2024 | 8,139,551 | 33 | 8,139,551 |
| 2025 | 8,367,660 | 34 | 8,367,660 |
| **Total** | **16,507,211** | **67** | **16,507,211** |

The original source files should be preserved unchanged. All filtering and transformations are applied to derived datasets.

### 3.3 Measurement-method filtering

The research applies a documented, project-specific measurement-method filtering decision that excludes method codes `236` and `238`. This is a comparability decision for this study; it is not a claim that the EPA universally classifies all records using these methods as invalid.

| Year | Original records | Method-filtered records | Removed |
|---|---:|---:|---:|
| 2024 | 8,139,551 | 8,025,705 | 113,846 |
| 2025 | 8,367,660 | 8,288,413 | 79,247 |
| **Total** | **16,507,211** | **16,314,118** | **193,093** |

Method-filtered datasets:

- `data/processed/method_filtered/pm25_2024_method_filtered.parquet`
- `data/processed/method_filtered/pm25_2025_method_filtered.parquet`

Method filtering does not imply that all retained observations are free from uncertainty or measurement error.

### 3.4 Temporal matching and primary eligibility

The temporal experiment constructs exact one-hour target/lag pairs within the same monitoring series. The series key comprises State Code, County Code, Site Number and POC. Physical-site identity for shared/new-site classification and spatial splitting uses State Code, County Code and Site Number.

A primary eligible pair requires a valid exact one-hour relationship, matching non-null target and lag measurement-method codes, and non-negative target and lag PM2.5 measurements.

| Dataset | Exact one-hour pairs | Negative pairs excluded | Primary eligible pairs |
|---|---:|---:|---:|
| 2024 | 7,990,485 | 339,496 | 7,650,989 |
| 2025 | 8,254,306 | 315,360 | 7,938,946 |

The 2025 primary temporal population is divided by physical-site overlap with the 2024 training population:

| 2025 evaluation group | Eligible observations | Physical sites |
|---|---:|---:|
| Shared sites | 7,627,383 | 889 |
| New sites | 311,563 | 55 |
| **Total** | **7,938,946** | **944** |

**Shared sites** occur in both the 2024 training population and the 2025 evaluation population. **New sites** occur in the 2025 evaluation population but not in the 2024 training population.

### 3.5 Strict UTC temporal-transfer dataset

The primary temporal-transfer experiment applies a strict UTC boundary at:

`2025-01-01 06:00:00 UTC`

| Item | Observations |
|---|---:|
| Original eligible 2024 training pairs | 7,650,989 |
| Pairs excluded at or after the UTC cutoff | 528 |
| **Final strict UTC 2024 training pairs** | **7,650,461** |

The 2025 evaluation observations are at or after the same UTC cutoff. The evaluation populations are grouped by local calendar year; therefore, some timestamps expressed in GMT/UTC extend into 1 January 2026. The strict UTC rule concerns the temporal boundary, not a claim that all evaluation timestamps fall within UTC calendar year 2025.

The experiment is an offline rolling one-hour-ahead evaluation: the previous eligible observed hourly PM2.5 value is used for each prediction. It is not a one-shot forecast of the entire year. EPA publication/availability latency was not established, and the 2025 data were inspected during project development; therefore, the evaluation should not be described as an untouched prospective deployment test.

### 3.6 Request Exclusion qualifier sensitivity dataset

A separate sensitivity dataset excludes an eligible matched pair if either its target or lag observation contains one of the 20 active Request Exclusion qualifier codes used by the project.

| Dataset | Primary observations | Sensitivity observations | Additional pairs excluded |
|---|---:|---:|---:|
| 2024 training | 7,650,989 | 7,638,887 | 12,102 |
| 2025 shared sites | 7,627,383 | 7,625,297 | 2,086 |
| 2025 new sites | 311,563 | 311,055 | 508 |
| **Total** | **15,589,935** | **15,575,239** | **14,696** |

The sensitivity datasets were constructed and their row-count and qualifier checks were verified. A strict UTC Request Exclusion sensitivity model evaluation is not recorded as completed. Dataset construction must not be presented as completed model evaluation.

### 3.7 Qualifier audit

The qualifier frequency/classification summary contains **31,179,870 target/lag qualifier-field occurrences**:

| Classification | Field occurrences |
|---|---:|
| Blank / no qualifier | 28,580,433 |
| Informational Only | 858,318 |
| Quality Assurance (QA) | 1,712,637 |
| Request Exclusion | 28,482 |
| **Total** | **31,179,870** |

These are qualifier-field occurrences across target and lag fields, not unique observations or matched pairs. The separate qualifier review queue contains classification-label inconsistencies for some values. The policy documents this limitation. In the primary temporal population, qualified observations are retained when they satisfy the other eligibility rules; Request Exclusion codes are examined separately in the sensitivity dataset. Informational and QA qualifiers are not automatically treated as invalid.

## 4. Research Methodology and Models

### 4.1 Data processing and quality auditing

The processing and audit workflow includes:

- Chunk-based CSV reading and CSV-to-Parquet conversion.
- Row-count and schema verification.
- Timestamp and measurement validation.
- Monitoring-series and physical-site identification.
- Measurement-method investigation and filtering.
- Qualifier frequency and classification audits.
- Negative and extreme measurement investigations.
- Monitoring-site coverage analysis.
- Exact one-hour pair construction and eligibility verification.
- Temporal and spatial population reconciliation.

Negative PM2.5 values are not silently replaced with zero. The modelling populations apply documented eligibility rules, and exclusions are reported as preprocessing decisions.

### 4.2 Temporal prediction experiment

The temporal experiment trains on 2024 observations and evaluates on the strict UTC 2025 shared-site and new-site populations. The temporal feature set is:

| Feature | Description |
|---|---|
| `lag_pm25` | Previous eligible hourly PM2.5 measurement |
| `hour` | Hour of observation |
| `day_of_week` | Day of the week |
| `month` | Calendar month |
| `latitude` | Monitoring-site latitude |
| `longitude` | Monitoring-site longitude |

Three approaches are evaluated:

1. **Persistence baseline:** predicts the current value using the previous eligible hourly PM2.5 measurement (`prediction = lag_pm25`).
2. **Ridge Regression:** a regularised linear regression model using the temporal feature set and the documented preprocessing.
3. **HistGradientBoostingRegressor (HGB):** a nonlinear tree-based regression model.

The temporal Ridge model was fitted using the full available strict UTC 2024 training population. The temporal HGB model used a 300,000-row training sample with seed 42. These are different training-population sizes, and the Ridge and HGB pipelines also use different preprocessing representations; the comparison therefore evaluates the implemented model systems rather than isolating algorithm choice under identical training conditions. The recorded HGB configuration includes a learning rate of 0.08, a maximum of 100 iterations, 31 maximum leaf nodes, L2 regularisation of 1 and early stopping. The exact fitted iteration count and detailed early-stopping validation settings should be taken from the retained fitted-model record or execution log before making more specific claims.

All three approaches were evaluated against the full eligible 2025 evaluation populations in batches.

### 4.3 Strict UTC temporal results

**2025 shared physical monitoring sites**

| Model | MAE (µg/m³) | RMSE (µg/m³) | R² |
|---|---:|---:|---:|
| Persistence | **1.6282** | 4.3262 | 0.7378 |
| Ridge | 1.7058 | **4.1852** | **0.7546** |
| HGB | 1.7176 | 5.5656 | 0.5661 |

Persistence achieved the lowest MAE. Ridge achieved the lowest RMSE and highest R². HGB did not outperform persistence on any of these three aggregate metrics.

**2025 new physical monitoring sites**

| Model | MAE (µg/m³) | RMSE (µg/m³) | R² |
|---|---:|---:|---:|
| Persistence | **1.1366** | **2.6493** | **0.8483** |
| Ridge | 1.3011 | 2.6581 | 0.8473 |
| HGB | 1.2652 | 3.1303 | 0.7882 |

Persistence achieved the strongest aggregate results across all three metrics for the new-site group. The result should be interpreted in the context of this evaluation population and its concentration distribution; it does not establish that new sites are generally easier to predict.

### 4.4 Shared-site concentration-band analysis

The following analysis reports MAE by target PM2.5 concentration band for the shared-site evaluation population.

| Target PM2.5 band (µg/m³) | Observations | Persistence MAE | Ridge MAE | HGB MAE |
|---|---:|---:|---:|---:|
| Below 5 | 3,001,607 | 0.9703 | 1.2270 | 1.1029 |
| 5–15 | 3,957,303 | 1.6108 | 1.4588 | 1.4754 |
| 15–35 | 601,960 | 3.6419 | 4.0760 | 3.8908 |
| 35–100 | 61,717 | 10.4396 | 12.6647 | 16.3352 |
| 100–500 | 4,638 | 54.7523 | 59.0720 | 107.2830 |
| 500+ | 158 | 262.9715 | 289.9187 | 658.2451 |

Errors increase substantially at higher target concentrations. The highest concentration band contains only 158 observations, so its metrics should be interpreted cautiously. The results indicate that aggregate performance is not representative of performance in rare, high-concentration conditions.

### 4.5 Spatial prediction experiment

The spatial experiment evaluates predictions at physical monitoring sites excluded from model training. It uses the method-filtered 2024 data and a random grouped physical-site split with seed `42`.

| Item | Result |
|---|---:|
| Source physical sites | 924 |
| Training sites | 739 |
| Held-out test sites | 185 |
| Training observations | 6,284,118 |
| Held-out test observations | 1,530,264 |
| Total modelling observations | 7,814,382 |

The spatial modelling population contains 211,323 fewer records than the 8,025,705 method-filtered 2024 records, matching the audited negative-measurement count.

Spatial predictors are:

- Hour.
- Day of week.
- Month.
- Latitude.
- Longitude.

The spatial experiment does not use the lagged PM2.5 feature or a site identifier. It evaluates a training-set-mean baseline, Ridge Regression and HGB.

| Model | MAE (µg/m³) | RMSE (µg/m³) | R² |
|---|---:|---:|---:|
| Training-mean baseline | 4.0841 | 6.8240 | -0.0005 |
| Ridge | 3.9769 | 6.7462 | 0.0222 |
| HGB | **3.7585** | **6.4806** | **0.0977** |

HGB reduced MAE by approximately 7.97% relative to the training-mean baseline. However, the R² value remains low, indicating limited explained variance. The result is evidence of modest performance improvement within this particular random held-out-site split, not proof of broad geographic transferability.

Ridge was fitted using the full spatial training population, whereas HGB used a 300,000-observation training sample. The comparison is therefore not a controlled comparison at identical training sample sizes.

#### Held-out-site performance summaries

All 185 held-out physical sites have 1,530,264 evaluated predictions per model.

| Site-level metric | HGB | Ridge | Training-mean baseline |
|---|---:|---:|---:|
| Mean site MAE | 3.7704 | 3.9798 | 4.0886 |
| Median site MAE | **3.5931** | 3.7379 | 3.8923 |
| Median site RMSE | **5.3233** | 5.4019 | 5.4541 |
| Median site R² | **0.0338** | -0.0189 | -0.0486 |

HGB has the strongest median site-level error summaries in this split, but its median site-level R² is still close to zero. A single random split does not establish robustness to alternative site allocations.

#### Cross-region proximity audit

A separate geographic audit mapped 923 of the 924 source physical sites to ten EPA regions; one site was unmapped. The median distance from a site to its nearest site in a different EPA region was 262.944 km.

| Maximum nearest cross-region distance | Sites within threshold |
|---|---:|
| 10 km | 2.71% |
| 25 km | 4.98% |
| 50 km | 8.13% |
| 100 km | 18.31% |

At the 100 km threshold, 169 sites (18.31%) were within the threshold and 754 (81.69%) were farther away. The reported regional contrast was 85.29% for NY/Caribbean and 1.19% for Pacific/Southwest.

This is a nearest cross-region proximity analysis, not a spatial-autocorrelation test and not proof of statistical independence between training and test sites.

### 4.6 Supplementary environmental-data investigation

NASA POWER and ERA5 were investigated as supplementary gridded environmental-data sources. Their values are not direct measurements from the EPA monitoring instruments. Neither source was included in the principal temporal or spatial model feature matrices reported above; no predictive improvement from these sources has been demonstrated.

**NASA POWER pilot**

An hourly pilot matched five variables (`T2M`, `RH2M`, `WS10M`, `WD10M`, and `PRECTOTCORR`) to ten selected EPA pilot sites using site identifiers and UTC timestamps.

| Year | EPA records inspected | Matched | Unmatched | Match rate |
|---|---:|---:|---:|---:|
| 2024 | 81,447 | 81,379 | 68 | 99.9165% |
| 2025 | 89,004 | 88,940 | 64 | 99.9281% |
| **Total** | **170,451** | **170,319** | **132** | **99.9226%** |

The 132 unmatched records were attributed to local-calendar-year versus UTC-year boundary differences in the inspected pilot. This match rate applies to the selected ten-site pilot only and should not be generalised to the complete EPA network.

**ERA5 site-to-grid mapping**

The ERA5 mapping audit covered 979 combined EPA physical sites and identified 736 distinct ERA5 grid cells.

| Mapping measure | Result |
|---|---:|
| Physical sites | 979 |
| Distinct ERA5 grid cells | 736 |
| Mean site-to-grid distance | 9.330 km |
| Median site-to-grid distance | 9.555 km |
| Maximum site-to-grid distance | 17.303 km |

This is a site-to-grid mapping result. A verified ERA5 hourly data download and integration into the modelling dataset are not established. Future meteorology-enhanced modelling would require a controlled comparison using identical complete-case observations, UTC partitions and evaluation timestamps.

## 5. Interactive Streamlit Application

The application is organised into three pages:

- **Project Overview:** introduces the research project and its scope.
- **Data Explorer:** supports exploration of processed EPA observations, data coverage and relevant temporal/geographic information.
- **Model Analysis:** presents the implemented temporal model analyses and associated performance investigations. Spatial modelling results and their evaluation are documented separately in the research reports and dissertation.

The application does not include a separate Research Findings page. The consolidated research findings are presented in the dissertation, while the Model Analysis interface provides access to the implemented temporal model analyses.

The application is intended for research exploration and result inspection. It should not be interpreted as a validated real-time air-quality warning or operational forecasting service.

## 6. Repository Structure

The project is organised into data, application, source-code, script, report, documentation and test areas. The exact contents may evolve as research verification and software development continue.

```text
EPA-Air-Quality-Research/
├── app.py
├── pages/
│   ├── 2_Data_Explorer.py
│   └── 3_Model_Analysis.py
├── src/
│   ├── data/
│   └── utils/
├── scripts/
├── data/
│   ├── raw/
│   └── processed/
├── reports/
├── docs/
│   └── data_quality_policy.md
├── tests/
├── outputs/
├── requirements.txt
└── README.md
```

This is a logical overview, not a guarantee that every listed path or file is present in every distributed copy. Refer to the repository inventory for the current file-level structure.

## 7. Reproducibility and Data Access

The research uses large original EPA CSV files and derived Parquet datasets. The complete raw and intermediate data footprint is too large to assume that every file can be stored directly in a standard GitHub repository.

Before reproducing an experiment:

1. Obtain the required original EPA source files from the official EPA AQS source or the project’s documented data distribution location.
2. Confirm that filenames, source years, parameter code and row counts match the dataset description in this README.
3. Preserve original source files unchanged.
4. Use the documented preprocessing policy and scripts to identify the relevant derived dataset version.
5. Check the relevant audit reports and experiment outputs before interpreting model results.
6. Confirm the executed script configuration, random seeds, sample manifests and software environment for the specific experiment.

Large source datasets may be distributed separately from the code repository. If so, the repository should provide a data manifest describing each required file, its source, size, expected row count and checksum where available. Do not assume that a dataset is included merely because its path appears in a script or directory listing.

The `docs/data_quality_policy.md` document is the authoritative project description of measurement-method filtering, temporal eligibility, qualifier treatment and the documented data-quality decisions. Experiment-specific reports and retained run outputs should be consulted for model configurations and detailed results.

## 8. Research Limitations and Interpretation

The findings must be interpreted within the following limitations:

- **Temporal evaluation:** The 2025 dataset was inspected during development and is not an untouched prospective holdout. EPA data publication latency was not established. The evaluation is an offline rolling one-hour-ahead experiment using observed previous-hour measurements.
- **Spatial evaluation:** The reported experiment uses one random physical-site split. Repeated site splits, geographically blocked validation and an inverse-distance-weighted comparator are not established as completed.
- **Model training populations:** Ridge and HGB do not use identical training sample sizes in the reported spatial experiment. The temporal Ridge model uses the full training population while temporal HGB uses a 300,000-row sample with seed 42.
- **Explained variance:** Spatial R² is low (0.0977 for HGB), so the spatial model explains only a limited proportion of variation in the held-out observations.
- **Elevated concentrations:** Errors increase substantially in the higher concentration bands. The 500+ µg/m³ shared-site band contains only 158 observations.
- **Qualifier audit:** The qualifier frequency/classification summary and separate review queue have documented classification-label inconsistencies for some values.
- **Environmental data:** NASA POWER matching is a ten-site pilot. ERA5 work establishes site-to-grid mapping, not verified hourly integration. Neither source has demonstrated predictive benefit in the principal models.
- **Supplementary regional experiment:** A ten-fold Leave-One-EPA-Region-Out (LOERO) modelling experiment was conducted using 2024 observations across ten EPA regions. Retained fold-level and pooled reports contain metrics for the training-mean baseline, Ridge Regression and HistGradientBoosting. Structural validation passed: 7,805,654 observations across 923 physical sites and ten regions were checked; the manifest reconciled with all 923 sites; and all ten folds had zero physical-site overlap between training and held-out regions. However, the thirty regional prediction Parquet files have not yet been independently reconciled against the reported evaluation populations and metrics. The experiment is supplementary research evidence and is not part of the principal dissertation evaluation.
- **Extreme-error follow-up:** The dedicated 8,631-observation extreme-error subset investigation remains deferred.
- **Sensitivity modelling:** Request Exclusion sensitivity datasets were constructed and checked, but strict UTC Request Exclusion sensitivity model evaluation is not recorded as completed.

These limitations are part of the research findings and should not be removed when presenting the project.

## 9. Current Research Status

| Research component | Status |
|---|---|
| Original EPA CSV-to-Parquet conversion and row-count verification | Completed |
| Measurement-method filtering and reconciliation | Completed |
| Negative measurement and qualifier audits | Completed, with documented qualifier-review limitation |
| Primary method-consistent temporal dataset construction | Completed |
| Strict UTC 2024 temporal training dataset construction | Completed |
| Strict UTC 2025 primary temporal-transfer modelling | Completed |
| Shared/new-site temporal evaluation | Completed |
| Concentration-band temporal error analysis | Completed |
| Spatial random held-out-site experiment | Completed for one site split |
| Corrected 185-site per-site summaries | Completed for the reported split |
| Cross-region nearest-site proximity audit | Completed |
| Request Exclusion sensitivity dataset construction | Completed and verified |
| Strict UTC Request Exclusion sensitivity model evaluation | Not recorded as completed |
| NASA POWER ten-site pilot matching | Completed as supplementary exploratory work |
| ERA5 site-to-grid mapping | Completed; hourly ERA5 integration not verified |
| Spatial-block validation, repeated site splits and IDW comparator | Not established as completed |
| Supplementary ten-fold LOERO modelling and retained fold/pooled metrics | Completed; structural validation passed |
| Independent reconciliation of 30 regional prediction Parquet files against reported evaluation populations and metrics | Not completed/verified |
| 8,631-observation extreme-error subset investigation | Deferred |

## 10. Key Documentation and Research References

- **Data quality policy:** `docs/data_quality_policy.md`
- **EPA Air Quality System:** https://www.epa.gov/aqs
- **EPA PM2.5 Data Advisory:** https://aqs.epa.gov/aqsweb/airdata/Data_Advisory_PM25_88101_Pregen_Files.pdf
- **EPA Quick Reference: T640 Data:** https://www.epa.gov/system/files/documents/2024-05/quick-reference_t640-data_final_05-13-2024.pdf
- **EPA AQS Methods Criteria:** https://aqs.epa.gov/aqsweb/documents/codetables/methods_criteria.html

For detailed experimental procedures, audit evidence and full results, consult the relevant scripts and retained reports in the repository. The dissertation provides the consolidated academic discussion and critical interpretation.

---

**Research note:** This README summarises the implemented research and verified findings, including the supplementary LOERO experiment status documented in the 20 December 2026 documentation update. It distinguishes the completed principal experiments, supplementary modelling evidence, deferred investigations and outputs that have not yet been independently reconciled. The LOERO results are not part of the principal dissertation evaluation.