
# EPA PM2.5 Air Quality Research and Prediction Application

## Evaluating the Robustness of PM2.5 Prediction Across Time and Monitoring Locations Using U.S. EPA Regulatory Data

## 1. Project Overview

This project investigates the robustness of machine learning-based PM2.5 prediction across time and monitoring locations using historical air quality observations obtained from the United States Environmental Protection Agency (US EPA) Air Quality System (AQS).

The research uses hourly PM2.5 observations from 2024 and 2025 to evaluate how machine learning models perform under different temporal and spatial evaluation conditions.

The project includes:

- Large-scale data processing
- Data quality auditing
- Exploratory data analysis
- Spatial and temporal dataset construction
- Machine learning experiments
- Prediction error analysis
- An interactive Streamlit application

The developed application provides an interface for exploring processed EPA datasets, examining model performance and investigating prediction errors.

### Research Title

**Evaluating the Robustness of PM2.5 Prediction Across Time and Monitoring Locations Using U.S. EPA Regulatory Data**

## 2. Research Objectives

The main objectives of this research are:

- Process and analyse large-scale hourly EPA PM2.5 datasets.
- Investigate the quality, coverage and characteristics of regulatory air quality observations.
- Construct spatial and temporal datasets for machine learning experiments.
- Evaluate model generalisation across monitoring locations.
- Investigate temporal prediction performance using 2024 training data and 2025 evaluation data.
- Compare prediction performance between shared and new monitoring sites.
- Examine prediction errors across different PM2.5 concentration levels.
- Investigate model bias and underprediction of elevated PM2.5 concentrations.
- Develop an interactive application to present research findings and support dataset exploration.

## 3. Dataset Description

### 3.1 Data Source

The research uses hourly PM2.5 measurements obtained from the United States Environmental Protection Agency Air Quality System.

| Item | Description |
|---|---|
| Data source | US EPA Air Quality System (AQS) |
| Parameter code | 88101 |
| Measurement | PM2.5 – Fine Particulate Matter |
| Study period | 2024 and 2025 |

Official data source: https://www.epa.gov/aqs

### 3.2 Dataset Files

| Dataset | File |
|---|---|
| 2024 raw dataset | `hourly_88101_2024.csv` |
| 2025 raw dataset | `hourly_88101_2025.csv` |
| 2024 method-filtered dataset | `pm25_2024_method_filtered.parquet` |
| 2025 method-filtered dataset | `pm25_2025_method_filtered.parquet` |

The original EPA datasets are large CSV files. Chunk-based processing and Parquet conversion were used to support efficient processing and analytical queries.

### 3.3 Processed Datasets

The project contains several processed dataset groups:

- Method-filtered datasets
- Converted Parquet datasets for 2024 and 2025
- Spatial training and testing datasets
- Spatial sensitivity datasets
- Temporal training datasets
- Shared monitoring-site evaluation datasets
- New monitoring-site evaluation datasets

The raw and processed datasets are not necessarily included in the public repository because of their large storage requirements. Users must obtain the source data and reproduce the required preprocessing steps when necessary.

## 4. Research Methodology

### 4.1 Data Processing and Quality Auditing

The data processing workflow includes:

- Chunk-based CSV reading
- Conversion of CSV files into Parquet format
- Data structure and schema verification
- Timestamp and measurement validation
- Monitoring-site identification
- Method-code auditing and filtering
- Qualifier analysis
- Negative and extreme measurement investigations
- Data coverage and completeness analysis
- Temporal and spatial dataset eligibility verification

The physical monitoring-site identity is established using the combined state, county and site identifiers rather than relying on the site number alone.

### 4.2 Spatial Prediction Experiments

Spatial experiments investigate model performance across different monitoring locations.

The 2024 dataset is divided into training and testing populations using a physical-site-level 80:20 split.

The split uses a fixed random seed of 42.

Monitoring sites assigned to the training population are excluded from the spatial testing population.

This experiment evaluates generalisation to held-out monitoring sites within the study dataset. It does not represent a geographically blocked regional generalisation experiment.

### 4.3 Temporal Prediction Experiments

Temporal experiments use 2024 observations for model training and 2025 observations for evaluation.

The 2025 evaluation population is divided into two groups:

**Shared Monitoring Sites**

Physical monitoring sites represented in both 2024 and 2025.

**New Monitoring Sites**

Physical monitoring sites represented in 2025 but absent from the 2024 training population.

Physical site identification uses the combined state, county and site identifiers.

### 4.4 Machine Learning Models

The project contains two distinct modelling experiments, and their baselines and predictors must not be conflated.

**Temporal one-hour-ahead experiment**

- Models: Ridge Regression and HistGradientBoostingRegressor (HGB).
- Persistence benchmark: predicts the target-hour PM2.5 value using the observed PM2.5 measurement from exactly one hour earlier in the same monitoring series.
- Predictors used by the machine-learning models: `lag_pm25`, `hour`, `day_of_week`, `month`, `latitude`, and `longitude`.
- The strict-UTC 2024 Ridge model was fitted using the full 7,650,461-row training population.
- HGB was fitted using a reproducible 300,000-row sample with random seed 42.

Ridge and HGB therefore did not use identical training sample sizes. Their comparison evaluates the implemented model pipelines and should not be described as a controlled comparison in which algorithm choice alone explains the difference.

**Spatial held-out-site experiment**

- Models: Ridge Regression and HGB.
- Baseline: the training-set mean.
- Predictors: `hour`, `day_of_week`, `month`, `latitude`, and `longitude`.
- Site identifiers and POC are not model predictors; site-specific lag PM2.5 is not used.

The spatial experiment is contemporaneous prediction at held-out physical monitoring sites, not one-hour-ahead forecasting.

### 4.5 Model Evaluation

Model performance is evaluated using:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- Coefficient of Determination (R²)
- Prediction bias
- Underprediction analysis
- Concentration-band error analysis
- Monitoring-site-level performance analysis

The research also investigates elevated concentration observations and extreme prediction errors to understand the limitations of the evaluated models.

## 5. Application Features

The project provides an interactive web application developed using Streamlit.

The Streamlit application is organised into three main pages:

1. **Project Overview** — the main application page, presenting dataset summaries and the currently loaded temporal model evaluation outputs.
2. **Data Explorer** — interactive exploration of the method-filtered 2024 and 2025 EPA datasets.
3. **Model Analysis** — detailed analysis of the temporal 2025 evaluation outputs.

The Model Analysis page is a temporal-analysis interface. It should not be interpreted as a presentation of the separate spatial held-out-site experiment. Spatial results are documented in the research reports and dissertation; the current page reads temporal CSV outputs from `reports/temporal_analysis/`.

### 5.1 Main Dashboard

The main dashboard presents an overview of the research.

It provides:

- Research dataset statistics
- Monitoring-site information
- Temporal model performance
- Model comparison results
- Important research findings
- Summary information about the prediction experiments

![EPA PM2.5 Research Dashboard](docs/images/dashboard.png)

*Figure 1. Main dashboard displaying research information and dataset statistics.*

### 5.2 Data Explorer

The Data Explorer allows users to explore the processed EPA PM2.5 datasets.

![EPA PM2.5 Data Explorer](docs/images/data_explorer.png)

*Figure 2. Data Explorer with year selection, dataset information and observation filters.*

![Daily PM2.5 concentration trend](docs/images/daily_pm25_trend.png)

*Figure 3. Daily average PM2.5 concentration trend for the selected dataset and filters.*

Its features include:

- Selection of the dataset year
- Date-range filtering
- Physical monitoring-site selection
- PM2.5 measurement-range filtering
- Dataset summary statistics
- Daily PM2.5 concentration trends
- Hourly PM2.5 concentration trends
- Paginated observation records
- Download of displayed observation records

### 5.3 Model Analysis

The Model Analysis page presents the temporal experiment only. It analyses the 2025 shared-site and new-site evaluation populations using the temporal result files. It does not currently provide a spatial held-out-site model analysis page.

![Temporal model performance](docs/images/temporal_model_performance.png)

*Figure 4. MAE and RMSE comparison for shared and new monitoring-site populations.*

![Temporal model R-squared performance](docs/images/temporal_r2_performance.png)

*Figure 5. Coefficient of determination (R²) comparison across the evaluated models.*

![Prediction underprediction analysis](docs/images/underprediction_analysis.png)

*Figure 6. Underprediction rates across observed PM2.5 concentration bands.*

![Physical monitoring site performance](docs/images/site_performance.png)

*Figure 7. Distribution and summary of site-level model performance.*

The page contains five main sections:

1. Overall temporal model performance
2. Concentration-band error analysis
3. Prediction error and underprediction analysis
4. Physical monitoring-site performance
5. Download analysis results

The page uses generated temporal model evaluation and error-analysis CSV files. Its site-level summaries are derived from the temporal evaluation populations; they are not the 185-site spatial holdout results.

## 6. Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.11 | Main programming language |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical operations |
| DuckDB | Analytical queries on Parquet datasets |
| PyArrow | Parquet data processing |
| Scikit-learn | Machine learning and evaluation |
| Matplotlib | Data visualisation |
| Plotly | Interactive visualisation |
| Streamlit | Interactive web application |
| Pytest | Automated software testing |
| psutil | Process memory measurements during benchmarking |

## 7. Project Structure

The following structure represents the project organisation at the time of documentation.

```text
EPA_Air_Quality_Research/
│
├── app.py
├── README.md
├── requirements.txt
├── project_structure.txt
│
├── .vscode/
│   └── settings.json
│
├── artifacts/
│
├── data/
│   ├── raw/
│   │   ├── hourly_88101_2024.csv
│   │   └── hourly_88101_2025.csv
│   │
│   └── processed/
│       ├── method_filtered/
│       ├── parquet_2024/
│       ├── parquet_2025/
│       ├── spatial_dataset/
│       ├── spatial_sensitivity/
│       ├── spatial_split/
│       └── temporal_dataset/
│
├── docs/
│   ├── images/
│   │   ├── dashboard.png
│   │   ├── data_explorer.png
│   │   ├── daily_pm25_trend.png
│   │   ├── site_performance.png
│   │   ├── temporal_model_performance.png
│   │   ├── temporal_r2_performance.png
│   │   └── underprediction_analysis.png
│   │
│   └── data_quality_policy.md
│
├── notebooks/
│
├── pages/
│   ├── 2_Data_Explorer.py
│   └── 3_Model_Analysis.py
│
├── reports/
│   ├── data_quality_audit/
│   ├── dissertation_figures/
│   ├── software_testing/
│   ├── spatial_modeling/
│   └── temporal_analysis/
│
├── scripts/
│   ├── Data auditing and quality analysis scripts
│   ├── Data conversion and preprocessing scripts
│   ├── Spatial and temporal dataset construction scripts
│   ├── Spatial and temporal model training scripts
│   ├── Prediction error analysis scripts
│   ├── Dataset verification scripts
│   └── Dissertation figure generation scripts
│
├── src/
│   ├── __init__.py
│   ├── analysis/
│   │   └── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── data_loader.py
│   │   └── data_explorer.py
│   ├── utils/
│   │   ├── __init__.py
│   │   └── config.py
│   └── visualization/
│       └── __init__.py
│
└── tests/
    ├── test_data_explorer.py
    ├── test_data_integrity.py
    ├── test_data_loader.py
    ├── test_error_handling.py
    └── test_model_metrics.py
```

### 7.1 Important Directories

**data/**

Contains the original EPA datasets and the processed Parquet datasets used in the research experiments.

**scripts/**

Contains Python scripts for data processing, data quality auditing, dataset construction, model training, verification and research analysis.

**src/**

Contains reusable application modules, including data loading, data exploration and project configuration.

**pages/**

Contains the Streamlit application pages for Data Explorer and Model Analysis.

**reports/**

Stores research outputs, data quality audit results, model evaluation results, prediction error analysis, dissertation figures and software testing reports.

**tests/**

Contains automated test modules used to verify data processing, data integrity, model metrics, application functionality and error handling.

**docs/**

Contains supporting research documentation, data quality policies and application screenshots.

## 8. Installation and Environment Setup

### 8.1 Prerequisites

The following software is required:

- Python 3.11
- Anaconda or Miniconda
- Visual Studio Code (recommended)
- Git (optional)

### 8.2 Clone the Repository

If the project is available through GitHub:

```cmd
git clone <YOUR_GITHUB_REPOSITORY_URL>
```

Alternatively, download and extract the project source code.

### 8.3 Navigate to the Project Directory

```cmd
cd EPA_Air_Quality_Research
```

### 8.4 Create a Conda Environment

```cmd
conda create -n epa_research python=3.11 -y
```

### 8.5 Activate the Environment

```cmd
conda activate epa_research
```

### 8.6 Install Required Dependencies

```cmd
pip install -r requirements.txt
```

The project dependencies are maintained in `requirements.txt`.

## 9. Dataset Configuration

Before running the application, ensure that the required research datasets and analytical output files are available.

The application uses paths defined in:

```text
src/utils/config.py
```

The expected dataset groups include:

```text
data/processed/method_filtered/
data/processed/temporal_dataset/
data/processed/spatial_dataset/

reports/temporal_analysis/
reports/spatial_modeling/
reports/software_testing/
```

The raw EPA source files should be placed in:

```text
data/raw/
```

If the original datasets are unavailable, obtain the required EPA AQS data and execute the appropriate preprocessing and verification scripts.

The application also depends on generated analysis outputs stored under the reports directory.

## 10. Running the Application

Navigate to the project root directory.

Activate the Conda environment:

```cmd
conda activate epa_research
```

Run the Streamlit application:

```cmd
streamlit run app.py
```

Streamlit will display a local application URL in the terminal.

Open the displayed URL in a web browser.

The default local address is:

```text
http://localhost:8501
```

The application provides access to:

- Project Overview
- Data Explorer
- Model Analysis

## 11. Running Automated Tests

The project uses Pytest for automated software testing.

To execute all tests, run:

```cmd
python -m pytest tests -v
```

### 11.1 Automated Testing Results

The completed automated test suite contains 49 tests.

| Test Module | Tests Passed |
|---|---:|
| test_data_explorer.py | 16 |
| test_data_integrity.py | 5 |
| test_data_loader.py | 7 |
| test_error_handling.py | 14 |
| test_model_metrics.py | 7 |
| **Total** | **49** |

**Latest recorded result: 49 passed in 2.49 seconds.**

No test failures were reported in that execution.

### 11.2 Error-Handling Tests

The error-handling test suite checks:

- Missing Parquet files
- Empty datasets
- Invalid date ranges
- Invalid pagination values
- Invalid measurement values
- Physical monitoring-site filtering

All 14 error-handling tests passed.

### 11.3 Performance Testing

A separate performance benchmark was conducted using:

```text
scripts/performance_benchmark.py
```

The benchmark evaluates dataset statistics, monitoring-site statistics and Data Explorer query operations for the 2024 and 2025 datasets.

Recorded benchmark results:

| Metric | Result |
|---|---:|
| Total benchmark tests | 16 |
| Successful tests | 16 |
| Failed tests | 0 |
| Mean first-execution time | 0.1343 seconds |
| Median first-execution time | 0.09685 seconds |

The recorded results are available at:

```text
reports/software_testing/performance_benchmark_results.csv
```

Repeated executions benefit from Streamlit caching. Therefore, repeated execution timings represent cached function calls rather than independent uncached database query execution.

RSS measurements record the difference in process memory before and after execution. They do not represent peak memory consumption.

## 12. Research Outputs

The project generates several research outputs.

### 12.1 Data Quality Audit Outputs

Stored in:

```text
reports/data_quality_audit/
```

These include:

- Annual data quality summaries
- Method-code verification
- Qualifier analysis
- Negative measurement investigations
- Extreme measurement analysis
- Temporal eligibility verification
- Physical monitoring-site eligibility
- Hourly completeness and gap-duration analysis
- Dataset reconciliation reports

### 12.2 Spatial Modelling Outputs

Stored in:

```text
reports/spatial_modeling/
```

These include:

- Spatial model metrics
- Spatial prediction results
- Site-level performance metrics
- Concentration-range metrics
- High-concentration error analysis
- Spatial model configuration
- Spatial modelling summaries

### 12.3 Temporal Analysis Outputs

Stored in:

```text
reports/temporal_analysis/
```

These include:

- Temporal model metrics
- Shared-site and new-site evaluation results
- Concentration-band error metrics
- Site-level performance results
- Prediction error analysis
- Extreme error investigations
- Prediction reproduction checks
- Temporal modelling configuration and summaries

### 12.4 Dissertation Figures

Stored in:

```text
reports/dissertation_figures/
```

The figures support the presentation of:

- Temporal model performance
- Concentration-band errors
- Multi-site PM2.5 episodes
- Site-level MAE distributions
- Temporal dataset eligibility

### 12.5 Software Testing Reports

Stored in:

```text
reports/software_testing/
```

These include:

- `automated_test_results.txt`
- `performance_benchmark_results.csv`

## 13. Research Limitations

The research has several methodological and modelling limitations.

1. The models use temporal and geographical input features rather than meteorological, emissions or other environmental predictors.

2. The spatial experiment uses one random physical-site-level split (seed 42): 739 training sites and 185 held-out sites. It assesses performance at held-out monitoring sites but is not geographically blocked and does not establish independence from nearby training sites.

3. The new-site temporal evaluation combines temporal and spatial novelty because those sites were not represented in the 2024 training population.

4. Elevated PM2.5 concentrations are relatively uncommon compared with lower concentration observations.

5. The evaluated models demonstrate substantial underprediction at higher concentration levels.

6. The temporal evaluation represents prediction performance on subsequent-year observations using the selected features. It should not be interpreted as operational next-hour forecasting.

7. Model performance depends on the available data, input features, sampling strategy and experimental design.

The current verified spatial results show a modest HGB improvement over the training-set mean baseline (MAE 3.7585 versus 4.0841 µg/m³; approximately 7.97%), while HGB R² is 0.0977. This indicates limited explained variation and should not be presented as strong spatial predictive capability.

The strict-UTC temporal evaluation must be interpreted separately for shared and new physical sites. On shared sites, persistence achieved the lowest MAE (1.6282 µg/m³), while Ridge achieved the best RMSE (4.1852 µg/m³) and R² (0.7546). On new sites, persistence achieved the strongest aggregate MAE, RMSE and R². The new-site persistence result does not demonstrate transferable site-specific dynamics because the baseline uses the current site's observed previous-hour measurement.

These limitations should be considered when interpreting the research findings.

## 14. Reproducibility

The project includes data processing, auditing, dataset construction, model training and verification scripts.

The main research scripts are located in:

```text
scripts/
```

The project configuration and data-loading modules are located in:

```text
src/
```

The generated research outputs are stored in:

```text
reports/
```

The automated tests can be executed using Pytest to verify the covered data-processing and application behaviours. A successful test run does not establish external usability, operational forecasting readiness, or validation of every research script and output.

For reproducibility, the Python environment, dataset versions, configuration settings and experiment outputs should be retained and documented.

## 15. Academic Purpose

This project was developed as part of an MSc Computer Science research dissertation.

The research investigates the robustness and limitations of machine learning approaches for PM2.5 prediction using large-scale regulatory air quality observations obtained from the United States Environmental Protection Agency.

The developed application provides an interactive interface for examining the research datasets, model evaluation results and prediction error analysis.

## 16. References and Data Source

**Data provider:** United States Environmental Protection Agency (US EPA)

**Database:** Air Quality System (AQS)

**Parameter:** 88101 – PM2.5

**Official EPA website:** https://www.epa.gov/aqs

**Research institution:** Wrexham University

**Project:** EPA PM2.5 Air Quality Research and Prediction Application

---

*This README describes the project structure and implementation at the time of documentation. Dataset availability, software dependencies and generated outputs may vary between installations.*
