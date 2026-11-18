# Data Quality and Preprocessing Policy

## 1. Purpose

This document defines the data-quality, filtering, temporal matching, and sample eligibility rules for the dissertation:

**Evaluating the Robustness of PM2.5 Prediction Across Time and Monitoring Locations Using U.S. EPA Regulatory Data**

The study investigates how machine-learning prediction performance changes when models are evaluated on future time periods and monitoring locations that were not represented in training.

The analysis uses U.S. Environmental Protection Agency (EPA) Air Quality System (AQS) hourly PM2.5 measurements for 2024 and 2025. The target parameter is PM2.5, identified by parameter code `88101`.

Two separate experiments are planned:

1. **Temporal generalisation:** train using 2024 observations and evaluate one-hour-ahead predictions using 2025 observations.
2. **Spatial generalisation:** train using a subset of physical monitoring sites and evaluate on held-out sites using 2024 observations.

The experiments have different prediction targets and feature restrictions. Their results will be reported separately.

This policy records the current data preparation decisions, verified audit results, and outstanding checks required before modelling.

---

## 2. Source Data and Processed Files

### 2.1 Original data

The original EPA CSV files are retained unchanged.

| Dataset | Original file |
|---|---|
| 2024 | `data/raw/hourly_88101_2024.csv` |
| 2025 | `data/raw/hourly_88101_2025.csv` |

The CSV files are large, so Python and Parquet are used for data processing instead of spreadsheet software.

### 2.2 Original Parquet datasets

The CSV files were converted into partitioned Parquet files.

| Year | Parquet directory | Partitions | Verified original rows |
|---|---|---:|---:|
| 2024 | `data/processed/parquet_2024/` | 33 | 8,139,551 |
| 2025 | `data/processed/parquet_2025/` | 34 | 8,367,660 |

These partitions are retained as the pre-filtering datasets.

### 2.3 Method-filtered datasets

The current method-filtered files are:

- `data/processed/method_filtered/pm25_2024_method_filtered.parquet`
- `data/processed/method_filtered/pm25_2025_method_filtered.parquet`

The verified row counts are:

| Year | Original rows | Filtered rows | Removed rows |
|---|---:|---:|---:|
| 2024 | 8,139,551 | 8,025,705 | 113,846 |
| 2025 | 8,367,660 | 8,288,413 | 79,247 |

All subsequent quality audits must use these current method-filtered files unless a report explicitly identifies a different dataset version.

---

## 3. Measurement Method Filtering

### 3.1 Rationale

EPA's PM2.5 Data Advisory discusses the alignment of measurements from Teledyne T640 and T640X instruments. For the relevant data, method codes `236` and `238` represent original methods, while `636` and `638` represent aligned methods. Updated methods `736` and `738` are also present.

This study excludes method codes `236` and `238` according to the adopted method-filtering rationale. The intention is to avoid combining original-method records with aligned or corrected records when updated data are available.

Official references:

- EPA, *PM2.5 Data Advisory*: https://aqs.epa.gov/aqsweb/airdata/Data_Advisory_PM25_88101_Pregen_Files.pdf
- EPA, *Quick Reference: T640 Data*: https://www.epa.gov/system/files/documents/2024-05/quick-reference_t640-data_final_05-13-2024.pdf
- EPA, *Methods Criteria*: https://aqs.epa.gov/aqsweb/documents/codetables/methods_criteria.html

### 3.2 Rule

Exclude records whose method code is `236` or `238` from the method-filtered datasets.

Other method codes are retained at this stage. The presence of a different method code does not, by itself, establish that a measurement is invalid.

### 3.3 Verification

The filtering operation was independently checked by comparing original and filtered method-code distributions.

| Year | Method 236 removed | Method 238 removed | Total removed |
|---|---:|---:|---:|
| 2024 | 69,299 | 44,547 | 113,846 |
| 2025 | 54,268 | 24,979 | 79,247 |

The verification confirmed that:

- The filtered row counts reconcile with the original counts.
- Method codes `236` and `238` are absent from the filtered datasets.
- The counts of other method codes remain unchanged.
- The removal totals agree with the independent reconciliation.

Verification script:

`scripts/verify_method_filter_counts.py`

---

## 4. General Data-Quality Checks

### 4.1 Measurement parsing

PM2.5 measurements must be successfully parsed as numeric values. Records with unparseable measurements are not eligible for modelling.

The latest quality audit reported zero unparseable measurements in both method-filtered datasets.

### 4.2 Timestamps

Temporal matching uses the EPA GMT date and time fields. Invalid timestamps are excluded from temporal matching.

The latest temporal-pair audit reported:

| Check | 2024 | 2025 |
|---|---:|---:|
| Invalid GMT timestamps | 0 | 0 |
| Records with missing series-key fields | 0 | 0 |
| Duplicate series-timestamp groups | 0 | 0 |
| Excess duplicate rows | 0 | 0 |

These results support the use of the complete monitoring-series key for temporal pairing.

### 4.3 Monitoring-series identity

A monitoring series is identified using the combination of:

- State Code
- County Code
- Site Num
- POC

POC identifies a parameter occurrence code. Multiple POCs at one physical site must not automatically be treated as the same monitoring series.

Temporal matching must use the complete series key rather than only the physical site or date.

### 4.4 Missing observations

A record does not have an exact one-hour predecessor merely because the preceding row in the dataset is one row earlier.

The previous observation must:

1. Belong to the same monitoring series.
2. Have a valid timestamp.
3. Have a timestamp exactly one hour earlier.
4. Have a usable numeric PM2.5 measurement for the applicable modelling scenario.

Missing hours are not filled by carrying forward measurements or by assuming that the preceding row represents the previous hour.

---

## 5. Negative Measurements

### 5.1 Observed negative values

The latest quality audit identified negative PM2.5 measurements in both years.

| Year | Negative measurements in filtered records | Percentage of filtered records |
|---|---:|---:|
| 2024 | 211,323 | 2.63% |
| 2025 | 196,962 | 2.38% |

The datasets also contain zero measurements, which are tracked separately.

Negative measurements are not silently replaced with zero. Such replacement would alter the observed data and could affect model performance.

A negative reported measurement is not automatically assumed to be a data-entry mistake. The study treats the negative-value rule as an explicit modelling eligibility decision rather than claiming that EPA requires all negative values to be removed.

### 5.2 Primary temporal eligibility rule

For the primary temporal experiment, exclude a matched pair if either the target measurement or its previous-hour lag measurement is negative.

A pair is eligible under this rule only if:

- The target value is nonnegative.
- The previous-hour value is nonnegative.
- The pair has an exact one-hour time difference within the same monitoring series.

This rule is a research decision, not an EPA-mandated exclusion rule.

### 5.3 Pair overlap

A pair may contain a negative value at both the target time and the lag time. Therefore, the numbers of negative target and negative lag measurements must not be added directly to estimate excluded pairs.

The audit counts a pair once if either value is negative.

### 5.4 Sensitivity analysis

The original values are preserved in the source and processed audit datasets. The number of negative observations and excluded pairs is recorded.

An alternative negative-value treatment may be investigated if computationally feasible. Its rules must be documented before comparing the final 2025 results.

---

## 6. Qualifier Handling

### 6.1 General policy

EPA qualifier codes provide information about the status, quality, or circumstances of measurements.

A nonblank qualifier does not automatically mean that a measurement is invalid for every research purpose. The meaning of each qualifier must be considered before an exclusion decision is made.

The policy is to:

- Preserve original qualifier information.
- Record qualifier frequencies.
- Avoid removing all qualified measurements indiscriminately.
- Distinguish informational and quality-assurance qualifiers from codes used for particular regulatory purposes.
- Document code-specific exclusion rules and their justification.

Official reference:

EPA, *Qualifier Codes*: https://aqs.epa.gov/aqsweb/documents/codetables/qualifiers.html

### 6.2 Candidate Request Exclusion qualifiers

The current temporal quality audit checks the following candidate codes:

`RF, RG, RT, RM, RJ, RA, RH, RL, RP, RI, RR`

The applicability and definitions of these codes must be verified against official EPA documentation before the sensitivity analysis is considered final.

Request Exclusion qualifiers relate to regulatory consideration and should not automatically be interpreted as proof that a measurement is unusable for machine-learning research.

### 6.3 Primary treatment

For the primary analysis, retain qualified measurements unless another documented rule makes them ineligible.

Measurements carrying candidate Request Exclusion qualifiers remain eligible if they meet the other primary eligibility criteria.

### 6.4 Sensitivity treatment

For the sensitivity analysis, exclude a pair if either its target observation or its previous-hour observation carries a candidate Request Exclusion qualifier.

A pair flagged at both times is counted only once among the excluded pairs.

The sensitivity sample also requires both measurements to be nonnegative.

The final code list and its definitions must be verified against EPA documentation before the sensitivity results are interpreted as definitive.

---

## 7. Temporal Experiment: One-Hour-Ahead Prediction

### 7.1 Research purpose

The temporal experiment investigates whether a model trained on 2024 observations can predict PM2.5 measurements in 2025.

The target is the PM2.5 measurement at time \(t\). The primary lag predictor is the measurement from exactly one hour earlier, at time \(t-1\).

### 7.2 Pair construction

For each eligible target observation, identify the measurement at exactly one hour earlier using the same:

- State Code
- County Code
- Site Num
- POC

The previous-hour measurement must not be taken from another monitoring series.

The latest temporal-pair audit reported:

| Measure | 2024 | 2025 |
|---|---:|---:|
| Method-filtered records | 8,025,705 | 8,288,413 |
| Exact one-hour pairs | 7,990,489 | 8,254,309 |
| Records without an exact predecessor | 35,216 | 34,104 |
| Percentage with exact pairs | 99.56% | 99.59% |

These figures describe exact pairs before applying the final negative-measurement and qualifier rules.

### 7.3 Primary eligible temporal sample

The latest temporal quality audit produced the following results:

| Measure | 2024 | 2025 |
|---|---:|---:|
| Exact one-hour pairs | 7,990,489 | 8,254,309 |
| Pairs with a negative target or lag | 339,496 | 315,360 |
| Pairs with both values negative | 76,651 | 72,139 |
| **Primary eligible pairs** | **7,650,993** | **7,938,949** |

Primary eligibility is calculated as:

**Primary eligible pairs = exact one-hour pairs − pairs with a negative target or lag.**

Each pair containing at least one negative measurement is excluded once.

These counts represent eligibility under the temporal negative-value rule. Further model-specific feature requirements may reduce the final modelling sample.

### 7.4 Sensitivity sample

The latest audit produced the following sensitivity counts:

| Measure | 2024 | 2025 |
|---|---:|---:|
| Candidate Request Exclusion flagged pairs before negative filtering | 12,127 | 2,599 |
| Additional qualifier exclusions among primary-eligible pairs | 12,102 | 2,594 |
| **Sensitivity eligible pairs** | **7,638,891** | **7,936,355** |

The sensitivity sample excludes primary-eligible pairs with a candidate Request Exclusion qualifier at either time.

The difference between total flagged pairs and additional sensitivity exclusions arises because some flagged pairs already contain a negative value and have already been excluded from the primary sample.

These sensitivity counts are provisional until the candidate qualifier list has been verified against the official EPA documentation.

### 7.5 Training and testing

The temporal experiment uses chronological separation:

- **Training period:** 2024
- **Final test period:** 2025

The 2025 observations must not be used for feature selection, hyperparameter tuning, fitting preprocessing transformations, choosing thresholds, or making other modelling decisions.

Learned preprocessing and model fitting must use training data only.

The 2025 data are reserved for the final temporal evaluation.

### 7.6 Persistence baseline

A persistence baseline predicts that the PM2.5 value at time \(t\) equals the observed value at time \(t-1\).

The persistence baseline and machine-learning models must be evaluated on the same eligible 2025 timestamps. Otherwise, differences in reported performance could reflect different test samples rather than model quality.

### 7.7 Predictors

Predictors must be available at the intended prediction time.

The previous-hour PM2.5 measurement is the primary lag feature. Additional temporal or meteorological predictors may be included only when their timestamp alignment and availability at prediction time have been verified.

Future observations and information derived from the target measurement must not be used as predictors.

---

## 8. Spatial Experiment: Held-Out Monitoring Sites

### 8.1 Research purpose

The spatial experiment evaluates whether a model trained using some physical monitoring sites can generalise to different sites.

The experiment uses 2024 observations and predicts the contemporaneous PM2.5 measurement. It is separate from the one-hour-ahead temporal experiment.

### 8.2 Physical-site identity

A physical monitoring site is identified using:

- State Code
- County Code
- Site Num

POC is not included in the physical-site identity because multiple POCs may belong to the same physical site.

### 8.3 Grouped split

The planned spatial split allocates approximately 80% of physical sites to training and 20% to testing.

All records belonging to a held-out physical site must remain in the test set, including records from every POC at that site.

No observations from a held-out physical site may appear in the training set. Random row-level splitting is not permitted for the primary spatial experiment.

The split must be created at the physical-site level, with the random seed and site allocation recorded for reproducibility.

### 8.4 Permitted predictors

The primary spatial experiment is restricted to:

- Hour of day
- Day of week
- Month
- Verified latitude
- Verified longitude

State, county, site, and POC identifiers must not be used as predictive features.

Site-specific lag measurements are not permitted in this experiment because the objective is to assess generalisation to monitoring sites not represented during training.

Latitude and longitude must be checked for validity before use. Site identifiers and coordinate values must be kept separate from the permitted feature list.

### 8.5 Spatial interpretation

A random site-level split can place geographically nearby sites in both training and test sets. Therefore, the experiment assesses performance on held-out monitoring sites but does not necessarily demonstrate generalisation to geographically distant regions.

If resources permit, a spatial-block sensitivity analysis should be conducted to investigate whether performance changes when the training and test sites are geographically separated.

### 8.6 Outstanding spatial checks

The physical-site counts, coordinate completeness, site allocation, and final split verification have not yet been documented in the current audit results.

These checks must be completed before the spatial modelling dataset is finalised.

---

## 9. Prevention of Data Leakage

The following safeguards apply to both experiments:

1. Split the data according to the experiment's design before fitting learned preprocessing operations.
2. Fit imputation, scaling, feature selection, and other learned transformations using training data only.
3. Apply fitted transformations to validation and test data without refitting them.
4. Tune hyperparameters using training data and an appropriate validation procedure.
5. Keep the 2025 temporal test set untouched until the final evaluation.
6. Prevent observations from held-out physical sites from entering the spatial training set.
7. Construct temporal lags using the complete monitoring-series key and exact timestamps.
8. Ensure that future observations and target-derived information are not used as predictors.
9. Use the same eligible timestamps for each model and its corresponding baseline.
10. Record the eligible sample size and number of exclusions for every experiment.
11. Do not select a model or alter preprocessing rules based on the final test results.
12. Document any deviations from this policy and explain their methodological justification.

Any change to the preprocessing policy after examining final test results must be disclosed. Such results must not be described as an untouched final evaluation if test results influenced the changes.

---

## 10. Quality Audits and Reproducibility

The current audit workflow includes the following scripts:

| Script | Purpose |
|---|---|
| `scripts/verify_method_filter_counts.py` | Reconciles original and filtered method counts |
| `scripts/quality_analysis.py` | Audits measurements, negative values, qualifiers, and methods |
| `scripts/coverage_analysis.py` | Examines monthly monitoring coverage and monitoring-series counts |
| `scripts/temporal_pair_audit.py` | Checks timestamps, series keys, duplicates, and exact one-hour pairs |
| `scripts/temporal_quality_audit.py` | Examines negative target/lag values and candidate Request Exclusion qualifiers |

Audit outputs are stored under:

`reports/data_quality_audit/`

Each report should record the dataset version, script used, execution date, row counts, filtering rules, and relevant results.

Whenever a processed dataset is regenerated, downstream audit reports must be rerun or explicitly identified as belonging to an earlier dataset version.

The original EPA CSV files must remain unchanged.

The current audit results must not be confused with older reports generated from previous filtered files.

---

## 11. Current Quality Findings

The current method-filtered datasets contain 8,025,705 records for 2024 and 8,288,413 records for 2025. The method-filtering verification confirms that the adopted filtering rule removed method codes 236 and 238.

The latest temporal-pair audit found no invalid GMT timestamps, missing monitoring-series key fields, duplicate series-timestamp groups, or excess duplicate rows. Exact one-hour pairs account for 99.56% of the filtered 2024 records and 99.59% of the filtered 2025 records.

The latest temporal quality audit reported the following results:

| Measure | 2024 | 2025 |
|---|---:|---:|
| Exact one-hour pairs | 7,990,489 | 8,254,309 |
| Pairs with a negative target or lag | 339,496 | 315,360 |
| Pairs with both values negative | 76,651 | 72,139 |
| **Primary eligible pairs** | **7,650,993** | **7,938,949** |
| Candidate Request Exclusion flagged pairs | 12,127 | 2,599 |
| Additional sensitivity exclusions among primary-eligible pairs | 12,102 | 2,594 |
| **Sensitivity eligible pairs** | **7,638,891** | **7,936,355** |

The primary eligible sample excludes a pair if either its target measurement or previous-hour measurement is negative. Each pair is counted once even when both measurements are negative.

The sensitivity sample additionally excludes primary-eligible pairs containing a candidate Request Exclusion qualifier at either time. The candidate qualifier list must be verified against official EPA documentation before the sensitivity analysis is considered final.

These counts represent temporal eligibility before further model-specific missing-feature checks. Final modelling sample sizes must be recorded after feature preparation.

The final physical-site counts, coordinate checks, and spatial split must be reported separately after the spatial audit is completed on the current method-filtered datasets.

---

## 12. Outstanding Verification Before Modelling

The following items must be completed before the final modelling datasets are created:

1. Verify the candidate Request Exclusion qualifier codes and their definitions against official EPA documentation.
2. Record the final decision on whether to use the qualifier sensitivity analysis and document its code list.
3. Confirm that the temporal eligibility counts reconcile with the pair audit.
4. Refresh site counts and shared-site counts using the current method-filtered datasets.
5. Check the completeness and validity of latitude and longitude.
6. Create and verify the physical-site-level spatial split.
7. Record the final feature lists for the temporal and spatial experiments.
8. Apply learned preprocessing only after the appropriate training split.
9. Confirm that the 2025 test set has not been used for modelling decisions.
10. Record the final sample sizes after any model-specific feature eligibility checks.
11. Ensure the baseline and corresponding model use identical evaluation timestamps.
12. Regenerate any downstream reports that still refer to earlier processed dataset versions.

These items must be resolved or explicitly documented before the final modelling results are reported.

---

## 13. Final Policy Statement

This study uses an auditable preprocessing workflow that preserves the original EPA measurements, applies the documented method-code filter, and distinguishes data-quality observations from modelling eligibility decisions.

The temporal experiment uses chronological training and testing, exact one-hour matching within the same monitoring series, and a documented policy for negative measurements and qualifiers. Its current primary eligible samples contain 7,650,993 pairs for 2024 and 7,938,949 pairs for 2025, before further model-specific feature checks.

The sensitivity samples contain 7,638,891 pairs for 2024 and 7,936,355 pairs for 2025 under the current candidate qualifier rule. These counts remain provisional until the qualifier list is verified.

The spatial experiment uses a physical-site-level split and restricted predictors to assess performance at held-out monitoring sites. Its final site counts, coordinate checks, and split verification must be documented separately.

The primary analysis and sensitivity analysis will be reported separately. Exclusions, sample sizes, and performance metrics will be documented transparently so that the findings can be reproduced and interpreted in the context of the data-quality decisions.
