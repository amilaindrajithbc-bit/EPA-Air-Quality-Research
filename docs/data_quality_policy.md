
# Data Quality and Preprocessing Policy

**Policy revision:** 15 December 2026 (inventory supplement to the 14 December 2026 evidence revision)

**Research title:** Evaluating the Robustness of PM2.5 Prediction Across Time and Monitoring Locations Using U.S. EPA Regulatory Data

---

## 1. Purpose and Scope

This document defines the data-quality procedures, preprocessing decisions, filtering rules, temporal matching criteria, qualifier treatment, dataset eligibility requirements, and reproducibility principles applied in this PM2.5 research project.

The study uses hourly fine particulate matter (PM2.5) measurements obtained from the United States Environmental Protection Agency (EPA) Air Quality System (AQS) for 2024 and 2025. The target parameter is PM2.5, identified by parameter code `88101`.

The research investigates two distinct prediction problems:

1. **Temporal generalisation:** Training models using 2024 observations and evaluating their performance on 2025 observations.
2. **Spatial generalisation:** Training models using selected physical monitoring sites and evaluating contemporaneous predictions at physical monitoring sites excluded from training.

These experiments have different objectives, datasets, feature sets, and validation strategies. Their results must therefore be interpreted and reported separately.

The spatial experiment is not a one-hour-ahead forecasting experiment. The temporal experiment uses the previous-hour PM2.5 measurement as a predictor.

The policy distinguishes between:
- data-quality observations;
- explicit preprocessing and eligibility decisions;
- EPA qualifier classifications;
- sensitivity-analysis exclusions;
- temporal and spatial evaluation requirements; and
- verified experimental findings.

A nonblank qualifier or an unusually high measurement is not automatically considered invalid. Data exclusions must follow documented rules rather than assumptions based solely on measurement magnitude or the presence of a qualifier.

---

## 2. Source Data and Processed Datasets

### 2.1 Original EPA datasets

The original EPA hourly PM2.5 CSV files are the source datasets used in this research.

| Dataset | Source file |
|---|---|
| 2024 | `data/raw/hourly_88101_2024.csv` |
| 2025 | `data/raw/hourly_88101_2025.csv` |

The source datasets are large and cannot be conveniently processed using ordinary spreadsheet software. Python, DuckDB, and Parquet are used for scalable data processing and analysis.

The original EPA source files must remain unchanged. All preprocessing and transformation operations must be performed on derived datasets.

### 2.2 Original Parquet datasets

The original CSV files were converted into partitioned Parquet datasets.

| Year | Parquet directory | Number of files | Verified rows |
|---|---|---:|---:|
| 2024 | `data/processed/parquet_2024/` | 33 | 8,139,551 |
| 2025 | `data/processed/parquet_2025/` | 34 | 8,367,660 |

These datasets represent the converted source records before the adopted measurement-method filtering.

### 2.3 Method-filtered datasets

The method-filtered datasets used for subsequent temporal preparation are:

- `data/processed/method_filtered/pm25_2024_method_filtered.parquet`
- `data/processed/method_filtered/pm25_2025_method_filtered.parquet`

The verified row counts are:

| Year | Original rows | Method-filtered rows | Removed rows |
|---|---:|---:|---:|
| 2024 | 8,139,551 | 8,025,705 | 113,846 |
| 2025 | 8,367,660 | 8,288,413 | 79,247 |

The original and filtered row counts were reconciled. Subsequent analysis must identify the specific dataset version used so that results from different preprocessing stages are not confused.

---

## 3. Measurement-Method Filtering

### 3.1 Rationale

The research adopts a measurement-method filtering procedure informed by the EPA PM2.5 Data Advisory and the relevant measurement-method documentation.

The adopted preprocessing decision excludes method codes `236` and `238`.

This decision is intended to avoid combining the identified original measurement methods with the aligned or corrected methods represented in the adopted processing approach.

This is a research-specific preprocessing decision. It must not be interpreted as a universal EPA rule stating that all other measurement methods are invalid.

### 3.2 Filtering rule

Records with the following measurement-method codes are excluded:

- `236`
- `238`

Other measurement-method codes are retained at this filtering stage.

The presence of a different method code does not automatically establish that a measurement is invalid.

### 3.3 Filtering verification

The filtering operation was checked against the original method-code distributions.

| Year | Method 236 removed | Method 238 removed | Total removed |
|---|---:|---:|---:|
| 2024 | 69,299 | 44,547 | 113,846 |
| 2025 | 54,268 | 24,979 | 79,247 |

The verification confirmed that:

- The filtered row counts reconcile with the original row counts.
- Method codes `236` and `238` are absent from the method-filtered datasets.
- Other method-code counts remain unchanged.
- The removal totals reconcile with the original and filtered dataset sizes.

The relevant verification and audit scripts are retained in the project.

### 3.4 EPA references

- EPA, PM2.5 Data Advisory:
  https://aqs.epa.gov/aqsweb/airdata/Data_Advisory_PM25_88101_Pregen_Files.pdf

- EPA, Quick Reference: T640 Data:
  https://www.epa.gov/system/files/documents/2024-05/quick-reference_t640-data_final_05-13-2024.pdf

- EPA AQS, Methods Criteria:
  https://aqs.epa.gov/aqsweb/documents/codetables/methods_criteria.html

---

## 4. General Data-Quality Checks

### 4.1 Measurement parsing

PM2.5 measurements must be represented as numeric values for temporal modelling.

The quality audit reported zero unparseable PM2.5 measurements in the method-filtered datasets.

Any future dataset version containing unparseable measurements must be separately audited, and its treatment must be documented.

### 4.2 Timestamp validation

Temporal matching uses EPA GMT date and time fields.

Invalid timestamps are not eligible for temporal matching.

The temporal-pair audit reported the following results:

| Check | 2024 | 2025 |
|---|---:|---:|
| Invalid GMT timestamps | 0 | 0 |
| Records with missing series-key fields | 0 | 0 |
| Duplicate series-timestamp groups | 0 | 0 |
| Excess duplicate rows | 0 | 0 |

These checks support the use of the complete monitoring-series key for exact temporal matching.

### 4.3 Monitoring-series identity

A monitoring series is identified using the combination of:

- State Code
- County Code
- Site Num
- POC

POC identifies a parameter occurrence code.

Multiple POCs at the same physical monitoring site must not automatically be treated as the same monitoring series.

Temporal matching must use the complete monitoring-series key.

### 4.4 Physical-site identity

For spatial modelling and shared/new monitoring-site classification, a physical site is identified using:

- State Code
- County Code
- Site Num

POC is not included in physical-site identity because multiple POCs may belong to the same physical monitoring site.

### 4.5 Missing observations

A record does not have an exact one-hour predecessor merely because it is the preceding row in a sorted dataset.

The previous observation must:

1. Belong to the same monitoring series.
2. Have a valid timestamp.
3. Have a timestamp exactly one hour earlier.
4. Have a usable numeric PM2.5 measurement for the relevant modelling scenario.

Missing hours must not be filled by carrying forward measurements or by assuming that the preceding row represents the previous hour.

---

## 5. Negative Measurements

### 5.1 Observed negative values

The quality audit identified negative PM2.5 measurements in both method-filtered datasets.

| Year | Negative measurements | Percentage of method-filtered records |
|---|---:|---:|
| 2024 | 211,323 | 2.63% |
| 2025 | 196,962 | 2.38% |

Negative measurements are not silently replaced with zero. Such replacement would alter the observed measurements and could affect model performance.

A negative reported measurement is not automatically assumed to be a data-entry error. The research treats the negative-value rule as an explicit modelling eligibility decision.

### 5.2 Primary temporal eligibility rule

For the primary matched temporal experiment, a matched pair is excluded if either:

- the target PM2.5 measurement is negative; or
- the previous-hour lag PM2.5 measurement is negative.

A pair is eligible under this rule only when both measurements are nonnegative and the observations satisfy the exact one-hour matching requirements.

### 5.3 Pair-level exclusion

A matched pair containing a negative target or negative lag measurement is counted once as an excluded pair.

Negative target and negative lag observations must not be added directly to estimate the number of excluded pairs because a single pair may contain negative values at both timestamps.

### 5.4 Alternative treatment

The original measurements are preserved in the source datasets.

Any alternative treatment of negative measurements must have a defined rule and be reported as a separate sensitivity analysis. It must not be mixed with the primary eligibility definition.

---

## 6. EPA Qualifier Handling

### 6.1 General policy

EPA AQS qualifier codes have different classifications and meanings.

The relevant categories in this research include:

- Request Exclusion (`REQEXC`)
- Informational Only (`INFORM`)
- Quality Assurance Qualifier (`QA`)

These categories must not be combined into one generic invalid-data category.

A nonblank qualifier does not automatically mean that a measurement is invalid for every research purpose.

The policy is to:

- Preserve the qualifier information available in the downloaded datasets.
- Record qualifier frequencies and classifications.
- Retain qualified measurements in the primary modelling population unless another documented eligibility rule applies.
- Distinguish Request Exclusion, Informational Only, and QA qualifiers.
- Apply the documented Request Exclusion sensitivity rule to the 20 active codes implemented in the research.
- Avoid automatically deleting measurements solely because they contain a QA qualifier.

Official references:

- EPA AQS, Qualifiers Reference Table:
  https://aqs.epa.gov/aqsweb/documents/codetables/qualifiers.html

- EPA AQS, Raw Data Introduction:
  https://aqs.epa.gov/aqsweb/documents/codingmanual/html/fromdatabase/Raw%20Data%20Intro.html

### 6.2 Qualifier structure in the downloaded datasets

The source qualifier structure was inspected in the method-filtered Parquet datasets.

| Dataset | Qualifier column | Data type |
|---|---|---|
| 2024 | `Qualifier` | VARCHAR |
| 2025 | `Qualifier` | VARCHAR |

No additional qualifier-related columns were found in the inspected Parquet schemas.

The matched temporal datasets preserve the available source qualifier values separately for the target and previous-hour observations:

- `target_qualifier`
- `lag_qualifier`

This describes the qualifier information available in the downloaded and processed source representation. It does not establish that the downloaded representation contains every qualifier field that may exist in the underlying EPA AQS database.

The qualifier frequency audit covered the target and lag qualifier fields in:

- 2024 primary dataset;
- 2025 shared-site primary dataset; and
- 2025 new-site primary dataset.

The audit produced 196 frequency rows across the six dataset/column combinations. In the `qualifier_value_frequency.csv` output, the observed values are assigned to the four reported categories: Blank / No Qualifier, Informational Only, Quality Assurance, and Request Exclusion. The separate `qualifier_values_needing_review.csv` output contains labels such as “Other / Needs Review” for some of the same raw values, while the frequency output classifies those values (for example, `2`, `6`, `QX`, `SX`, and `1V`) as Quality Assurance. These outputs are therefore not fully consistent in their classification labels. The category totals in Section 6.3 and Section 12.4 are taken from the frequency/classification summary, not from the review-queue labels. The source-structure check found no qualifier strings longer than two characters; this check alone does not prove that every code is valid or that combined codes are impossible under every possible source representation.

### 6.3 Qualifier occurrence counts

The following figures represent qualifier-field occurrences across both `target_qualifier` and `lag_qualifier`.

They are not counts of unique matched pairs. Each matched pair contributes two qualifier-field occurrences.

| Dataset | Blank/no qualifier | INFORM | QA | REQEXC | Total |
|---|---:|---:|---:|---:|---:|
| 2024 primary | 14,050,437 | 395,193 | 832,608 | 23,740 | 15,301,978 |
| 2025 shared primary | 13,938,730 | 444,660 | 867,642 | 3,734 | 15,254,766 |
| 2025 new-site primary | 591,266 | 18,465 | 12,387 | 1,008 | 623,126 |
| **Total** | **28,580,433** | **858,318** | **1,712,637** | **28,482** | **31,179,870** |

Blank/no-qualifier values are reported separately from the nonblank qualifier categories.

The qualifier occurrence total must not be confused with the number of observations or the number of pairs excluded by the Request Exclusion sensitivity rule.

### 6.4 Request Exclusion codes

The implementation uses the following 20 active Request Exclusion codes:

`RA, RB, RC, RD, RE, RF, RG, RH, RI, RJ, RK, RL, RM, RN, RO, RP, RQ, RR, RS, RT`

The sensitivity rule checks both the target and previous-hour qualifier fields.

The presence of a Request Exclusion qualifier indicates that the submitter is requesting that data be excluded from consideration under the relevant National Ambient Air Quality Standards process.

It does not, by itself, establish that a measurement is erroneous or unusable for a machine-learning prediction task.

### 6.5 Informational Only qualifiers

Informational Only qualifiers provide additional context about observations.

They are not equivalent to Request Exclusion qualifiers.

For example:

- `IT` is Informational Only (Wildfire – U.S.).
- `RT` is Request Exclusion (Wildfire – U.S.).

Although both descriptions refer to wildfire, their classifications differ.

Informational Only qualifiers are retained in both the primary and Request Exclusion sensitivity datasets.

The qualifier audit's observed values should be distinguished from the complete historical universe of EPA qualifier codes. No claim of an exhaustive historical qualifier-code list is made here.

### 6.6 Quality Assurance qualifiers

Quality Assurance qualifiers are retained in the primary dataset and are not automatically excluded by the Request Exclusion sensitivity rule.

Their frequencies and relationship to extreme observations are recorded for analysis.

A separate QA sensitivity analysis should only be conducted after specifying the relevant codes and a defensible exclusion rationale.

### 6.7 Primary qualifier treatment

For the primary temporal analysis, measurements carrying Request Exclusion, Informational Only, or QA qualifiers are retained if they satisfy the other eligibility requirements, including the nonnegative target/lag rule.

This preserves the eligible observations under the stated primary measurement rule and allows the influence of Request Exclusion flags to be examined separately.

### 6.8 Request Exclusion sensitivity treatment

For the Request Exclusion sensitivity analysis, a matched pair is excluded if either its target observation or previous-hour observation carries one of the 20 active Request Exclusion codes listed in Section 6.4.

The implemented rule is:

1. Inspect `target_qualifier`.
2. Inspect `lag_qualifier`.
3. Exclude the pair if either field matches one of the 20 active codes.
4. Retain the pair if neither field matches an active Request Exclusion code.

A pair flagged at both timestamps is counted only once among the excluded pairs.

Informational Only and QA qualifiers do not trigger this sensitivity exclusion.

The sensitivity rule is applied to the already constructed primary eligible matched datasets. Therefore, sensitivity exclusion counts represent additional exclusions from the primary eligible population, not all Request Exclusion occurrences in the original source data.

### 6.9 Extreme-value qualifier and method audit

An extreme-value audit was performed on the 2024 matched training data and supporting method-filtered source records.

The investigation examined:

- measurement values;
- qualifier combinations;
- measurement methods;
- dates;
- monitoring sites; and
- observations at or above 100 µg/m³ and 500 µg/m³.

The audit identified extreme observations associated with different qualifier categories, including Informational Only, Request Exclusion, QA, and blank qualifier values.

The maximum target measurement identified in the audit was 1,435.0 µg/m³. It was associated with qualifier `IT` for both the target and previous-hour measurement and method code `636`.

Other high measurements were associated with Request Exclusion qualifiers, including an observation of 802.5 µg/m³ associated with `RT` at both the target and previous-hour observations.

Extreme observations occurred across multiple measurement methods, including method codes `209`, `170`, `636`, `638`, `182`, and `184`.

The audit does not establish the physical cause of the extreme measurements. No causal explanation should be inferred from qualifier, method, date, or site distributions alone.

Extreme observations must not be deleted solely because their values are unusually high. Their influence should be evaluated through model diagnostics and documented sensitivity experiments.

---

## 7. Temporal Experiment: One-Hour-Ahead Prediction

### 7.1 Research purpose

The temporal experiment investigates whether a model trained using 2024 observations can predict PM2.5 measurements in 2025.

The target is the PM2.5 measurement at time \(t\). The primary lag predictor is the measurement from exactly one hour earlier, at time \(t-1\).

This is a retrospective one-step-ahead evaluation using the previous-hour measurement as an observed predictor. It does not, by itself, demonstrate a live operational forecasting service or deployed real-time prediction system.

### 7.2 Pair construction

For each eligible target observation, identify the measurement exactly one hour earlier using the same:

- State Code
- County Code
- Site Num
- POC

The previous-hour measurement must not be taken from another monitoring series.

Temporal matching uses GMT timestamps. Calendar features are derived from the local date and time fields.

### 7.3 Exact temporal pairs

The current method-consistent temporal-pair audit reported:

| Measure | 2024 | 2025 |
|---|---:|---:|
| Method-filtered records | 8,025,705 | 8,288,413 |
| Exact one-hour pairs | 7,990,485 | 8,254,306 |
| Records without an exact predecessor | 35,220 | 34,107 |

These figures describe exact pairs before applying the negative-measurement eligibility rule.

### 7.4 Primary matched temporal datasets

The method-consistent matched temporal dataset builder creates exact one-hour pairs by joining each target observation with the observation exactly one hour earlier within the same State, County, Site, and POC series.

The primary output requires:

- an exact one-hour pair;
- nonnegative target and lag measurements; and
- valid required calendar and series fields.

The verified primary dataset counts are:

| Dataset | Primary eligible matched pairs |
|---|---:|
| 2024 primary matched population (pre-UTC cutoff) | 7,650,989 |
| 2025 shared physical sites | 7,627,383 |
| 2025 new physical sites | 311,563 |
| **Total 2025 evaluation pairs** | **7,938,946** |

The 2025 classification identified:

- 889 shared physical sites;
- 55 new physical sites; and
- zero physical-site overlap between the shared-site and new-site output groups.

The generated primary files are:

- `data/processed/matched_temporal_dataset_method_consistent/matched_train_2024.parquet`
- `data/processed/matched_temporal_dataset_method_consistent/matched_test_2025_shared.parquet`
- `data/processed/matched_temporal_dataset_method_consistent/matched_test_2025_new.parquet`

The build and verification are documented by:

`scripts/build_temporal_datasets_method_consistent.py`

### 7.5 Primary eligibility reconciliation

| Measure | 2024 | 2025 |
|---|---:|---:|
| Exact one-hour pairs | 7,990,485 | 8,254,306 |
| Pairs with a negative target or lag | 339,496 | 315,360 |
| **Primary eligible pairs** | **7,650,989** | **7,938,946** |

Primary eligibility is calculated as:

**Primary eligible pairs = exact one-hour pairs − pairs with a negative target or lag.**

Each pair containing at least one negative measurement is excluded once.

The 2025 total reconciles with the two evaluation groups:

**7,627,383 shared-site pairs + 311,563 new-site pairs = 7,938,946 pairs.**

These counts describe eligibility under the temporal negative-value rule. Model-specific feature preparation may impose additional requirements, which must be reported if they reduce the evaluation sample.

### 7.6 Request Exclusion sensitivity datasets

The method-consistent Request Exclusion sensitivity datasets were generated and verified using the 20 active codes listed in Section 6.4.

A matched pair was excluded if either its target qualifier or lag qualifier matched one of those codes.

| Dataset | Primary rows | Excluded matched pairs | Sensitivity rows |
|---|---:|---:|---:|
| 2024 primary matched population (pre-UTC cutoff) | 7,650,989 | 12,102 | 7,638,887 |
| 2025 shared sites | 7,627,383 | 2,086 | 7,625,297 |
| 2025 new sites | 311,563 | 508 | 311,055 |
| **Total** | **15,589,935** | **14,696** | **15,575,239** |

The combined exclusion rate is approximately 0.0943% of the combined primary matched observations.

The combined 2025 sensitivity evaluation population is:

| Dataset | Sensitivity rows |
|---|---:|
| 2025 shared sites | 7,625,297 |
| 2025 new sites | 311,055 |
| **Combined 2025 sensitivity population** | **7,936,352** |

The generated sensitivity files are:

- `data/processed/request_exclusion_sensitivity_method_consistent/2024_request_exclusion_filtered.parquet`
- `data/processed/request_exclusion_sensitivity_method_consistent/shared_request_exclusion_filtered.parquet`
- `data/processed/request_exclusion_sensitivity_method_consistent/new_request_exclusion_filtered.parquet`

The associated summary is stored under:

`reports/matched_temporal_analysis_method_consistent/`

### 7.7 Sensitivity dataset verification

The sensitivity dataset build verified:

1. Primary row count minus excluded matched-pair count equals sensitivity row count.
2. No active Request Exclusion code remains in either `target_qualifier` or `lag_qualifier` in the sensitivity outputs.
3. The original primary datasets were not overwritten.
4. All sensitivity outputs were saved.
5. The combined row-count reconciliation passed.

The verified totals are:

- **Primary observations:** 15,589,935
- **Excluded matched pairs:** 14,696
- **Sensitivity observations:** 15,575,239

The Request Exclusion occurrence count in the qualifier frequency audit (28,482 target/lag field occurrences) is not the same as the number of excluded matched pairs (14,696). A pair may have a Request Exclusion qualifier at both times, and only one pair is removed.

### 7.8 Within-2024 chronological validation

A separate chronological validation split was created from the 2024 method-consistent matched datasets.

| Population | January–September training | October–December validation |
|---|---:|---:|
| Primary | 5,694,492 | 1,956,497 |
| Request Exclusion sensitivity | 5,683,176 | 1,955,711 |

The primary split covered 910 training physical sites and 907 validation physical sites, with 893 sites represented in both periods.

This is a chronological validation split, not an unseen-site generalisation split.

The corresponding files are stored in:

`data/processed/temporal_validation_split_method_consistent/`

The 2024 primary and Request Exclusion sensitivity temporal model evaluations are documented under:

`reports/temporal_analysis/matched_temporal_validation_method_consistent/`

### 7.9 Strict UTC temporal-transfer boundary

A boundary audit identified that EPA local calendar-year groupings can include GMT timestamps that cross calendar-year boundaries.

To prevent 2024 training observations from overlapping the 2025 evaluation period in GMT, the final strict UTC training dataset applies the cutoff:

`2025-01-01 06:00:00 GMT`

The strict UTC training dataset was constructed from the 2024 primary method-consistent matched dataset.

| Measure | Rows |
|---|---:|
| Original 2024 primary matched training rows | 7,650,989 |
| Rows before the strict UTC cutoff | 7,650,461 |
| Rows at or after the cutoff excluded from training | 528 |

The last retained training timestamp was:

`2025-01-01 05:26:00 GMT`

No training rows at or after the cutoff remained in the strict UTC training dataset.

The generated file is:

`data/processed/temporal_transfer_2025_utc_strict/train_2024_before_2025_utc_cutoff.parquet`

The 2025 shared-site and new-site evaluation populations contain only timestamps at or after the cutoff.

Their EPA calendar-year grouping is based on local date. Consequently, some 2025 local-date records have GMT timestamps on 1 January 2026. These records remain later than the strict UTC cutoff and do not overlap the 2024 training population.

The strict UTC training build and boundary checks are documented by:

- `scripts/build_2025_utc_training_dataset.py`
- `scripts/check_temporal_boundary.py`

The strict UTC 2025 primary temporal-transfer experiment is documented under:

`reports/temporal_analysis/temporal_transfer_2025_utc_strict/`

The strict UTC primary transfer model evaluation has been completed.

The corresponding Request Exclusion sensitivity model evaluation under the same strict UTC transfer design is not recorded as completed in this policy revision.

### 7.10 Persistence baseline

The persistence baseline predicts that the PM2.5 value at time \(t\) equals the observed PM2.5 value at time \(t-1\).

**Persistence prediction = `lag_pm25`.**

The persistence baseline and machine-learning models must be evaluated on the same eligible timestamps.

The baseline must be calculated separately for each evaluation population and sensitivity condition so that every comparison uses the corresponding observations.

An earlier 2025 persistence diagnostic used a different data-filtering procedure, retained negative values, and did not use the final method-consistent eligibility definition.

Its results must not be treated as directly comparable to the strict UTC matched experiment.

### 7.11 Temporal predictors and model preparation

The temporal model feature set used in the completed matched temporal experiments is:

- `lag_pm25`
- `hour`
- `day_of_week`
- `month`
- `latitude`
- `longitude`

The persistence baseline uses `lag_pm25` directly as its prediction.

Ridge and HistGradientBoosting models use the stated temporal feature set.

Measurement-method and qualifier fields are used for eligibility, auditing, and sensitivity checks. They are not model predictors in the reported temporal experiment.

Predictors must be available at the intended prediction time. Future observations and information derived from the target measurement must not be used as predictors.

The completed temporal experiments did not use one common training-sample size for every model. The Ridge model was fitted using the full available strict-UTC 2024 training population, while the HistGradientBoosting (HGB) model used a 300,000-row training sample with seed 42. Evaluation was performed in batches against the full eligible 2025 evaluation populations.

The recorded HGB configuration includes a learning rate of 0.08, a maximum of 100 iterations, 31 maximum leaf nodes, L2 regularisation of 1, and early stopping. The exact fitted iteration count and detailed early-stopping validation settings are not stated here because they require confirmation from the retained fitted-model record or execution log. The Ridge and HGB pipelines also use different preprocessing representations; therefore, their comparison evaluates the implemented model systems rather than isolating algorithm choice under identical training conditions.

### 7.12 Strict UTC temporal-transfer model results

The completed strict UTC primary transfer evaluation reports the following results. MAE and RMSE are in µg/m³. All models are compared on the corresponding full evaluation population; the model-specific training populations described in Section 7.11 apply to fitting, not evaluation.

**2025 shared physical sites (7,627,383 evaluation pairs)**

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Persistence | 1.6282 | 4.3262 | 0.7378 |
| Ridge | 1.7058 | 4.1852 | 0.7546 |
| HistGradientBoosting (HGB) | 1.7176 | 5.5656 | 0.5661 |

Persistence achieved the lowest MAE. Ridge achieved the lowest RMSE and highest R². HGB did not outperform the persistence baseline on any of these three aggregate metrics.

**2025 new physical sites (311,563 evaluation pairs)**

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Persistence | 1.1366 | 2.6493 | 0.8483 |
| Ridge | 1.3011 | 2.6581 | 0.8473 |
| HistGradientBoosting (HGB) | 1.2652 | 3.1303 | 0.7882 |

Persistence achieved the strongest result on all three aggregate metrics in the new-site group. This should not be interpreted as evidence that a model trained on other sites can learn transferable site-specific dynamics: the persistence predictor uses the current site's observed previous-hour measurement.

**Shared-site error by target concentration band**

| Target PM2.5 band (µg/m³) | Observations | Persistence MAE | Ridge MAE | HGB MAE |
|---|---:|---:|---:|---:|
| Below 5 | 3,001,607 | 0.9703 | 1.2270 | 1.1029 |
| 5–15 | 3,957,303 | 1.6108 | 1.4588 | 1.4754 |
| 15–35 | 601,960 | 3.6419 | 4.0760 | 3.8908 |
| 35–100 | 61,717 | 10.4396 | 12.6647 | 16.3352 |
| 100–500 | 4,638 | 54.7523 | 59.0720 | 107.2830 |
| 500+ | 158 | 262.9715 | 289.9187 | 658.2451 |

Errors increase markedly in the higher concentration bands. The 500+ band contains only 158 observations, so its estimates are especially sensitive to a small number of extreme cases. Aggregate performance must not conceal this concentration-dependent error pattern.

### 7.13 Interpretation and limitations

The 2025 strict UTC results represent retrospective temporal transfer from 2024 to 2025.

They should be described as a post-inspection or exploratory evaluation because 2025 data and earlier results were inspected during previous analyses.

They are not a pristine, previously unseen holdout.

The shared-site and new-site populations must be reported separately.

The new-site group contains 55 physical sites and is smaller than the shared-site group. Its results should be interpreted with that difference in mind.

Any model selection, feature changes, or preprocessing changes made after reviewing 2025 results must be disclosed.

The 2025 evaluation must not be described as untouched if those results influenced research decisions.

---

## 8. Spatial Experiment: Held-Out Monitoring Sites

### 8.1 Research purpose

The spatial experiment evaluates contemporaneous PM2.5 prediction at physical monitoring sites excluded from model training. It is not a one-hour-ahead forecasting experiment and must be interpreted separately from the temporal-transfer experiment.

### 8.2 Physical-site identity and grouped split

A physical site is identified by State Code, County Code, and Site Num; POC is excluded from this identity. The method-filtered 2024 population contains 924 physical sites. The site-level random split (seed 42) allocated 739 sites to training and 185 sites to testing. The observation populations were 6,284,118 training rows and 1,530,264 held-out test rows, for 7,814,382 observations in the spatial experiment. This total is 211,323 fewer than the 8,025,705 method-filtered 2024 records, matching the audited count of negative measurements; the spatial modelling population therefore reflects exclusion of negative target measurements. This population reconciliation should be retained with the spatial dataset audit.

All observations and POCs belonging to a physical site must remain in the same partition. The split is site-grouped, not row-random. However, a random site split can place geographically close sites in both partitions and does not establish geographic independence.

### 8.3 Permitted predictors and models

The spatial feature set is `hour`, `day_of_week`, `month`, `latitude`, and `longitude`. Site identifiers and POC are not model predictors. Site-specific lag PM2.5 is not included because the experiment evaluates contemporaneous prediction at sites excluded from training.

The workflow is implemented in `scripts/train_spatial_models.py`; outputs are stored under `reports/spatial_modeling/`. Ridge was fitted using the full spatial training population. HGB used a 300,000-observation training sample. Consequently, the Ridge/HGB comparison is not a perfectly controlled comparison at identical training sample sizes.

### 8.4 Overall spatial model results

| Model | MAE (µg/m³) | RMSE (µg/m³) | R² |
|---|---:|---:|---:|
| Training-set mean baseline | 4.0841 | 6.8240 | -0.0005 |
| Ridge | 3.9769 | 6.7462 | 0.0222 |
| HGB | 3.7585 | 6.4806 | 0.0977 |

HGB reduced MAE by approximately 7.97% relative to the training-set mean baseline. Nevertheless, the R² values indicate that the calendar and coordinate features explain only a limited proportion of the variation in held-out observations. This is a modest improvement, not evidence of strong spatial predictive capability.

### 8.5 Held-out site-level performance

The site-level audit covers all 185 held-out physical sites and all 1,530,264 test predictions for each model.

| Metric | HGB | Ridge | Training-mean baseline |
|---|---:|---:|---:|
| Mean site MAE | 3.770443 | 3.979802 | 4.088608 |
| Median site MAE | 3.593055 | 3.737880 | 3.892340 |
| Median site RMSE | 5.323261 | 5.401948 | 5.454141 |
| Median site R² | 0.033774 | -0.018879 | -0.048640 |

HGB has the best reported mean and median site MAE and median site RMSE among these three approaches. Its median site R² is nevertheless close to zero. These site-level summaries describe the 185-site held-out test set and must not be confused with a separate descriptive analysis over a different site population.

### 8.6 Geographic separation audit and limits

A separate cross-region proximity audit mapped 923 of the 924 source physical sites to ten EPA regions; one site was unmapped. Using the Haversine distance with Earth radius 6,371.0088 km, the median distance from a site to its nearest site in a different EPA region was 262.944 km. The proportions with a nearest cross-region site within 10 km, 25 km, 50 km, and 100 km were 2.71%, 4.98%, 8.13%, and 18.31%, respectively. At the 100 km threshold, 169 sites (18.31%) were within the threshold and 754 (81.69%) were farther away. The reported regional contrast was 85.29% for NY/Caribbean and 1.19% for Pacific/Southwest.

This is a nearest cross-region distance description only. It does not measure spatial autocorrelation, prove statistical independence, or establish that the random held-out split is geographically blocked. The results do not substitute for a spatial-block validation experiment.

### 8.7 Spatial experiment limitations

The spatial experiment uses one random physical-site split with seed 42. Repeated site splits, geographically blocked validation, and an inverse-distance-weighted (IDW) comparator are not established as completed in the evidence summarised here. The single split limits claims about robustness to alternative site allocations. The different Ridge and HGB training sample sizes also constrain direct algorithm comparisons. Request Exclusion sensitivity counts from the temporal experiment must not be described as spatial sensitivity results unless the same rule is separately implemented and verified for the spatial dataset.

---

## 9. External Environmental Data

### 9.1 Scope and status

NASA POWER and ERA5 were investigated as supplementary environmental-data sources. These are gridded products and must not be described as direct EPA monitor measurements. Neither NASA POWER nor ERA5 variables were included in the principal temporal or spatial model feature matrices reported in this policy. No predictive improvement from these sources has therefore been demonstrated.

### 9.2 NASA POWER pilot matching

An hourly NASA POWER pilot was matched to ten selected EPA pilot sites using exact site identifier and UTC timestamp matching. The inspected variables were `T2M`, `RH2M`, `WS10M`, `WD10M`, and `PRECTOTCORR`.

| EPA year | EPA records checked | Matched | Unmatched | Match rate |
|---|---:|---:|---:|---:|
| 2024 | 81,447 | 81,379 | 68 | 99.9165% |
| 2025 | 89,004 | 88,940 | 64 | 99.9281% |
| **Total** | **170,451** | **170,319** | **132** | **99.9226%** |

The 132 unmatched records were attributed to local-calendar-year versus UTC-year boundary differences in the inspected pilot. These results establish a high match rate for the selected ten-site pilot only; they do not establish coverage or matching performance for the full EPA network. NASA POWER values remain gridded/model-derived estimates and should not be represented as station-level meteorological observations.

### 9.3 ERA5 site-to-grid mapping

The ERA5 site-grid mapping audit covered 979 combined EPA physical sites and identified 736 distinct ERA5 grid cells. The mean site-to-grid distance was 9.330 km, the median was 9.555 km, and the maximum was 17.303 km. This is a spatial mapping result only. A verified ERA5 hourly data download and integration into the modelling dataset are not established here.

### 9.4 Restrictions and future evaluation

NASA POWER and ERA5 variables must remain outside claims about principal model performance unless a separately documented experiment is completed. A future meteorology-enhanced model should be compared with a baseline on identical complete-case observations, identical UTC partitions, and the same evaluation timestamps. The analysis should report missingness, spatial/temporal matching, units, transformations, and any grid-to-site representativeness limitations. No causal or predictive benefit should be inferred from matching coverage alone.

---

## 10. Prevention of Data Leakage

The following safeguards apply to the two modelling experiments:

1. Split data according to the experiment design before fitting learned preprocessing operations.
2. Fit imputation, scaling, feature selection, and other learned transformations using training data only.
3. Apply fitted transformations to validation and evaluation data without refitting them.
4. Tune hyperparameters using training data and an appropriate within-training validation procedure.
5. Apply the strict UTC boundary to the temporal-transfer training population.
6. Prevent observations from held-out physical sites from entering the spatial training set.
7. Construct temporal lags using the complete monitoring-series key and exact timestamps.
8. Ensure that future observations and target-derived information are not used as predictors.
9. Use the same eligible timestamps for each model and its corresponding baseline.
10. Record eligible sample sizes and exclusions for every experiment.
11. Disclose that 2025 data and earlier results were inspected during exploratory analysis.
12. Document deviations from this policy and explain their methodological justification.

Any change to preprocessing after reviewing evaluation results must be disclosed.

Results must not be described as an untouched holdout if evaluation results influenced the change.

---

## 11. Quality Audits, Scripts, and Reproducibility

The project contains dedicated scripts for data inspection, construction, verification, modelling, and diagnostics.

The principal scripts relevant to the current method-consistent temporal workflow include:

| Script | Purpose |
|---|---|
| `scripts/verify_parquet.py` | Verifies converted Parquet datasets and row counts |
| `scripts/explore_data.py` | Explores processed EPA data |
| `scripts/quality_analysis.py` | Audits measurements, negative values, qualifiers, and methods |
| `scripts/coverage_analysis.py` | Examines monitoring coverage and series counts |
| `scripts/extreme_value_analysis.py` | Summarises extreme measurement values |
| `scripts/audit_source_qualifier_structure.py` | Inspects source qualifier values and structure |
| `scripts/audit_qualifier_storage.py` | Audits target and lag qualifier frequencies and classifications |
| `scripts/audit_extreme_qualifiers_methods.py` | Examines extreme observations by qualifier and method |
| `scripts/build_temporal_datasets_method_consistent.py` | Constructs method-consistent matched temporal datasets |
| `scripts/build_request_exclusion_sensitivity_method_consistent.py` | Constructs and verifies Request Exclusion sensitivity datasets |
| `scripts/build_temporal_validation_split_method_consistent.py` | Builds the 2024 chronological validation split |
| `scripts/build_2025_utc_training_dataset.py` | Builds the strict UTC 2024 training population |
| `scripts/check_temporal_boundary.py` | Audits GMT boundary alignment |
| `scripts/train_temporal_models.py` | Trains and evaluates 2024 chronological temporal models |
| `scripts/train_temporal_transfer_2025_utc_strict.py` | Trains and evaluates strict UTC 2025 temporal-transfer models |
| `scripts/train_spatial_models.py` | Trains and evaluates spatial models |
| `scripts/analyse_temporal_extreme_errors.py` | Investigates large temporal prediction errors |

The relevant audit and experiment outputs are stored under `reports/`, including:

- `reports/temporal_analysis/qualifier_audit/`
- `reports/matched_temporal_analysis_method_consistent/`
- `reports/temporal_analysis/matched_temporal_validation_method_consistent/`
- `reports/temporal_analysis/temporal_transfer_2025_utc_strict/`
- `reports/spatial_modeling/`
- `reports/environmental_data_audit/`

Each report should identify, where applicable:

- the source and derived dataset version;
- the script used;
- execution date;
- row counts and exclusions;
- filtering and eligibility rules;
- model configuration and random seed; and
- relevant verification results.

Whenever a processed dataset is regenerated, dependent audit reports must be rerun or clearly identified as belonging to an earlier dataset version.

Older reports and earlier dataset versions must not be presented as the current final evidence.

The original EPA CSV files must remain unchanged.

### 11.1 Repository script-file inventory (15 December 2026)

A Windows Command Prompt file listing was supplied from the project directory using `dir /s /b scripts`. The listing contains **163 `.py` files** under `scripts/`. The listing also contains a non-Python file named `y` and a `__pycache__` directory with compiled `.pyc` files; these are not counted as Python source scripts in the inventory below.

This is a file-presence inventory, not an execution or validation record. A filename alone does not establish that a script is current, safe to execute, successfully completed, or used to produce a reported result. Backup, pre-export, exploratory, pilot, and experimental scripts are retained in the inventory but must not automatically be treated as part of the final reproducible pipeline. The current status of each research task must be established from its dated logs, outputs, audit evidence, and verification tracker.

**Analysis and diagnostics (38)**

- `scripts/analyse_changed_method_timeline.py`
- `scripts/analyse_spatial_errors.py`
- `scripts/analyse_temporal_extreme_errors.py`
- `scripts/analyse_temporal_prediction_errors.py`
- `scripts/assess_spatial_block_candidates.py`
- `scripts/assess_spatial_geometry.py`
- `scripts/assess_spherical_spatial_regions.py`
- `scripts/compare_extreme_site_predictions.py`
- `scripts/compare_hgb_tail_sampling.py`
- `scripts/compare_physical_sites.py`
- `scripts/compare_raw_filtered_sites.py`
- `scripts/compare_request_exclusion_scenarios.py`
- `scripts/debug_temporal_pairs.py`
- `scripts/diagnose_matched_temporal_errors.py`
- `scripts/diagnose_site_key_mismatch.py`
- `scripts/inspect_all_excluded_series.py`
- `scripts/inspect_app_inputs.py`
- `scripts/inspect_changed_method_series.py`
- `scripts/inspect_data.py`
- `scripts/inspect_era5_epa_mapping.py`
- `scripts/inspect_excluded_site_methods.py`
- `scripts/inspect_extreme_records.py`
- `scripts/inspect_extreme_training_sites.py`
- `scripts/inspect_matched_temporal_dataset.py`
- `scripts/inspect_matching_pocs.py`
- `scripts/inspect_outside_us_bounds.py`
- `scripts/inspect_qualifier_columns.py`
- `scripts/inspect_raw_timestamp_columns.py`
- `scripts/inspect_site_baseline.py`
- `scripts/inspect_spatial_split.py`
- `scripts/inspect_temporal_metrics.py`
- `scripts/inspect_temporal_schema.py`
- `scripts/inspect_timestamp_precision.py`
- `scripts/inspect_year_specific_sites.py`
- `scripts/investigate_negative_measurements.py`
- `scripts/investigate_records.py`
- `scripts/summarise_temporal_site_performance.py`
- `scripts/summarize_qualifier_categories.py`

**Audits and quality checks (63)**

- `scripts/audit_all_negative_method_limits.py`
- `scripts/audit_all_qualifier_codes.py`
- `scripts/audit_cross_region_separation.py`
- `scripts/audit_data.py`
- `scripts/audit_disallowed_qualifiers.py`
- `scripts/audit_environmental_data_requirements.py`
- `scripts/audit_epa_method_codes.py`
- `scripts/audit_epa_nasa_exact_timestamp_matching.py`
- `scripts/audit_epa_nasa_timestamp_alignment.py`
- `scripts/audit_epa_overlapping_poc_measurements.py`
- `scripts/audit_epa_regional_distribution.py`
- `scripts/audit_epa_region_holdout_feasibility.py`
- `scripts/audit_epa_series_boundaries.py`
- `scripts/audit_epa_series_continuity.py`
- `scripts/audit_extreme_qualifiers_methods.py`
- `scripts/audit_extreme_site_observations.py`
- `scripts/audit_extreme_source_records.py`
- `scripts/audit_extreme_training_data.py`
- `scripts/audit_extreme_training_values.py`
- `scripts/audit_filtered_measurement_quality.py`
- `scripts/audit_hgb_sample.py`
- `scripts/audit_hgb_training_sample.py`
- `scripts/audit_method_pairing.py`
- `scripts/audit_nasa_power_pilot.py`
- `scripts/audit_nasa_power_spatial_duplication.py`
- `scripts/audit_negative_method_limits.py`
- `scripts/audit_negative_temporal_eligibility.py`
- `scripts/audit_qualifier_field_structure.py`
- `scripts/audit_qualifier_method_negatives.py`
- `scripts/audit_qualifier_storage.py`
- `scripts/audit_regional_hgb_samples.py`
- `scripts/audit_request_exclusion.py`
- `scripts/audit_request_exclusion_temporal_pairs.py`
- `scripts/audit_source_qualifier_structure.py`
- `scripts/audit_spatial_dataset.py`
- `scripts/audit_spatial_request_exclusion.py`
- `scripts/audit_spatial_state_distribution.py`
- `scripts/audit_temporal_dataset_eligibility.py`
- `scripts/audit_temporal_method_transitions.py`
- `scripts/audit_temporal_site_eligibility.py`
- `scripts/audit_temporal_validation_split.py`
- `scripts/audit_training_extremes.py`
- `scripts/audit_train_test_spatial_separation.py`
- `scripts/check_duplicate_site_coordinates.py`
- `scripts/check_matched_pair_quality.py`
- `scripts/check_qualifier_format.py`
- `scripts/check_site_coordinates.py`
- `scripts/check_site_identity_across_years.py`
- `scripts/check_site_overlap.py`
- `scripts/check_temporal_boundary.py`
- `scripts/check_year_specific_site_coverage.py`
- `scripts/verify_disallowed_qualifiers.py`
- `scripts/verify_epa_region_folds.py`
- `scripts/verify_final_observation_keys.py`
- `scripts/verify_gap_analysis.py`
- `scripts/verify_matched_temporal_pairs.py`
- `scripts/verify_method_filtered_data.py`
- `scripts/verify_method_filter_counts.py`
- `scripts/verify_numeric_coordinates.py`
- `scripts/verify_parquet.py`
- `scripts/verify_physical_site_counts.py`
- `scripts/verify_sensitivity_against_source.py`
- `scripts/verify_spatial_sensitivity.py`

**Dataset construction and preparation (25)**

- `scripts/build_2025_utc_training_dataset.py`
- `scripts/build_epa_region_folds.py`
- `scripts/build_epa_region_observations.py`
- `scripts/build_era5_site_grid_mapping.py`
- `scripts/build_matched_temporal_dataset.py`
- `scripts/build_qualifier_decision_table.py`
- `scripts/build_rare_event_training_samples.py`
- `scripts/build_request_exclusion_sensitivity.py`
- `scripts/build_request_exclusion_sensitivity_method_consistent.py`
- `scripts/build_spatial_dataset.py`
- `scripts/build_spatial_sensitivity_dataset.py`
- `scripts/build_temporal_dataset.py`
- `scripts/build_temporal_datasets_method_consistent.py`
- `scripts/build_temporal_validation_split.py`
- `scripts/build_temporal_validation_split_method_consistent.py`
- `scripts/build_verified_qualifier_summary.py`
- `scripts/convert_csv_to_parquet.py`
- `scripts/create_consolidated_audit_summary.py`
- `scripts/create_dissertation_figures.py`
- `scripts/create_method_filtered_data.py`
- `scripts/create_spatial_split.py`
- `scripts/create_temporal_fingerprints.py`
- `scripts/export_physical_sites.py`
- `scripts/recheck_filtered_hourly_pairs.py`
- `scripts/reconcile_gmt_year_population.py`

**Data exploration and coverage (11)**

- `scripts/coverage_analysis.py`
- `scripts/data_quality_audit.py`
## 12. Current Verified Quality Findings and Experiment Status

### 12.1 Source conversion and method filtering

| Year | Original records | Method-filtered records | Removed (236/238) |
|---|---:|---:|---:|
| 2024 | 8,139,551 | 8,025,705 | 113,846 |
| 2025 | 8,367,660 | 8,288,413 | 79,247 |
| **Total** | **16,507,211** | **16,314,118** | **193,093** |

The adopted filter is project-specific and excludes method codes 236 and 238; it is not a statement that all other EPA methods are universally valid.

### 12.2 Temporal population reconciliation

| Measure | 2024 | 2025 |
|---|---:|---:|
| Exact one-hour pairs | 7,990,485 | 8,254,306 |
| Pairs with negative target or lag | 339,496 | 315,360 |
| Primary eligible pairs | 7,650,989 | 7,938,946 |

The 2025 population comprises 7,627,383 shared-site pairs across 889 shared physical sites and 311,563 new-site pairs across 55 new physical sites. The strict UTC 2024 training population contains 7,650,461 rows after excluding 528 pairs at or after the cutoff `2025-01-01 06:00:00 GMT`.

### 12.3 Request Exclusion sensitivity dataset construction

| Dataset | Primary rows | Excluded pairs | Sensitivity rows |
|---|---:|---:|---:|
| 2024 primary matched population (pre-UTC cutoff) | 7,650,989 | 12,102 | 7,638,887 |
| 2025 shared sites | 7,627,383 | 2,086 | 7,625,297 |
| 2025 new sites | 311,563 | 508 | 311,055 |
| **Total** | **15,589,935** | **14,696** | **15,575,239** |

The sensitivity datasets were built and row-count/qualifier checks were verified. This does not mean that a strict UTC Request Exclusion sensitivity model evaluation has been completed; that evaluation is not recorded as completed in this revision.

### 12.4 Qualifier and extreme-value audits

The qualifier frequency/classification summary contains 31,179,870 target/lag qualifier-field occurrences: 28,580,433 blank/no qualifier, 858,318 Informational Only, 1,712,637 QA, and 28,482 Request Exclusion. These are field occurrences, not unique observations or matched pairs. The separate review queue has classification-label inconsistencies for some values; see Section 6.2. The maximum target value in the 2024 extreme-value audit was 1,435.0 µg/m³, associated with qualifier `IT` and method code `636`. The audit does not establish the physical cause of the extreme measurement.

### 12.5 Strict UTC temporal-transfer model results

The strict UTC primary model evaluation is completed. On shared sites, persistence achieved MAE 1.6282, Ridge achieved the best RMSE (4.1852) and R² (0.7546), and HGB had MAE 1.7176, RMSE 5.5656, and R² 0.5661. On new sites, persistence achieved the strongest aggregate results (MAE 1.1366, RMSE 2.6493, R² 0.8483). Concentration-band errors increased substantially at higher PM2.5 concentrations, with only 158 observations in the 500+ µg/m³ shared-site band. Full results are in Section 7.12 and the strict UTC report directory.

### 12.6 Spatial experiment

The spatial experiment used 924 physical sites, with a seed-42 random grouped split of 739 training sites and 185 held-out sites. It contained 6,284,118 training observations and 1,530,264 test observations. HGB achieved MAE 3.7585, RMSE 6.4806, and R² 0.0977, compared with the training-mean baseline MAE 4.0841, RMSE 6.8240, and R² -0.0005. This represents a modest error reduction with limited explained variance. The 185-site site-level results and cross-region proximity audit are detailed in Section 8. A geographically blocked experiment is not established as completed.

### 12.7 Supplementary environmental-data work

The NASA POWER ten-site pilot matched 170,319 of 170,451 EPA records (99.9226%). ERA5 site-grid mapping covered 979 physical sites and 736 grid cells, with mean distance 9.330 km, median 9.555 km, and maximum 17.303 km. Neither source is included in the principal model feature matrices; no predictive benefit is claimed. See Section 9.

### 12.8 Workstream status

| Workstream | Status at 14 December 2026 |
|---|---|
| Source conversion and row-count verification | Completed |
| Method filtering and reconciliation | Completed |
| Method-consistent temporal dataset construction | Completed and verified |
| Request Exclusion sensitivity dataset construction | Completed and verified |
| Qualifier storage/frequency audit | Completed; classification review-queue inconsistency documented |
| Extreme-value qualifier/method investigation | Completed; cause not established |
| 2024 chronological temporal validation | Completed |
| Strict UTC 2024 training dataset construction | Completed and verified |
| Strict UTC 2025 primary temporal-transfer modelling | Completed |
| 2024 spatial modelling workflow | Run; results documented; one random site split |
| Cross-region nearest-site separation audit | Completed for 923 mapped sites; one site unmapped |
| NASA POWER ten-site pilot matching | Completed as supplementary exploratory work |
| ERA5 site-grid mapping | Completed; hourly ERA5 integration not verified |
| Strict UTC 2025 Request Exclusion sensitivity model evaluation | Not recorded as completed |
| Spatial-block validation / repeated site splits / IDW comparator | Not established as completed |
| Supplementary ten-fold LOERO modelling and retained fold/pooled metrics | Completed; structural validation passed |\n| Independent reconciliation of 30 regional prediction Parquet files against reported evaluation populations and metrics | Not completed/verified |
| A06 extreme-error subset analysis | Deferred |
| Final software integration and end-to-end reproducibility review | To be confirmed separately |

Data-quality audits and dataset construction do not, by themselves, establish model quality or operational forecasting readiness. Status statements are limited to the evidence identified above.

---

## 13. Policy Change Control

This policy is the reference document for the current PM2.5 data preparation and modelling workflow.

Any change to the following must be documented with a revision date and explanation:

- measurement-method filtering;
- negative measurement handling;
- qualifier classification or treatment;
- temporal matching;
- physical-site identification;
- feature selection;
- training, validation, or evaluation splits;
- strict UTC boundary handling; and
- sensitivity-analysis rules.

Where a policy change affects an already-generated dataset, the affected dataset must be regenerated and its row counts and quality checks must be verified.

Previous policy versions and backup copies should be retained for traceability, but only the current policy should be presented as the authoritative description of the research workflow.

**Current policy revision:** 20 December 2026 (supplementary regional-experiment status clarification; earlier verified research findings and the 15 December script inventory are retained)

**Revision note (14 December 2026):** Updated the policy with the verified strict UTC temporal-transfer metrics and concentration-band results; corrected the temporal model-training sample description; spatial split sizes, observation-population reconciliation, overall metrics, corrected 185-held-out-site summaries, and cross-region proximity audit; NASA POWER ten-site matching results and ERA5 site-grid mapping results; and explicit completion limitations for regional prediction files, spatial-block validation, and sensitivity model evaluation. The 10 December qualifier classification/review-queue caveat is retained. The 14 December revision does not claim NASA POWER or ERA5 predictors were used in the principal models, does not treat nearest cross-region distance as proof of independence, and does not present unverified regional outputs as evaluated results.

**Current primary matched temporal datasets:** Generated and verified.

**Current Request Exclusion sensitivity datasets:** Generated and verified; strict UTC sensitivity model evaluation not recorded as completed.

**2024 chronological temporal validation:** Completed.

**Strict UTC 2025 primary temporal transfer:** Completed; results and concentration-band metrics are reported in Section 7.12.

**Spatial modelling workflow:** Run; one random grouped site split and its limitations are documented in Section 8.

**NASA POWER / ERA5:** Supplementary pilot matching and site-grid mapping completed; neither source is included in the principal model feature matrices.

**Regional prediction outputs:** Thirty Parquet files are present in the project archive, but their schemas, row populations, and predictive metrics have not been validated for reporting.

**Strict UTC 2025 Request Exclusion sensitivity model evaluation:** Not recorded as completed.


**Supplemental revision note (15 December 2026):** Added a repository script-file inventory based on the user-supplied Windows directory listing. The inventory records file presence only and does not imply that every listed script was executed, validated, or used in the final experiments. Clarified the 2024 Request Exclusion sensitivity dataset label as the primary matched population before the strict UTC cutoff in Sections 7.6 and 12.3. No experimental counts or model results were changed.


**Supplementary regional modelling:** A ten-fold Leave-One-EPA-Region-Out (LOERO) modelling experiment was conducted using 2024 observations across ten EPA regions. Retained reports contain fold-level and pooled metrics for the training-mean baseline, Ridge Regression and HistGradientBoosting. The structural validation report records `PASS` for 7,805,654 observations across 923 physical sites and ten regions; all 923 site identifiers reconcile with the manifest, and all ten folds have zero physical-site overlap between training and held-out regions. The thirty regional prediction Parquet files have not yet been independently reconciled against the reported evaluation populations and metrics. The experiment is supplementary research evidence and is not part of the principal dissertation evaluation.

**Supplemental revision note (20 December 2026):** Clarified the status of the supplementary ten-fold LOERO modelling experiment using retained fold-level and pooled metrics and its structural validation report. Distinguished completed modelling and structural checks from the outstanding independent reconciliation of the thirty regional prediction Parquet files. The supplementary experiment is not included in the principal dissertation evaluation. No principal temporal or spatial model metrics or dataset counts were changed.