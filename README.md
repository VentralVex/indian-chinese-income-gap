# The Indian–Chinese American income gap (2024 ACS)

Replication code for an analysis of the income gap between Indian-Americans and Chinese-Americans
in the 2024 American Community Survey, using IPUMS USA microdata. One script, `analysis.py`,
produces every table and figure in `Figures/`.

## Replicate

1. **Get the data.** IPUMS terms do not allow redistributing extracts, so the data are not in
   this repository. Create a free account at <https://usa.ipums.org> and request an extract with:
   - **Sample:** 2024 ACS (1-year)
   - **Variables:** `NUMPREC`, `GQ`, `HHINCOME`, `PERWT`, `FAMSIZE`, `SEX`, `RACE`, `HISPAN`, `BPL`,
     `CITIZEN`, `EDUC`, `EMPSTAT`, `IND`, `INCTOT`, plus the defaults IPUMS adds automatically
     (`YEAR`, `SAMPLE`, `SERIAL`, `CBSERIAL`, `HHWT`, `CLUSTER`, `PUMA`, `STRATA`, `PERNUM`).
     Detailed codes (`RACED`, `HISPAND`, `BPLD`, `EDUCD`, `EMPSTATD`) come with the general ones.
   - **Data format:** CSV
2. Save the extract as `Data/usa_00008.csv.gz`. If yours has a different number, rename it or
   change the `pd.read_csv` line near the top of `analysis.py`.
3. Install the dependencies and run:
   ```
   pip install -r requirements.txt
   python3 analysis.py
   ```
   A run takes about 4 minutes; nearly all of it is the median regressions for figures 7–8.
   It writes the figures to `Figures/` and a cleaned Chinese/Indian file to
   `Data/acs2024_chinese_indian_clean.csv.gz`. Tested with Python 3.9.6.

## Outputs

| File | Contents |
|---|---|
| `table0_sample_flow` | Observations dropped (group quarters, under 16) |
| `table1_summary_stats` | Weighted means with PUMA-clustered SEs, by group and US-born status |
| `table2_regressions` | Household and individual income regressions (WLS, PUMA-clustered SEs) |
| `table3_decomposition` | Oaxaca-Blinder share of the gap explained by combinations of controls |
| `*_excl_taiwanese` | Tables 2–3 with Chinese = RACED 400 only |
| `fig1`–`fig6` | Industry pies, income/household-size distributions, PUMA-level gaps, income by industry and education |
| `fig7_median_gap_ci` | Median individual-income gap, raw and with controls, 95% CIs |
| `fig8_median_gap_ci_by_group` | Indian-American median gap vs. other racial/ethnic groups, raw and controlled |

Every figure and table has notes in the image describing the sample and method.

## Definitions

- **Indian-American:** `RACED` 610. **Chinese-American:** `RACED` 400, 410, 420 (includes Taiwanese).
- **PUMA:** `STRATA` (unique across states). It is used for clustering and fixed effects.
- **Individual income:** `INCTOT` for the employed (`EMPSTAT` = 1).
- **Survey weights:** all estimates use `PERWT`.
- **Figure 8 subsampling:** groups with more than 150,000 employed observations are represented by a
  fixed random subsample (seed 0), with weights rescaled, so results are exactly reproducible.

## Data citation

Ruggles, S., Flood, S., Sobek, M., Backman, D., Cooper, G., Rivera Drew, J. A., Richards, S., Rogers, R., Schroeder, J., & Williams, K. C. W. (2025). IPUMS USA: Version 16.0 [dataset]. Minneapolis, MN: IPUMS. https://doi.org/10.18128/D010.V16.0
