# Phase 2 dataset - rare earths on kaolinite + U(VI) on acid-modified biochar

**728 rows: sun_U_acid_biochar 509, washu_kaolinite 219**

|                             |   rows |   materials |   pH_min |   pH_max |   qe_min_mmol_g |   qe_max_mmol_g |
|:----------------------------|-------:|------------:|---------:|---------:|----------------:|----------------:|
| ('sun_U_acid_biochar', 'U') |    509 |          24 |      1   |     7    |          0.0034 |          4.3272 |
| ('washu_kaolinite', 'Dy')   |     71 |           1 |      3.1 |     8.45 |          0.0006 |          0.1136 |
| ('washu_kaolinite', 'Nd')   |     79 |           1 |      2.9 |     7.65 |          0.0006 |          0.0594 |
| ('washu_kaolinite', 'Yb')   |     69 |           1 |      3   |     8.45 |          0.0005 |          0.0961 |

## Rows excluded (all listed in data/processed/phase2_excluded_rows.csv)

|                                                                                                    |   rows |
|:---------------------------------------------------------------------------------------------------|-------:|
| ('sun_U_acid_biochar', 'composite adsorbent (uptake dominated by the added phase)')                |     42 |
| ('sun_U_acid_biochar', 'pH above hydroxide precipitation limit')                                   |     25 |
| ('sun_U_acid_biochar', 'qe > C0/dose (more than 100 % removal)')                                   |     13 |
| ('washu_kaolinite', '% adsorbed smaller than its own uncertainty (not distinguishable from zero)') |     27 |
| ('washu_kaolinite', 'CO2-free atmosphere (open lab beakers are not CO2-free)')                     |     29 |
| ('washu_kaolinite', 'CaCl2 background (competing Ca2+, not in schema)')                            |     36 |
| ('washu_kaolinite', "authors' solubility calculation predicts REE precipitation")                  |     45 |
| ('washu_kaolinite', 'citrate added (organic ligand, not in schema)')                               |     26 |
| ('washu_kaolinite', 'oxalate added (organic ligand, not in schema)')                               |     24 |

## Feature coverage

|                      |   % rows filled |
|:---------------------|----------------:|
| pyrolysis_temp_C     |              70 |
| pyrolysis_time_min   |              70 |
| acid_conc_M          |             100 |
| activation_time_h    |              70 |
| activation_temp_C    |              70 |
| activation_s_l_g_mL  |               0 |
| sbet_m2_g            |             100 |
| o_c_atomic           |              70 |
| h_c_atomic           |               0 |
| ph_pzc               |              70 |
| adsorbent_is_mineral |             100 |
| c0_mmol_L            |             100 |
| ph                   |             100 |
| dose_g_L             |             100 |
| contact_time_min     |              30 |
| ads_temp_C           |             100 |
| ionic_strength_M     |              30 |
| co_ree_mmol_L        |             100 |
| ion_charge           |             100 |
| ionic_radius_A       |             100 |
| electronegativity    |             100 |
| hydrolysis_logK1     |             100 |

## Notes
- Kaolinite uptake (qe) = % adsorbed x total REE / solid loading (0.2 g/L). Checked against the authors' Kd values: median ratio ~1.0; rows that differ by > 1.5x are flagged in the 'flags' column.
- Kaolinite fixed conditions from the readme: 0.2 g/L, 24 h, open to air. Temperature 'room temperature' is entered as 22 C (assumption). KGa-2 surface area 23.5 m2/g (Clay Minerals Society).
- Kaolinite precipitation: the authors' own solubility flag is used instead of the generic pH limit.
- Kaolinite rows with citrate, oxalate, CaCl2 or CO2-free air were dropped (no matching inputs in your experiments). Rows in a 1-100 mM NaCl background are kept and 'ionic_strength_M' records it.
- Mixed Nd+Dy+Yb batches are kept; 'co_ree_mmol_L' = the two OTHER REEs, approximated as 2x the row's own total concentration.
- Sun et al.: composites (BDC/MoS2-PO4, HA-Fe3O4/BC) removed; acid type codes are undocumented, so only the acid CONCENTRATION is used (acid_conc_M). O/C recomputed as atomic from wt%. The source file is MICE-imputed (some values were filled statistically by the authors). No contact time is given.
- Activation S/L ratio and H/C are empty in Phase 2 (not reported).