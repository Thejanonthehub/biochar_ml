# Phase 1 report - general metal-biochar model

Backend: catboost. Data: 1636 rows, 38 biochars, metals Ba, Cd, Co, Pb, Sr. All scores on log10(uptake, mmol/g).

## A. Leave-biochar-out (new biochar, known metal)
| metal   |   R2_log |   RMSE_log |   spearman |   median_factor_error |   bias_log |    n |
|:--------|---------:|-----------:|-----------:|----------------------:|-----------:|-----:|
| ALL     |    0.769 |      0.229 |      0.805 |                 1.464 |     -0.016 | 1636 |
| Ba      |    0.238 |      0.183 |      0.314 |                 1.511 |     -0.022 |  156 |
| Cd      |    0.912 |      0.185 |      0.887 |                 1.324 |      0.036 |  209 |
| Co      |   -0.597 |      0.28  |     -0.014 |                 1.847 |     -0.034 |  150 |
| Pb      |    0.657 |      0.259 |      0.767 |                 1.382 |     -0.07  |  403 |
| Sr      |    0.789 |      0.22  |      0.824 |                 1.449 |      0.004 |  718 |

## B. Leave-one-metal-out (new metal)
| held_out_metal   | model                   |   R2_log |   RMSE_log |   spearman |   median_factor_error |   bias_log |   n |
|:-----------------|:------------------------|---------:|-----------:|-----------:|----------------------:|-----------:|----:|
| Ba               | with ion descriptors    |    0.876 |      0.074 |      0.956 |                 1.1   |     -0.005 | 156 |
| Ba               | without ion descriptors |    0.841 |      0.084 |      0.944 |                 1.094 |     -0.031 | 156 |
| Ba               | naive baseline (median) |   -2.296 |      0.382 |    nan     |                 2.04  |      0.318 | 156 |
| Cd               | with ion descriptors    |    0.002 |      0.622 |      0.027 |                 2.638 |      0.029 | 209 |
| Cd               | without ion descriptors |    0.01  |      0.62  |      0.081 |                 2.507 |      0.037 | 209 |
| Cd               | naive baseline (median) |   -0.212 |      0.686 |    nan     |                 2.865 |     -0.287 | 209 |
| Co               | with ion descriptors    |    0.736 |      0.114 |      0.948 |                 1.255 |     -0.078 | 150 |
| Co               | without ion descriptors |    0.825 |      0.093 |      0.958 |                 1.192 |     -0.052 | 150 |
| Co               | naive baseline (median) |   -0.205 |      0.243 |    nan     |                 1.414 |      0.1   | 150 |
| Pb               | with ion descriptors    |    0.138 |      0.411 |      0.549 |                 1.982 |     -0.125 | 403 |
| Pb               | without ion descriptors |    0.037 |      0.434 |      0.512 |                 2.042 |     -0.138 | 403 |
| Pb               | naive baseline (median) |   -0.097 |      0.463 |    nan     |                 2.132 |     -0.137 | 403 |
| Sr               | with ion descriptors    |    0.512 |      0.335 |      0.884 |                 1.323 |     -0.124 | 718 |
| Sr               | without ion descriptors |    0.521 |      0.332 |      0.862 |                 1.367 |     -0.089 | 718 |
| Sr               | naive baseline (median) |   -0.093 |      0.502 |    nan     |                 1.569 |     -0.147 | 718 |

Ion descriptors gave a real improvement (>= 5 % smaller error) for 0 of 5 held-out metals and made 2 worse; the rest were unchanged. The model beat the naive baseline for 5 of 5. With only 5 metals, all divalent, the descriptors have too little variation to learn from - this test becomes meaningful once rare earths (3+) are added.

Note: Ba and Co were measured on the same two biochars as part of the Sr data, so for them this test is 'new metal on a known biochar' and looks easier than it is. Pb and Cd (new metal AND new biochars) are the realistic cases.

## C. Leave-one-source-out (new lab)
| trained_on    | tested_on     |   R2_log |   RMSE_log |   spearman |   median_factor_error |   bias_log |    n |
|:--------------|:--------------|---------:|-----------:|-----------:|----------------------:|-----------:|-----:|
| mendeley_PbCd | jaffari_HMI   |    0.174 |      0.401 |      0.645 |                 1.472 |     -0.164 | 1024 |
| jaffari_HMI   | mendeley_PbCd |   -0.12  |      0.548 |      0.354 |                 2.18  |     -0.257 |  612 |

Each source alone does not predict the other well: Phase 1 data alone is not enough to set absolute uptake levels for a new lab/metal. A positive Spearman means part of the TREND carries over.

## Permutation importance
|                    |   mean |change log10| |
|:-------------------|----------------------:|
| ads_temp_C         |                0.0099 |
| ionic_radius_A     |                0.0125 |
| electronegativity  |                0.0126 |
| pyrolysis_temp_C   |                0.0262 |
| hydrolysis_logK1   |                0.0288 |
| contact_time_min   |                0.0456 |
| sbet_m2_g          |                0.0487 |
| h_c_atomic         |                0.0549 |
| o_c_atomic         |                0.0634 |
| pyrolysis_time_min |                0.0955 |
| ph                 |                0.0963 |
| dose_g_L           |                0.1918 |
| c0_mmol_L          |                0.2669 |

Caution: pyrolysis_time_min rank highly but differ systematically between the two labs, so the model may partly be using them to recognise WHICH LAB a row comes from rather than for chemistry. Treat their importance with suspicion until more sources are added.

## 95 % prediction interval
Raw quantile coverage (leave-biochar-out): 41%; conformal offset 0.316 log10 units applied in the saved model.

## How to read this
- R2_log near 1 and a median factor error near 1 are good. A factor error of 2 means a typical prediction is within 2x of the measured value.
- Spearman = whether the model ranks conditions correctly even if the absolute level is off. For transfer to rare earths, a correct ranking (trends) matters most; Phase 2 corrects the level.
- Phase 1 contains only DIVALENT cations (Fe3+ rows had to be excluded), so the ion_charge descriptor is constant here and cannot learn the 2+ vs 3+ difference yet.
- In test C the two sources share no metals, so it combines 'new lab' and 'new metal'.