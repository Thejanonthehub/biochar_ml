# Phase 1 dataset - metal cations on biochar

**1636 rows, 38 distinct biochars, metals: Ba, Cd, Co, Pb, Sr**

|                         |   rows |   biochars |   qe_min_mg_g |   qe_max_mg_g |
|:------------------------|-------:|-----------:|--------------:|--------------:|
| ('jaffari_HMI', 'Ba')   |    156 |          2 |          0.67 |         11.78 |
| ('jaffari_HMI', 'Co')   |    150 |          2 |          0.7  |          7.44 |
| ('jaffari_HMI', 'Sr')   |    718 |          9 |          0.02 |        103.2  |
| ('mendeley_PbCd', 'Cd') |    209 |         17 |          0.82 |        397.98 |
| ('mendeley_PbCd', 'Pb') |    403 |         18 |          0.1  |        146.9  |

## Rows excluded (all listed in data/processed/phase1_excluded_rows.csv)

|                                                                              |   rows |
|:-----------------------------------------------------------------------------|-------:|
| ('jaffari_HMI', 'anion or non-metal target (I, Cr(VI), Mn(VII))')            |    317 |
| ('jaffari_HMI', 'background electrolyte or DOM added (not in schema)')       |     65 |
| ('jaffari_HMI', 'pH above hydroxide precipitation limit')                    |    112 |
| ('mendeley_PbCd', 'Ce and removal % disagree (internally inconsistent row)') |     15 |
| ('mendeley_PbCd', 'blank row or mean/SD summary row')                        |     65 |
| ('mendeley_PbCd', 'computed qe > 2x the max reported qe of this biochar')    |     17 |
| ('mendeley_PbCd', 'pH above hydroxide precipitation limit')                  |      6 |
| ('mendeley_PbCd', 'zero/negative uptake')                                    |      1 |

## Feature coverage

|                      |   % rows filled |
|:---------------------|----------------:|
| pyrolysis_temp_C     |              99 |
| pyrolysis_time_min   |              99 |
| acid_conc_M          |              37 |
| activation_time_h    |               0 |
| activation_temp_C    |               0 |
| activation_s_l_g_mL  |               0 |
| sbet_m2_g            |             100 |
| o_c_atomic           |              96 |
| h_c_atomic           |              95 |
| ph_pzc               |               0 |
| adsorbent_is_mineral |             100 |
| c0_mmol_L            |             100 |
| ph                   |             100 |
| dose_g_L             |             100 |
| contact_time_min     |             100 |
| ads_temp_C           |             100 |
| ionic_strength_M     |               0 |
| co_ree_mmol_L        |             100 |
| ion_charge           |             100 |
| ionic_radius_A       |             100 |
| electronegativity    |             100 |
| hydrolysis_logK1     |             100 |

## Notes
- Atomic O/C and H/C are recomputed from wt% for all sources (Jaffari's columns are mass ratios).
- Mendeley pyrolysis time has no unit in the source; assumed hours.
- Mendeley biochar H > 8 wt% (physically implausible) is blanked, so H/C is missing for those rows.
- Fe(III) rows were all measured at pH 7, where Fe(OH)3 precipitates: excluded. Phase 1 therefore contains only divalent cations; trivalent behaviour (Nd3+, Pr3+) must come from Phase 2.
- Activation fields and pHpzc are empty in Phase 1 (pristine chars, not reported).
- Ion descriptors are approximate literature values: data/reference/ree_descriptors.csv.