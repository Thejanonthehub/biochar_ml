# Phase 2 report - bridging model (Phase 1 + open rare-earth and acid-biochar data)

Backend: catboost. Hyperparameters from Phase 1 search. Pooled data: 2364 rows (jaffari_HMI 1024, mendeley_PbCd 612, sun_U_acid_biochar 509, washu_kaolinite 219); each source has the same total weight. All scores on log10(uptake, mmol/g).

## A. Leave-one-REE-out on kaolinite (a rare earth the model has never seen)
| held_out_REE   | model                                  |   R2_log |   RMSE_log |   spearman |   median_factor_error |   bias_log |   n |
|:---------------|:---------------------------------------|---------:|-----------:|-----------:|----------------------:|-----------:|----:|
| Dy             | Phase 1+2 pooled, with ion descriptors |    0.939 |      0.123 |      0.979 |                 1.138 |     -0.009 |  71 |
| Dy             | Phase 1+2 pooled, no ion descriptors   |    0.927 |      0.134 |      0.979 |                 1.154 |     -0.027 |  71 |
| Dy             | kaolinite only (other 2 REEs)          |    0.947 |      0.114 |      0.982 |                 1.134 |     -0.015 |  71 |
| Dy             | Phase 1 only (no Phase 2 data)         |   -1.231 |      0.741 |      0.913 |                 4.983 |      0.653 |  71 |
| Dy             | naive: median of other REEs            |   -0.061 |      0.511 |    nan     |                 2.161 |     -0.123 |  71 |
| Nd             | Phase 1+2 pooled, with ion descriptors |    0.78  |      0.207 |      0.941 |                 1.488 |      0.164 |  79 |
| Nd             | Phase 1+2 pooled, no ion descriptors   |    0.895 |      0.143 |      0.942 |                 1.203 |      0.016 |  79 |
| Nd             | kaolinite only (other 2 REEs)          |    0.921 |      0.124 |      0.959 |                 1.132 |      0.026 |  79 |
| Nd             | Phase 1 only (no Phase 2 data)         |   -1.775 |      0.734 |      0.899 |                 4.499 |      0.677 |  79 |
| Nd             | naive: median of other REEs            |   -0.036 |      0.449 |    nan     |                 2.156 |     -0.084 |  79 |
| Yb             | Phase 1+2 pooled, with ion descriptors |    0.915 |      0.149 |      0.98  |                 1.15  |     -0     |  69 |
| Yb             | Phase 1+2 pooled, no ion descriptors   |    0.911 |      0.152 |      0.984 |                 1.137 |     -0.01  |  69 |
| Yb             | kaolinite only (other 2 REEs)          |    0.925 |      0.14  |      0.977 |                 1.121 |     -0.016 |  69 |
| Yb             | Phase 1 only (no Phase 2 data)         |   -0.907 |      0.704 |      0.927 |                 4.529 |      0.616 |  69 |
| Yb             | naive: median of other REEs            |   -0.159 |      0.549 |    nan     |                 2.101 |     -0.203 |  69 |

- Ion descriptors (charge, radius, electronegativity, hydrolysis constant) gave a real improvement (>= 5 % smaller error) for 0 of 3 hidden REEs and made 1 worse.
- Compared with a model trained on the other two REEs on kaolinite only, the pooled model was better for 0 and worse for 1 of 3.
- For Nd (your target): pooled model error factor 1.49; kaolinite-only 1.13; Phase 1 alone 4.50; naive 2.16.
- Phase 1 alone (no rare-earth data) was far worse than the pooled model on every hidden REE: the absolute level and pH position for 3+ ions only come from Phase 2.
- Caution: with only 3 REEs on 1 mineral, 'leave one out' asks the model to extrapolate from 2 points. Nd is the largest of the three ions, so hiding Nd is the hardest case (true extrapolation).

## B. New acid-modified biochar (Sun et al., U(VI), leave-biochar-out)
| trained_on                    |   R2_log |   RMSE_log |   spearman |   median_factor_error |   bias_log |   n |
|:------------------------------|---------:|-----------:|-----------:|----------------------:|-----------:|----:|
| Sun only                      |    0.813 |      0.258 |      0.899 |                 1.468 |      -0.01 | 509 |
| Sun + Phase 1                 |    0.846 |      0.234 |      0.918 |                 1.379 |      -0.04 | 509 |
| Sun + Phase 1 + kaolinite REE |    0.862 |      0.221 |      0.917 |                 1.358 |      -0.04 | 509 |

- Adding Phase 1 to the Sun data: helped (-6 % change in typical error; 5 % or more counts as real).
- Adding the kaolinite REE data on top: no real difference (-2 % change in typical error; 5 % or more counts as real).

## C. Does Phase 2 harm Phase 1? (leave-biochar-out on Phase 1 biochars)
| trained_on        |   R2_log |   RMSE_log |   spearman |   median_factor_error |   bias_log |    n |
|:------------------|---------:|-----------:|-----------:|----------------------:|-----------:|-----:|
| Phase 1 only      |    0.758 |      0.235 |      0.797 |                 1.472 |     -0.028 | 1636 |
| Phase 1 + Phase 2 |    0.716 |      0.254 |      0.765 |                 1.546 |     -0.007 | 1636 |

- Effect of adding Phase 2 on the Phase 1 predictions: no real difference (+5 % change in typical error; 5 % or more counts as real).

## Permutation importance (pooled)
|                      |   mean |change log10| |
|:---------------------|----------------------:|
| co_ree_mmol_L        |                0.0046 |
| ionic_strength_M     |                0.0073 |
| adsorbent_is_mineral |                0.0094 |
| acid_conc_M          |                0.01   |
| ads_temp_C           |                0.0108 |
| ion_charge           |                0.0129 |
| ph_pzc               |                0.0133 |
| electronegativity    |                0.0173 |
| activation_time_h    |                0.0248 |
| activation_temp_C    |                0.0258 |
| o_c_atomic           |                0.0308 |
| pyrolysis_temp_C     |                0.0392 |
| h_c_atomic           |                0.041  |
| ionic_radius_A       |                0.0467 |
| hydrolysis_logK1     |                0.0569 |
| pyrolysis_time_min   |                0.0586 |
| sbet_m2_g            |                0.0643 |
| contact_time_min     |                0.0666 |
| ph                   |                0.1275 |
| dose_g_L             |                0.2401 |
| c0_mmol_L            |                0.4605 |

Caution: features filled for only ONE source (activation time/temperature and pHpzc: Sun only; ionic strength: kaolinite only) can act as a 'which dataset is this' label rather than as chemistry. High importance for them is not proof of a real effect.

## 95 % prediction interval
Raw quantile coverage (leave-material-out): 61%; conformal offset 0.569 log10 units applied in the saved model.

## What this means
- Phase 2 gives the model its first rare-earth (3+) data, so it now has a pH-edge shape and an uptake level for Nd-like ions, and acid-modified biochars teach it how acid concentration, O/C, pHpzc and surface area relate to uptake.
- What Phase 2 CANNOT give: rare earths ON biochar. In the pooled data, every 3+ ion is on a mineral and every biochar row has a 2+ ion, so 'trivalent' and 'mineral' are mixed up. The model cannot yet separate them; fig_preview_NdPr_on_acid_biochar.png is an untested extrapolation.
- Keep-or-drop decision (Phase 3): when your Nd/Pr data exists, fine-tune (a) from the Phase 1 model and (b) from this Phase 2 model, and score both by leave-biochar-out on YOUR biochars. Keep Phase 2 only if (b) is at least 5 % better.
- Goethite data (doi:10.7936/6rxs-103702) would add a second mineral with Nd/Dy/Yb, which helps the model separate 'mineral type' from 'rare earth' effects.