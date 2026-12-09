# FD001 initial benchmark — 2026-12-09

Source: [GitHub Actions run 48327456290](https://github.com/Joseph9464/AeroOpt-AI/actions/runs/48327456290), head commit `0ecbfd6229bd820227554afac1987c8bec2db5f7`. All workflow steps succeeded; four targeted tests passed. The archive was acquired from Zenodo record 15346912 and matched the published MD5 `79a22f36e80606c69d0e9e4da5bb2b7a`. Observed archive SHA-256: `74bef434a34db25c7bf72e668ea4cd52afe5f2cf8e44367c55a82bfd91a5a34f`.

The dataset is NASA C-MAPSS simulated turbofan degradation, not measurements from an operational aircraft fleet. FD001 contains 100 development and 100 official test engines. The development engines were split 60/20/20 for model fitting, validation and calibration, with one pseudo-truncated observation per validation/calibration engine.

| Model | Validation MAE | Test MAE | Test RMSE | Test R² | NASA score |
|---|---:|---:|---:|---:|---:|
| Constant | 28.65 | 38.40 | 48.75 | -0.376 | 136425.04 |
| Ridge | 32.37 | 25.03 | 30.37 | 0.466 | 5461.50 |
| Random forest | 30.67 | 19.39 | 27.00 | 0.578 | 7031.93 |
| Gradient boosting | 30.37 | 18.16 | 24.94 | 0.640 | 4792.17 |

The validation rule selected the constant model. Gradient boosting has the lowest observed test MAE and RMSE, but was not the selected model; choosing it based on this test would introduce test-set selection bias. The 52.7% MAE reduction relative to the constant baseline is descriptive, not a prospective selected-model result.

Quantile boosting with split conformal calibration produced 99% empirical coverage at a nominal 90% target, no observed lower-bound violations among 100 test engines, and a mean interval width of 109.97 cycles. Calibration radius: 16.007 cycles. Wide intervals and the pseudo-truncation mismatch limit operational usefulness. Zero observed lower-bound violations do not establish safety.

Next: improve development-only validation with engine-grouped folds and multiple predetermined truncation positions, examine age-only and sensor-based baselines, and improve interval sharpness with independent calibration. FD001 test outcomes are now known; subsequent FD001 comparisons must be labeled exploratory. Freeze the revised protocol before external evaluation on another suitable subset or untouched data. No claim of production readiness or real-world failure prevention.

[Run artifacts (30-day retention)](https://github.com/Joseph9464/AeroOpt-AI/actions/runs/48327456290/artifacts/16297526223)
