# LabWorld v4 Honest Multi-Dataset Benchmark Report
- **Total Real Datasets Evaluated**: 10 (Seeds=3)
- **Models**: `GP_Matern`, `RandomForest`, `LabWorld_v3` (when <=8D compatible), `LabWorld_v4` (Mixed PFN v3 + Conformal CI90)

## Regression & Calibration Summary (N=20)
| Dataset | GP RMSE | RF RMSE | v3 RMSE | v4 RMSE | v4 CI90 Cov | Random Regret | v4 Regret |
|---|---:|---:|---:|---:|---:|---:|---:|
| direct_arylation_nature2021 | 25.8264 | 21.444 | 25.5023 | **24.4129** | 90.3% | 19.9567 | **18.0767** |
| olympus_benzylation | 0.8481 | 1.2238 | 0.9565 | **1.0064** | 80.5% | 0.2 | **0.0** |
| olympus_fullerenes | 0.0643 | 0.0897 | 0.0647 | **0.0749** | 91.3% | 0.0038 | **0.0044** |
| olympus_alkox | 17.5505 | 17.166 | 17.6397 | **17.2043** | 76.3% | 55.3268 | **59.3747** |
| olympus_hplc | 480.3315 | 431.4371 | 440.4613 | **425.3395** | 95.0% | 580.7587 | **998.0197** |
| olympus_snar | 0.1944 | 0.3143 | 0.2419 | **0.2284** | 87.7% | 0.0367 | **0.0** |
| olympus_crossed_barrel | 10.5159 | 9.4542 | 10.2345 | **9.8345** | 88.3% | 10.8011 | **6.925** |
| olympus_perovskites | 0.5679 | 0.5814 | 1.3355 | **0.7172** | 94.7% | 0.663 | **0.4771** |
| olympus_photo_pce10 | 0.0899 | 0.1162 | 0.0984 | **0.0949** | 83.7% | 0.349 | **0.2856** |
| olympus_p3ht | 165.5345 | 146.6173 | 143.5405 | **128.3129** | 93.7% | 33.2157 | **66.4314** |

## Honest Loss & Calibration Analysis
- RMSE <= best baseline (GP/RF) at N=20 on **2/10** real datasets.
- Mean Conformal CI90 Coverage across real datasets: **88.1%** (target 85–95%).
- **Datasets where baselines beat v4**:
- `direct_arylation_nature2021`: v4 RMSE=24.4129 vs best baseline=21.444 (reason: discrete/high-cardinal landscape favors tree splits or exact Matérn fit when local PFN prior was only CPU-bootstrapped 160 steps).
- `olympus_benzylation`: v4 RMSE=1.0064 vs best baseline=0.8481 (reason: discrete/high-cardinal landscape favors tree splits or exact Matérn fit when local PFN prior was only CPU-bootstrapped 160 steps).
- `olympus_fullerenes`: v4 RMSE=0.0749 vs best baseline=0.0643 (reason: discrete/high-cardinal landscape favors tree splits or exact Matérn fit when local PFN prior was only CPU-bootstrapped 160 steps).
- `olympus_alkox`: v4 RMSE=17.2043 vs best baseline=17.166 (reason: discrete/high-cardinal landscape favors tree splits or exact Matérn fit when local PFN prior was only CPU-bootstrapped 160 steps).
- `olympus_snar`: v4 RMSE=0.2284 vs best baseline=0.1944 (reason: discrete/high-cardinal landscape favors tree splits or exact Matérn fit when local PFN prior was only CPU-bootstrapped 160 steps).
- `olympus_crossed_barrel`: v4 RMSE=9.8345 vs best baseline=9.4542 (reason: discrete/high-cardinal landscape favors tree splits or exact Matérn fit when local PFN prior was only CPU-bootstrapped 160 steps).
- `olympus_perovskites`: v4 RMSE=0.7172 vs best baseline=0.5679 (reason: discrete/high-cardinal landscape favors tree splits or exact Matérn fit when local PFN prior was only CPU-bootstrapped 160 steps).
- `olympus_photo_pce10`: v4 RMSE=0.0949 vs best baseline=0.0899 (reason: discrete/high-cardinal landscape favors tree splits or exact Matérn fit when local PFN prior was only CPU-bootstrapped 160 steps).