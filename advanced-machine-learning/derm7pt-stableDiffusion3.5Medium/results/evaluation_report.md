# Evaluation Report — Derm7pt 7-Point Score Regression (SD 3.5 Medium)

- **Bootstrap Resamples:** 2000 (95% percentile CI, seed=42)
- **Best Model on Test Set (lowest raw MAE):** `Block 5`

## 1. Test Set Performance (Raw Predictions, 95% Bootstrap CI)

| Model | MAE (95% CI) | RMSE (95% CI) | $R^2$ (95% CI) | Spearman $\rho$ (95% CI) | Pearson $r$ (95% CI) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| MeanBaseline | 1.8440 [1.7146, 1.9816] | 2.2859 [2.1105, 2.4695] | -0.0058 [-0.0296, -0.0000] | n/a | n/a |
| Block 5 | 1.4570 [1.3362, 1.5808] | 1.9414 [1.7707, 2.1097] | 0.2745 [0.1830, 0.3594] | 0.5295 [0.4508, 0.6027] | 0.5539 [0.4857, 0.6221] |
| Block 12 | 1.5010 [1.3848, 1.6277] | 1.9861 [1.8281, 2.1496] | 0.2407 [0.1305, 0.3349] | 0.4788 [0.3902, 0.5574] | 0.5323 [0.4534, 0.6047] |
| Block 23 | 1.5700 [1.4409, 1.7028] | 2.0828 [1.9087, 2.2620] | 0.1650 [0.0475, 0.2719] | 0.4408 [0.3492, 0.5283] | 0.4765 [0.3887, 0.5591] |

## 2. Test Set Performance (Clipped to [0, 10], 95% Bootstrap CI)

| Model | MAE (95% CI) | RMSE (95% CI) | $R^2$ (95% CI) | Spearman $\rho$ (95% CI) | Pearson $r$ (95% CI) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| MeanBaseline | 1.8440 [1.7146, 1.9816] | 2.2859 [2.1105, 2.4695] | -0.0058 [-0.0296, -0.0000] | n/a | n/a |
| Block 5 | 1.4327 [1.3094, 1.5570] | 1.9289 [1.7570, 2.0954] | 0.2838 [0.1932, 0.3686] | 0.5300 [0.4510, 0.6037] | 0.5566 [0.4869, 0.6266] |
| Block 12 | 1.4641 [1.3437, 1.5947] | 1.9677 [1.8105, 2.1294] | 0.2547 [0.1468, 0.3468] | 0.4785 [0.3894, 0.5580] | 0.5352 [0.4547, 0.6089] |
| Block 23 | 1.5374 [1.4090, 1.6687] | 2.0540 [1.8842, 2.2330] | 0.1879 [0.0743, 0.2890] | 0.4423 [0.3526, 0.5288] | 0.4856 [0.3987, 0.5678] |

## 3. Paired Bootstrap Significance Tests (Test Set, Raw: Block 5 vs. Others)

| Comparison | Metric | Diff (A - B) | 95% CI of Diff | Two-sided p-value | Significant (95%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Block 5 vs MeanBaseline | MAE | -0.3871 | [-0.5099, -0.2664] | 0.0010 | Yes |
| Block 5 vs MeanBaseline | RMSE | -0.3445 | [-0.4813, -0.2174] | 0.0010 | Yes |
| Block 5 vs Block 12 | MAE | -0.0440 | [-0.1208, +0.0263] | 0.2099 | No |
| Block 5 vs Block 12 | RMSE | -0.0447 | [-0.1334, +0.0349] | 0.2419 | No |
| Block 5 vs Block 23 | MAE | -0.1130 | [-0.1937, -0.0379] | 0.0060 | Yes |
| Block 5 vs Block 23 | RMSE | -0.1414 | [-0.2355, -0.0561] | 0.0020 | Yes |

## 4. Clinical Risk Subgroup Analysis (Test Set, Raw Predictions)

| Model | Subgroup | N | MAE | RMSE | Mean Residual ($\hat{y} - y$) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| MeanBaseline | Low Risk (score < 3) | 246 | 1.3408 | 1.5767 | +1.3408 |
| MeanBaseline | High Risk (score >= 3) | 149 | 2.6750 | 3.1221 | -2.6750 |
| Block 5 | Low Risk (score < 3) | 246 | 1.0342 | 1.3693 | +0.6064 |
| Block 5 | High Risk (score >= 3) | 149 | 2.1550 | 2.6259 | -1.9327 |
| Block 12 | Low Risk (score < 3) | 246 | 1.0934 | 1.3911 | +0.5988 |
| Block 12 | High Risk (score >= 3) | 149 | 2.1738 | 2.6948 | -2.0138 |
| Block 23 | Low Risk (score < 3) | 246 | 1.1403 | 1.4950 | +0.6106 |
| Block 23 | High Risk (score >= 3) | 149 | 2.2794 | 2.7946 | -2.1470 |
