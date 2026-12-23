# Evaluation Report — Derm7pt 7-Point Score Regression (SD 3.5 Medium)

- **Bootstrap Resamples:** 2000 (95% percentile CI, seed=42)
- **Best Model on Test Set (lowest raw MAE):** `Block 5`

## 1. Test Set Performance (Raw Predictions, 95% Bootstrap CI)

| Model | MAE (95% CI) | RMSE (95% CI) | $R^2$ (95% CI) | Spearman $\rho$ (95% CI) | Pearson $r$ (95% CI) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| MeanBaseline | 1.8440 [1.7146, 1.9816] | 2.2859 [2.1105, 2.4695] | -0.0058 [-0.0296, -0.0000] | n/a | n/a |
| Block 5 | 1.4598 [1.3389, 1.5831] | 1.9316 [1.7683, 2.0940] | 0.2818 [0.1828, 0.3705] | 0.5397 [0.4621, 0.6135] | 0.5614 [0.4941, 0.6286] |
| Block 12 | 1.4854 [1.3687, 1.6052] | 1.9322 [1.7785, 2.0881] | 0.2813 [0.1860, 0.3648] | 0.5120 [0.4315, 0.5882] | 0.5500 [0.4788, 0.6183] |
| Block 23 | 1.5177 [1.3997, 1.6409] | 1.9777 [1.8171, 2.1478] | 0.2471 [0.1446, 0.3387] | 0.4685 [0.3823, 0.5457] | 0.5188 [0.4390, 0.5942] |

## 2. Test Set Performance (Clipped to [0, 10], 95% Bootstrap CI)

| Model | MAE (95% CI) | RMSE (95% CI) | $R^2$ (95% CI) | Spearman $\rho$ (95% CI) | Pearson $r$ (95% CI) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| MeanBaseline | 1.8440 [1.7146, 1.9816] | 2.2859 [2.1105, 2.4695] | -0.0058 [-0.0296, -0.0000] | n/a | n/a |
| Block 5 | 1.4265 [1.3031, 1.5486] | 1.9153 [1.7533, 2.0777] | 0.2939 [0.1975, 0.3817] | 0.5411 [0.4637, 0.6154] | 0.5639 [0.4947, 0.6317] |
| Block 12 | 1.4524 [1.3379, 1.5737] | 1.9130 [1.7600, 2.0699] | 0.2956 [0.2033, 0.3794] | 0.5131 [0.4319, 0.5897] | 0.5560 [0.4848, 0.6251] |
| Block 23 | 1.5032 [1.3836, 1.6276] | 1.9685 [1.8078, 2.1364] | 0.2541 [0.1537, 0.3440] | 0.4685 [0.3829, 0.5453] | 0.5218 [0.4413, 0.5972] |

## 3. Paired Bootstrap Significance Tests (Test Set, Raw: Block 5 vs. Others)

| Comparison | Metric | Diff (A - B) | 95% CI of Diff | Two-sided p-value | Significant (95%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Block 5 vs MeanBaseline | MAE | -0.3842 | [-0.5177, -0.2565] | 0.0010 | Yes |
| Block 5 vs MeanBaseline | RMSE | -0.3543 | [-0.4986, -0.2141] | 0.0010 | Yes |
| Block 5 vs Block 12 | MAE | -0.0256 | [-0.0950, +0.0415] | 0.4448 | No |
| Block 5 vs Block 12 | RMSE | -0.0007 | [-0.0774, +0.0751] | 0.9595 | No |
| Block 5 vs Block 23 | MAE | -0.0578 | [-0.1424, +0.0244] | 0.1859 | No |
| Block 5 vs Block 23 | RMSE | -0.0461 | [-0.1436, +0.0497] | 0.3388 | No |

## 4. Clinical Risk Subgroup Analysis (Test Set, Raw Predictions)

| Model | Subgroup | N | MAE | RMSE | Mean Residual ($\hat{y} - y$) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| MeanBaseline | Low Risk (score < 3) | 246 | 1.3408 | 1.5767 | +1.3408 |
| MeanBaseline | High Risk (score >= 3) | 149 | 2.6750 | 3.1221 | -2.6750 |
| Block 5 | Low Risk (score < 3) | 246 | 1.1046 | 1.4631 | +0.6193 |
| Block 5 | High Risk (score >= 3) | 149 | 2.0464 | 2.5213 | -1.7546 |
| Block 12 | Low Risk (score < 3) | 246 | 1.1543 | 1.4537 | +0.7021 |
| Block 12 | High Risk (score >= 3) | 149 | 2.0321 | 2.5315 | -1.8446 |
| Block 23 | Low Risk (score < 3) | 246 | 1.1823 | 1.5012 | +0.7721 |
| Block 23 | High Risk (score >= 3) | 149 | 2.0714 | 2.5785 | -1.8977 |
