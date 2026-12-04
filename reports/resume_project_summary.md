# Resume and interview material

## English resume entry

Built a reporting-aware weekly crime forecasting pipeline from 2.69M Austin incident records, validated 2020 Census geography, and evaluated statistical, tree and PyTorch models on 125,424 held-out CBG-weeks. XGBoost reduced MAE by 2.4% versus the strongest historical baseline. Used expanding quarterly refits and a paired block bootstrap to quantify forecast uncertainty.

## 中文简历条目

基于 269 万条奥斯汀警方事件记录构建周度犯罪数量预测流程，验证 2020 年人口普查街区组地理编码，并按报案日期和 180 天标签成熟期防止时间泄漏。在 125,424 个测试街区组周上比较统计模型、树模型和 PyTorch 神经网络。XGBoost 的 MAE 较最强历史基线降低 2.4%，并采用配对区块自助法量化模型差异的不确定性。

## 30-second introduction

I built a weekly forecasting pipeline for four reported crime categories across Austin Census Block Groups. The main challenge was reconstructing what a forecaster could know each Monday, since some incidents are reported much later. I validated the geography, enforced a 180-day label gate, and compared statistical, tree and neural models on the same 125,424 forecasts. XGBoost beat the strongest historical baseline by 2.4% in MAE. The neural MAE difference from XGBoost was small, and its paired confidence interval included zero.

## 90-second introduction

This project started with a 2.69-million-row Austin Police Department extract. I converted validated identifiers to 2020 Census Block Group GEOIDs and built Monday–Sunday counts for theft, burglary, auto theft and robbery. I treated reporting delay as part of the forecasting problem. For each Monday, the historical feature window used only reports dated before that origin. For each quarterly refit, the training set admitted only labels whose 180-day reporting window had closed.

I compared four historical benchmarks, Poisson regression, a Poisson-split random forest, XGBoost, and two PyTorch architectures on the same future observations. XGBoost had MAE 0.8134 and led on RMSE and Poisson deviance. The MLP reached MAE 0.8113, but a paired 13-week bootstrap found the difference uncertain. A fixed-setting XGBoost comparison showed a clear practical benefit from longer histories. Extending the maximum lookback from four to 52 weeks lowered MAE from 0.8857 to 0.8130. The research also tested geographic and reporting-maturity choices. The results apply to recorded incidents in this study area and period, with uncertainty about historical revisions and individual locations inside cross-boundary CBGs.

## Five interview questions

1. **How did you prevent time leakage?** I used two separate clocks. Occurred Date determined which week an incident belonged to. Report Date determined when the event could contribute to a feature. A separate maturity timestamp determined when its target label could enter a quarterly fit.
2. **Why use quarterly refits?** Forecast users can update a model as newly matured outcomes become available. Expanding quarterly fits approximate that workflow and use identical fit dates and test observations for each trained method.
3. **Why use a paired block bootstrap?** The models predict the same CBG-weeks. Resampling contiguous weeks preserves paired forecast errors and keeps each week's spatial vector together. The geographic sensitivity also resamples approximately five-kilometer cells.
4. **What did Poisson NLL add?** It models a positive mean on the count scale and emphasizes errors through the likelihood. On the primary test it improved CNN MAE relative to CNN–MSE. MLP–MSE had the lower MLP MAE, while MLP–Poisson had the lower MLP RMSE and deviance.
5. **What would you change before operational use?** I would obtain versioned data snapshots, audit geographic and temporal coverage, validate forecast calibration, and repeat testing on a later unseen period. The current forecasts estimate reported counts, so differences in reporting and geography can affect errors.

[Final research report](final_project_report.md) · [Final model metrics](../results/metrics/final_model_comparison.csv)
