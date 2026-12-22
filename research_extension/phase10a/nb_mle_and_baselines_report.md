# Phase 10A · 负二项（NB2）自定义 MLE 求解器、统一离散概率评估体系与强概率基线报告

**最终状态：`READY`**。本阶段严格遵循冻结实验协议（主场景 A 603 CBG、180 天成熟标签、2017–2019 12 季扩展窗口、94,671 唯一样本、`occurred <= reported < forecast_origin` 零泄露约束、`2024-07-01+` 严格封存），在 Phase 9 冻结的最强空间-宏观特征集 `S1(W_dist_decay) + M1` 基础上，系统完成了从“点预测均值模型”向“离散概率分布预测体系”的核心基础设施建设与基准建立：

1. **自定义全双精度 NB2 MLE 求解器（[nb_solver.py](file:///D:/pycharm文件/ml_project/01/Austin-Crime-Analytics-release/research_extension/phase10a/nb_solver.py)）**：纯 NumPy/SciPy（`float64`）从零实现 **Observed Newton-Raphson** 与 **Fisher Scoring (IRLS)** 两套二阶核心，并结合 $\theta = \log \alpha$ 精确一/二阶导数 Profile MLE（含 Armijo 回溯线搜索、Cholesky + Levenberg-Marquardt 奇异保护、$\alpha \to 0^+$ 平滑泊松边界退化与分块固定效应加速）。
   - **与 `statsmodels.NegativeBinomial` 精度对照（$\lambda = 0$）**：在合成数据（$N=10,000, p=6$）及 2017Q1/2019Q1 真实犯罪数据（$N=393,156 / 456,471, p=21$）上，两套求解器与官方参考的最大参数误差均控制在 **$10^{-15}\text{–}2.14\times 10^{-10}$**、离散参数误差 **$\le 8.48\times 10^{-10}$**、对数似然误差 **$\le 2.33\times 10^{-10}$**（优于 $10^{-8}$ 严格容差近两个数量级）。
   - **非正则连接函数收敛速率验证**：固定 $\alpha$ 下，Observed Newton 在真实大样本仅需 **6 轮**（Fisher Scoring 需 **14 轮**），联合 Profile MLE 仅需 **20 轮内迭代**（Fisher 需 **30 轮**），且实测速度反超 `statsmodels`（14.62s vs 15.33s；16.62s vs 17.48s）。
   - **蒙特卡洛模拟检验（$R=50, N=5,000, \alpha_{\text{true}}=0.5$）**：所有回归系数与 $\alpha$ 均实现无偏恢复（$\bar{\hat{\alpha}} = 0.49760$，偏差 `−0.00240`，RMSE `0.02397`），观测信息标准误与经验标准差高度吻合（$\alpha$: `0.02433` vs `0.02409`），95% Wald 区间经验覆盖率落于 **92%–100%**（$\alpha$: `94%`）。
2. **统一离散概率评估与配对时间分块 Bootstrap 引擎（[prob_metrics.py](file:///D:/pycharm文件/ml_project/01/Austin-Crime-Analytics-release/research_extension/phase10a/prob_metrics.py)）**：为 Phase 10A 与后续 Phase 10B 建立共享的 `float64` 单趟精确 CDF 扫描内核（支持 CPU 与 PyTorch CUDA 双端逐样本一致性 $<10^{-12}$），一次性产出精确 **Mean NLL（含 $-\ln(y!)$）**、自适应截断（$1 - F_i(K) < 10^{-8}$）**Discrete RPS / CRPS**、**50%/80%/90%/95% 中心预测区间覆盖率与平均宽度**、**Randomized PIT（20 箱直方图、KS 统计量与 5 组随机种子敏感性）**、**按历史强度分层的逐样本零概率校准**，以及直接复用 `phase8a/indices.npz` 的 **13/4/26 周 5,000 次配对移动分块 Bootstrap**。
3. **无泄露历史 OOF 离散参数估计与新最强概率基准**：
   - **12 季滚动 `NB2-GLM (S1+M1)`（679 维参数，$\lambda_{\text{mean}}=0.1$）**：Observed Newton 与 Fisher Scoring 在全部 12 季 100% 稳定收敛，两核最大偏差 $\max|\Delta\beta| \le 4.72\times 10^{-12}$、$|\Delta\alpha| \le 3.28\times 10^{-11}$。相对 Phase 9 `Poisson + S1 + M1`，Mean NLL 从 `1.20705` 大幅降至 **`1.18318`**（$\Delta = \mathbf{-0.02387}$，13 周 95% CI `[-0.03652, -0.01558]`*），零计数低估由 `-4.43 pp` 缩减逾半至 **`-1.98 pp`**，PIT KS 从 `0.0290` 降 44.3% 至 **`0.0162`**，且在 Mean NLL 上甚至显著优于非线性树模型 `XGB-Poisson`（`1.18318` vs `1.18755`，$\Delta = -0.00437$*）。
   - **树模型样本内 $\hat{\alpha}_q$ 系统性低估实证**：构建覆盖 2015Q1–2019Q2（18 季、234 周、141,102 行）的严格无泄露历史扩展窗口 OOF XGBoost（[xgb_historical_oof.parquet](file:///D:/pycharm文件/ml_project/01/Austin-Crime-Analytics-release/research_extension/phase10a/results/xgb_historical_oof.parquet)）。同窗 52 周配对比较显示，**样本内残差在全部 12/12 季均系统性低估 $\hat{\alpha}_q$（−2.93% 至 −10.90%，均值 −6.65%）**；若使用全期样本内训练集（2004–拟合前），叠加非平稳性拖累后低估幅度扩大至 **−1.50% 至 −25.28%（均值 −13.15%）**。
   - **新最强概率预测基准 `XGB-Global NB (OOF 52w)`**：在保持全项目最优单点精度（RMSE **`1.39479`**、Poisson Deviance **`1.18672`**）完全不变的前提下，取得全项目迄今最低验证期 Mean NLL **`1.17034`**（较 `XGB-Poisson` 显著下降 **`-0.01721`**，13 周 CI `[-0.02409, -0.01260]`*）、显著更低 Discrete RPS **`0.51663`**（$\Delta = \mathbf{-0.00113}$*）、最低总体零概率偏差 **`-1.58 pp`**（缩减 58.8%）与最低 Randomized PIT KS **`0.0153`**（最右箱极端尖峰从 `1.271` 降至 **`1.020`**，接近完美均匀分布）。
   - **为 Phase 10B 提供异方差过离散的核心证据**：强度分层诊断揭示全局常数 $\hat{\alpha}_q \approx 0.190$ 在低发区 `[0, 0.25)` 与 `[0.25, 0.5)` 仍低估零值 **`-3.26 pp / -3.29 pp`**，而在高发热点区 `[2.0, +inf)` 反而转为**高估零值 `+1.69 pp`**（过度离散），这一符号反转直接证明了局部过离散存在显著的空间/强度异方差性 $\alpha_i = \alpha(x_i)$，精准确立了 Phase 10B 的研究靶点。
4. **全项目回归测试零回归**：新增 6 项 Phase 10A 数学梯度、收敛一致性、概率评分与 OOF 零泄露自动化测试，联合 Phase 7.5 + 8A–8D + 9 全项目回归套件共 **129 项测试全部通过（0 失败，0 跳过）**，完整清单见 [test_results.csv](file:///D:/pycharm文件/ml_project/01/Austin-Crime-Analytics-release/research_extension/phase10a/test_results.csv)。

---

## 1. NB2 自定义 MLE 求解器数学推导、模拟验证与基准对照（Task 1）

### 1.1 参数化与两套二阶优化核心

采用标准 NB2 对数连接函数（Log-link）参数化：
$$\mu_i = \exp(\eta_i), \quad \eta_i = x_i^\top \beta, \quad \alpha > 0 \;\; (r = 1/\alpha)$$
$$\mathbb{E}[Y_i \mid X_i] = \mu_i, \qquad \operatorname{Var}(Y_i \mid X_i) = \mu_i + \alpha \mu_i^2$$

包含精确常数项 $-\ln(y_i!)$ 的全对数似然函数为：
$$\ell(\beta, \alpha) = \sum_{i=1}^{N} \left[ \ln\Gamma(y_i + r) - \ln\Gamma(r) - \ln(y_i!) + y_i \ln(\alpha \mu_i) - (y_i + r)\ln(1 + \alpha\mu_i) \right]$$

对固定 $\alpha$ 最大化带可选均值尺度 L2 数值阻尼的目标函数 $Q(\beta) = \ell(\beta, \alpha) - \frac{1}{2} N \lambda_{\text{mean}} \sum_{j \in \mathcal{P}} \beta_j^2$（精确 MLE 时 $\lambda_{\text{mean}} = 0$，滚动 679 维 `NB2-GLM` 与 Phase 9 `Poisson GLM` 对齐取 $\lambda_{\text{mean}} = 0.1$ 且截距项不惩罚）：

- **一阶得分梯度**：
  $$\nabla_\beta Q(\beta) = X^\top \left(\frac{y - \mu}{1 + \alpha \mu}\right) - N \lambda_{\text{mean}} (\mathcal{P} \odot \beta)$$
- **两套负 Hessian 权重矩阵 $H(\beta) = X^\top W X + N\lambda_{\text{mean}}\operatorname{diag}(\mathcal{P})$**：
  1. **Kernel A — Fisher Scoring (IRLS)**（期望负 Hessian）：
     $$w_{i,\text{exp}} = \frac{\mu_i}{1 + \alpha \mu_i}$$
  2. **Kernel B — Observed Newton-Raphson**（精确观测负 Hessian）：
     $$w_{i,\text{obs}} = \frac{\mu_i (1 + \alpha y_i)}{(1 + \alpha \mu_i)^2}$$

因为对数连接并非 NB2 分布族的正则连接（Canonical Link），$w_{i,\text{obs}} \neq w_{i,\text{exp}}$（仅当 $y_i = \mu_i$ 时恒等），因此 Observed Newton 在解的邻域具有**二阶局部收敛速率**，而 Fisher Scoring 呈**线性收敛速率**。求解器在每步采用 Cholesky 分解求解线性系统，内置自适应对角 Levenberg-Marquardt 奇异保护与 Armijo 回溯线搜索；针对 603 维 CBG 固定效应，采用分块累加构造 $679 \times 679$ 精确 Hessian，避免构造 $N \times 603$ 稠密独热矩阵（单元测试已验证与稠密矩阵在目标、梯度、两种 Hessian 上偏差 $<10^{-12}$）。

对固定 $\mu$ 求解离散参数 $\theta = \log \alpha$（$r = e^{-\theta}$）的精确 Profile MLE：
- 使用 `digamma` / `polygamma(1, ·)` 计算精确一/二阶导数 $\partial\ell/\partial\theta$ 与 $\partial^2\ell/\partial\theta^2$；当 $\alpha < 10^{-4}$ 且 $y$ 为非负整数时自动切换为有限项累加查表 $\psi(y+r)-\psi(r) = \alpha \sum_{j=0}^{y-1} \frac{1}{1+j\alpha}$，彻底消除大 $r$ 时的灾难性相消；
- 先以 Cameron-Trivedi 过离散得分检验 $\left.\frac{\partial\ell}{\partial\alpha}\right|_{\alpha=0^+} = \frac{1}{2}\sum_i [(y_i - \mu_i)^2 - y_i]$ 判定是否触及 $\alpha = 0$ 泊松边界；内点使用带信赖域截断和 Armijo 回溯的一维阻尼牛顿法，并以有界 Brent 优化作为自动兜底。

### 1.2 蒙特卡洛参数恢复模拟（$R=50, N=5,000, p=6, \alpha_{\text{true}}=0.5$）

完整结果见 [simulation_glm_results.csv](file:///D:/pycharm文件/ml_project/01/Austin-Crime-Analytics-release/research_extension/phase10a/simulation_glm_results.csv)。50 次独立蒙特卡洛重复 100% 稳定收敛，此外在合成纯泊松数据（$\alpha_{\text{true}}=0, N=4,000$）上准确识别并收敛至泊松边界。

| 参数 | 真值 | 估计均值 | Bias | RMSE | 经验 SD | 平均观测信息 SE | 95% Wald CI 覆盖率 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| $\beta_0$ | 0.30000 | 0.29599 | −0.00401 | 0.01618 | 0.01584 | 0.01698 | 96.0% |
| $\beta_1$ | 0.55000 | 0.54894 | −0.00106 | 0.01667 | 0.01681 | 0.01608 | 96.0% |
| $\beta_2$ | −0.40000 | −0.40061 | −0.00061 | 0.01356 | 0.01368 | 0.01582 | 100.0% |
| $\beta_3$ | 0.25000 | 0.25101 | +0.00101 | 0.01726 | 0.01740 | 0.01563 | 92.0% |
| $\beta_4$ | −0.30000 | −0.30411 | −0.00411 | 0.01550 | 0.01510 | 0.01575 | 96.0% |
| $\beta_5$ | 0.15000 | 0.14910 | −0.00090 | 0.01463 | 0.01475 | 0.01558 | 98.0% |
| **$\alpha$** | **0.50000** | **0.49760** | **−0.00240** | **0.02397** | **0.02409** | **0.02433** | **94.0%** |

### 1.3 与 `statsmodels.NegativeBinomial` 精度及收敛速率对照（$\lambda = 0$）

数据来源：[solver_benchmark.csv](file:///D:/pycharm文件/ml_project/01/Austin-Crime-Analytics-release/research_extension/phase10a/solver_benchmark.csv) 与 [solver_convergence_traces.csv](file:///D:/pycharm文件/ml_project/01/Austin-Crime-Analytics-release/research_extension/phase10a/solver_convergence_traces.csv)。在真实 2017Q1 与 2019Q1 训练集上选取 20 个经 QR 满秩审计的核心 `S0+S1+M1` 特征加截距项（$p=21$，无惩罚 $\lambda=0$）与 `statsmodels` 逐位比对：

| 数据集（$N, p$） | 求解器 | $\hat{\alpha}$ | $\max|\Delta\beta|$ vs SM | $|\Delta\alpha|$ vs SM | $|\Delta\ell|$ vs SM | 固定 $\alpha$ 迭代 | 联合外/内迭代 | 回溯次数 | 耗时 (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Synthetic NB2** | Observed Newton | 0.503899 | $8.58\times 10^{-15}$ | $1.52\times 10^{-12}$ | $0.00$ | **5** | 4 / **12** | 0 | 0.19 |
| ($10,000 \times 6$) | Fisher Scoring | 0.503899 | $3.15\times 10^{-14}$ | $1.60\times 10^{-12}$ | $3.64\times 10^{-12}$ | 7 | 4 / 15 | 0 | 0.18 |
| | `statsmodels` NB2 | 0.503899 | — | — | — | — | — | — | 0.08 |
| **Real 2017Q1** | Observed Newton | 0.186179 | $1.91\times 10^{-10}$ | $7.39\times 10^{-10}$ | $2.33\times 10^{-10}$ | **6** | 6 / **20** | 2 | **14.62** |
| ($393,156 \times 21$) | Fisher Scoring | 0.186179 | $1.92\times 10^{-10}$ | $7.40\times 10^{-10}$ | $0.00$ | 14 | 6 / 30 | 2 | 16.12 |
| | `statsmodels` NB2 | 0.186179 | — | — | — | — | — | — | 15.33 |
| **Real 2019Q1** | Observed Newton | 0.190175 | $2.13\times 10^{-10}$ | $8.46\times 10^{-10}$ | $2.33\times 10^{-10}$ | **6** | 6 / **20** | 2 | **16.62** |
| ($456,471 \times 21$) | Fisher Scoring | 0.190175 | $2.14\times 10^{-10}$ | $8.48\times 10^{-10}$ | $1.16\times 10^{-10}$ | 14 | 6 / 30 | 2 | 18.31 |
| | `statsmodels` NB2 | 0.190175 | — | — | — | — | — | — | 17.48 |

![NB2 Solver Convergence and statsmodels Alignment](fig1_nb_solver_convergence.png)

如图 1 Panel A 所示，在真实 2017Q1 数据上固定 $\alpha$ 时，Observed Newton 呈现清晰的超线性/二次骤降（第 4→5 轮对数似然缺口从 $2\times 10^{-5}$ 一步跌至机器精度 $<10^{-14}$，共 6 轮收敛），而 Fisher Scoring 呈现典型线性斜率（需 14 轮收敛）；在联合交替 Profile MLE 模式下，Observed Newton 同样以少 33% 的总内迭代数（20 vs 30）与更短运行时间收敛至与 `statsmodels` 一致到 10 位有效数字的全局极大值。

---

## 2. 12 季滚动 NB2-GLM 与无泄露 OOF 离散参数估计（Task 3.1–3.3）

### 2.1 12 季滚动 `NB2-GLM (S1+M1)` 收敛与双核一致性

完整逐季记录见 [nb_glm_quarters.csv](file:///D:/pycharm文件/ml_project/01/Austin-Crime-Analytics-release/research_extension/phase10a/nb_glm_quarters.csv)。设计与 Phase 9 `Poisson + S1 + M1` 严格一致：75 个标准化特征（含 `log1p` 历史计数变换）+ 603 个 CBG 固定效应 + 不惩罚截距项，共 **679 维参数**，$\lambda_{\text{mean}} = 0.1$。

- **双核 100% 稳定收敛且逐位等价**：Observed Newton 与 Fisher Scoring 在 2017Q1–2019Q4 全部 12 季均收敛，两核间最大参数差 $\max|\Delta\beta| \in [3.13\times 10^{-12}, 4.72\times 10^{-12}]$、最大离散参数差 $|\Delta\alpha| \in [2.22\times 10^{-11}, 3.28\times 10^{-11}]$、最大样本外预测均值差 $|\Delta\hat{\mu}| \le 2.91\times 10^{-9}$、对数似然差 $|\Delta\ell| \le 4.17\times 10^{-8}$。
- **效率对比**：Observed Newton 每季稳定为 **6 次外迭代 / 21 次内迭代 / 1 次回溯**，12 季累计耗时 **335.46s**（均 27.95s/季）；Fisher Scoring 每季为 **6 次外迭代 / 26 次内迭代 / 1 次回溯**，12 季累计 **373.67s**（均 31.14s/季）。
- **离散度演化**：$\hat{\alpha}_q$ 随扩展窗口从 2017Q1 的 **`0.18213`** 平滑小幅上行至 2019Q4 的 **`0.18952`**（验证样本加权均值 **`0.18508`**）。

### 2.2 历史扩展窗口 OOF XGBoost 与样本内 $\hat{\alpha}_q$ 低估审计

为在固定 Phase 9 最强均值预测器 `XGB + S1(Dist) + M1` 基础上无泄露地估计全局离散参数 $\hat{\alpha}_q$，先按严格成熟门控 `usable_from_local <= fit_origin` 滚动拟合 2015Q1–2019Q2 共 **18 季（234 周、141,102 行）**历史 OOF XGBoost 预测并落盘至 [xgb_historical_oof.parquet](file:///D:/pycharm文件/ml_project/01/Austin-Crime-Analytics-release/research_extension/phase10a/results/xgb_historical_oof.parquet)。与 Phase 9 已存档 `xgb_s1_m1` 在重叠期 2017Q1–2019Q2 逐行校验最大差值 $<10^{-5}$。

对每个验证季 $q \in \{\text{2017Q1}, \dots, \text{2019Q4}\}$，严格筛选满足 `usable_from_local <= fit_date_q` 且早于验证季首周的已成熟历史 OOF 切片，并对照 4 种离散参数估计策略（完整 12 季数据见 [xgb_alpha_oof_vs_insample.csv](file:///D:/pycharm文件/ml_project/01/Austin-Crime-Analytics-release/research_extension/phase10a/xgb_alpha_oof_vs_insample.csv)）：

1. **`OOF 52w`（主方案）**：拟合日之前最近 52 个已成熟 OOF 周（固定 $N=31,356$），既消除树模型样本内过拟合偏差，又适应近年离散度漂移；
2. **`OOF Full`（长窗敏感性）**：拟合日之前全部已成熟 OOF 周（78 至 222 周，$N=47,034\text{–}133,866$）；
3. **`In-sample 52w`（同窗过拟合对照）**：直接用第 $q$ 季 Phase 9 已训练 XGBoost 模型对上述**完全相同的 52 周**做样本内预测并估计 $\hat{\alpha}_q$，纯净隔离树模型过拟合效应；
4. **`In-sample Full`（全训练集对照）**：用第 $q$ 季模型对全部历史成熟训练集（$393,156\text{–}479,988$ 行）做样本内预测估计 $\hat{\alpha}_q$。

| 验证季 | OOF 52w 窗口（最晚可用日） | $\hat{\alpha}_{\text{OOF,52w}}$ | $\hat{\alpha}_{\text{OOF,Full}}$ | $\hat{\alpha}_{\text{In,52w}}$ | 同窗低估率 | $\hat{\alpha}_{\text{In,Full}}$ | 全量低估率 | NB2-GLM $\hat{\alpha}_q$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 2017Q1 | 2015-07-06..2016-06-27 (2016-12-31) | 0.16574 | 0.17183 | 0.15260 | −7.93% | 0.16205 | −2.22% | 0.18213 |
| 2017Q2 | 2015-10-05..2016-09-26 (2017-04-01) | 0.16869 | 0.17316 | 0.15030 | −10.90% | 0.16169 | −4.15% | 0.18268 |
| 2017Q3 | 2016-01-04..2016-12-26 (2017-07-01) | 0.16375 | 0.16894 | 0.15071 | −7.96% | 0.16129 | −1.50% | 0.18255 |
| 2017Q4 | 2016-04-04..2017-03-27 (2017-09-30) | 0.16441 | 0.16913 | 0.15109 | −8.10% | 0.16143 | −1.82% | 0.18287 |
| 2018Q1 | 2016-07-04..2017-06-26 (2017-12-30) | 0.17766 | 0.17403 | 0.16436 | −7.49% | 0.16216 | −8.72% | 0.18372 |
| 2018Q2 | 2016-10-03..2017-09-25 (2018-03-31) | 0.18184 | 0.17603 | 0.17651 | −2.93% | 0.16258 | −10.59% | 0.18418 |
| 2018Q3 | 2017-01-02..2017-12-25 (2018-06-30) | 0.20806 | 0.18093 | 0.19633 | −5.64% | 0.16324 | −21.54% | 0.18532 |
| 2018Q4 | 2017-04-03..2018-03-26 (2018-09-29) | 0.21927 | 0.18342 | 0.20823 | −5.04% | 0.16384 | −25.28% | 0.18609 |
| 2019Q1 | 2017-07-10..2018-07-02 (2019-01-05) | 0.20573 | 0.18249 | 0.19375 | −5.82% | 0.16391 | −20.33% | 0.18617 |
| 2019Q2 | 2017-10-02..2018-09-24 (2019-03-30) | 0.20337 | 0.18306 | 0.19285 | −5.17% | 0.16430 | −19.21% | 0.18656 |
| 2019Q3 | 2018-01-01..2018-12-24 (2019-06-29) | 0.21146 | 0.18866 | 0.19829 | −6.23% | 0.16513 | −21.91% | 0.18893 |
| 2019Q4 | 2018-04-09..2019-04-01 (2019-10-05) | 0.20845 | 0.18914 | 0.19475 | −6.57% | 0.16560 | −20.56% | 0.18952 |
| **12 季均值** | — | **0.18987** | **0.17840** | **0.17748** | **−6.65%** | **0.16310** | **−13.15%** | **0.18506** |

**关键发现**：
- **纯过拟合低估普遍存在**：即使锁定完全相同的 52 周评估样本，样本内树模型残差也在 **12/12 季全部系统性低估 $\alpha$（−2.93% 至 −10.90%，均值 −6.65%）**，证实梯度提升树对训练集极端计数的局部拟合会系统性压低残差离散度。
- **非平稳性放大全量样本内偏差**：自 2017–2018 年起奥斯汀犯罪过离散度抬升（最近 52 周 $\hat{\alpha}_{\text{OOF}}$ 由 `0.164` 升至 `0.203–0.219`），而 2004–2019 全量样本内估计因长期历史稀释与过拟合双重作用长期滞留在 `0.161–0.166`，2018Q3–2019Q4 低估幅度高达 **19.2%–25.3%**。

---

## 3. 统一离散概率评估与统计显著性检验（Tasks 2 & 3.4）

### 3.1 全部 8 组模型验证期综合榜单（2017–2019，$N = 94,671$）

完整指标见 [probabilistic_metrics.csv](file:///D:/pycharm文件/ml_project/01/Austin-Crime-Analytics-release/research_extension/phase10a/probabilistic_metrics.csv)，逐样本预测固化于 [validation_predictions_p10a.parquet](file:///D:/pycharm文件/ml_project/01/Austin-Crime-Analytics-release/research_extension/phase10a/validation_predictions_p10a.parquet)。所有模型 CDF 截断上界 $K \in [237, 310]$，最大尾概率 $\max_i (1 - F_i(K)) \le 9.92\times 10^{-9} < 10^{-8}$，零计数观测占比为 **`52.126%`**。

| 模型 | 分布族 | $\bar{\alpha}$ | **Mean NLL** $\downarrow$ | **Discrete RPS** $\downarrow$ | 预测零率 | 零率偏差 | 50%/80%/90%/95% 覆盖率 | 90% 均宽 | PIT KS $\downarrow$ | PIT 方差 (理想 0.0833) | RMSE | Poisson Deviance |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Poisson + S1 + M1` | Poisson | 0 | 1.20705 | 0.52685 | 47.70% | −4.43 pp | 82.6 / 92.4 / 95.7 / 97.4% | 2.630 | 0.0290 | 0.0861 | 1.46853 | 1.22572 |
| **`NB2-GLM (S1+M1)`** | **NB2** | **0.1851** | **1.18318** | **0.52633** | **50.15%** | **−1.98 pp** | 83.9 / 93.7 / 96.8 / 98.2% | 2.949 | **0.0162** | **0.0820** | 1.47884 | 1.22646 |
| `MLP-Pois (S1+M1, 2-Stage)` | Poisson | 0 | 1.19023 | 0.51793 | 49.29% | −2.84 pp | 81.4 / 92.5 / 95.7 / 97.4% | 2.572 | 0.0188 | 0.0873 | 1.42179 | 1.19209 |
| `XGB-Poisson (S1+M1)` | Poisson | 0 | 1.18755 | 0.51775 | 48.28% | −3.84 pp | 81.8 / 92.7 / 95.9 / 97.5% | 2.617 | 0.0277 | 0.0866 | **1.39479** | **1.18672** |
| `XGB-Global NB (In-sample)` | NB2 | 0.1631 | 1.17062 | **0.51632** | 50.23% | −1.90 pp | 83.4 / 94.0 / 96.9 / 98.2% | 2.914 | 0.0165 | 0.0825 | **1.39479** | **1.18672** |
| `XGB-Global NB (In-sample 52w)` | NB2 | 0.1777 | 1.17046 | 0.51650 | 50.40% | −1.72 pp | 83.5 / 94.1 / 96.9 / 98.3% | 2.939 | 0.0159 | 0.0822 | **1.39479** | **1.18672** |
| `XGB-Global NB (OOF Full)` | NB2 | 0.1785 | 1.17039 | 0.51646 | 50.41% | −1.72 pp | 83.5 / 94.1 / 96.9 / 98.3% | 2.939 | 0.0158 | 0.0821 | **1.39479** | **1.18672** |
| **`XGB-Global NB (OOF 52w)`** | **NB2** | **0.1901** | **1.17034** | 0.51663 | **50.54%** | **−1.58 pp** | 83.6 / 94.1 / 97.0 / 98.3% | 2.957 | **0.0153** | **0.0819** | **1.39479** | **1.18672** |

### 3.2 配对移动分块 Bootstrap 显著性检验（13 周主块长，5,000 次；完整 4/13/26 周见 [bootstrap_comparisons.csv](file:///D:/pycharm文件/ml_project/01/Austin-Crime-Analytics-release/research_extension/phase10a/bootstrap_comparisons.csv)）

| 配对对比 (`A − B`) | $\Delta$Mean NLL [13w 95% CI] | $\Delta$Discrete RPS [13w 95% CI] | $\Delta|\text{Zero Gap}|$ [13w 95% CI] | $\Delta$Cov90 [13w 95% CI] | $\Delta$RMSE [13w 95% CI] |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`NB2-GLM` − `Poisson GLM`** | **−0.02387** `[-0.03652, -0.01558]`* | **−0.00052** `[-0.00127, -0.00019]`* | **−2.45 pp** `[-2.50, -2.38]`* | +1.05 pp `[+0.98, +1.15]`* | +0.01031 `[+0.00132, +0.01497]`* |
| **`XGB-NB (OOF 52w)` − `XGB-Pois`** | **−0.01721** `[-0.02409, -0.01260]`* | **−0.00113** `[-0.00157, -0.00074]`* | **−2.26 pp** `[-2.43, -2.09]`* | +1.12 pp `[+1.02, +1.22]`* | 0.00000 (同均值) |
| **`XGB-NB (OOF 52w)` − `XGB-NB (In-full)`** | **−0.00028** `[-0.00053, -0.00010]`* | +0.00031 `[+0.00016, +0.00045]`* | **−0.31 pp** `[-0.44, -0.19]`* | +0.11 pp `[+0.06, +0.16]`* | 0.00000 (同均值) |
| **`XGB-NB (OOF 52w)` − `XGB-NB (In-52w)`** | **−0.00012** `[-0.00022, -0.00004]`* | +0.00012 `[+0.00008, +0.00015]`* | **−0.14 pp** `[-0.15, -0.12]`* | +0.05 pp `[+0.04, +0.05]`* | 0.00000 (同均值) |
| `XGB-NB (OOF 52w)` − `XGB-NB (OOF Full)` | −0.00006 `[-0.00019, +0.00005]` | +0.00017 `[+0.00007, +0.00027]`* | **−0.14 pp** `[-0.23, -0.05]`* | +0.05 pp `[+0.02, +0.08]`* | 0.00000 (同均值) |
| **`XGB-NB (OOF 52w)` − `NB2-GLM`** | **−0.01284** `[-0.01479, -0.01120]`* | **−0.00971** `[-0.01179, -0.00738]`* | **−0.39 pp** `[-0.65, -0.15]`* | +0.21 pp `[+0.06, +0.34]`* | **−0.08405** `[-0.13799, -0.02803]`* |
| **`XGB-NB (OOF 52w)` − `Poisson GLM`** | **−0.03671** `[-0.05090, -0.02696]`* | **−0.01023** `[-0.01237, -0.00810]`* | **−2.84 pp** `[-3.14, -2.55]`* | +1.26 pp `[+1.08, +1.44]`* | **−0.07374** `[-0.12855, -0.02159]`* |
| **`XGB-NB (OOF 52w)` − `MLP-Pois (2-Stg)`** | **−0.01990** `[-0.02932, -0.01338]`* | **−0.00131** `[-0.00247, -0.00029]`* | **−1.26 pp** `[-1.63, -0.86]`* | +1.34 pp `[+1.17, +1.50]`* | **−0.02700** `[-0.05133, -0.00417]`* |
| **`NB2-GLM` − `XGB-Pois`** | **−0.00437** `[-0.00983, -0.00091]`* | +0.00858 `[+0.00623, +0.01058]`* | **−1.87 pp** `[-2.23, -1.48]`* | +0.91 pp `[+0.81, +1.02]`* | +0.08405 `[+0.02803, +0.13799]`* |

*\* 标注表示 13 周 95% 置信区间严格排除零；上述所有带星号的核心 NLL、零概率校准与 `XGB-NB` 相对 `XGB-Pois` 的 RPS 优势在 **4 周与 26 周**敏感性块长下均保持完全一致显著（唯 `NB2-GLM` 相对 `Poisson GLM` 的 RPS 在 4 周块长略跨零 `[-0.00117, +0.00005]`，但在 13 周与 26 周均显著）。*

![Probabilistic Metrics, Zero Calibration, and OOF Alpha](fig2_prob_metrics_and_oof_alpha.png)

---

## 4. 深度概率校准诊断与 Phase 10B 科学启示

### 4.1 按历史 52 周强度分层的零概率校准：异方差过离散的直接证据

数据来源：[zero_calibration_by_intensity.csv](file:///D:/pycharm文件/ml_project/01/Austin-Crime-Analytics-release/research_extension/phase10a/zero_calibration_by_intensity.csv)（严格采用逐样本精确均值 $\frac{1}{N_g}\sum_{i\in g} P(Y_i=0\mid\hat{\mu}_i,\hat{\alpha}_i)$，遵守 Jensen 不等式；分层依据为预测时严格可见的 As-of 52 周历史均值）：

| 历史强度分层（样本占比） | 观测均值 / 零率 | `Poisson GLM` 零偏差 | `NB2-GLM` 零偏差 | `XGB-Pois` 零偏差 | `XGB-NB (In-full)` 零偏差 | **`XGB-NB (OOF 52w)` 零偏差** | `XGB-NB (OOF 52w)` NLL |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `[0, 0.25)` (15.1%) | 0.178 / 85.76% | −11.98 pp | −10.62 pp | −3.59 pp | −3.30 pp | **−3.26 pp** | 0.4876 |
| `[0.25, 0.5)` (22.2%) | 0.399 / 70.83% | −7.50 pp | −5.90 pp | −4.32 pp | −3.44 pp | **−3.29 pp** | 0.8383 |
| `[0.5, 1.0)` (30.9%) | 0.741 / 52.03% | −2.30 pp | +0.06 pp | −4.15 pp | −2.13 pp | **−1.81 pp** | 1.1619 |
| `[1.0, 2.0)` (20.9%) | 1.376 / 30.77% | −0.55 pp | +3.15 pp | −3.95 pp | −0.47 pp | **+0.07 pp** | 1.5351 |
| `[2.0, +inf)` (10.9%) | 3.740 / 8.43% | −1.15 pp | +2.38 pp | −2.11 pp | +1.13 pp | **+1.69 pp** | 2.1221 |

上述分层揭示了极具价值的统计结构：
1. **全局常数 $\alpha_q$ 的结构性天花板**：在 `XGB-Global NB (OOF 52w)` 下，中强区 `[1.0, 2.0)` 零校准已近乎完美（`+0.07 pp`），但**低发区 `[0, 0.5)` 仍显著低估零值（`−3.26 pp / −3.29 pp`），高发热点区 `[2.0, +inf)` 却反向高估零值（`+1.69 pp`）**。这也精准解释了为何 `OOF 52w`（$\bar{\alpha}=0.1901$）在全样本 NLL 与零校准上显著优于 `In-sample Full`（$\bar{\alpha}=0.1631$），但在 RPS 上反而微弱高出 `+0.00031`——因为 RPS 按计数幅度平方加权，对高发热点区 `[2.0, +inf)`（RPS `1.2536` vs `1.2503`）略微过大的全局 $\alpha$ 更敏感。
2. **对 Phase 10B 的直接指导**：要同时校准低发稀疏区（需更高局部离散度或结构零机制）与高发热点区（需更低局部 $\alpha_i$），必须突破标量全局 $\alpha_q$ 限制，转向 **协变量条件异方差离散建模 $\alpha_i = \alpha(x_i)$**（如双头神经网络 NB2 / 梯度提升分布模型 NGBoost-like 或两阶段 $\log\alpha(x)$ 模型）及 **ZINB / Hurdle** 零膨胀对比检验。

### 4.2 Randomized PIT 校准与离散预测区间覆盖-锐度权衡

![Randomized PIT Calibration and Interval Coverage](fig3_pit_and_coverage_p10a.png)

- **Poisson 家族存在严重欠离散右尾尖峰**：如图 3 顶行及 [pit_histograms.csv](file:///D:/pycharm文件/ml_project/01/Austin-Crime-Analytics-release/research_extension/phase10a/pit_histograms.csv) 所示，三个泊松模型（`Poisson GLM`、`MLP-Pois`、`XGB-Pois`）在最右箱 $[0.95, 1.0]$ 的 PIT 密度高达 **`1.306` / `1.339` / `1.271`**，且 PIT 方差偏大（`0.0861`–`0.0873`，高于均匀分布理论值 `0.0833`），典型呈现 U 形欠离散形态（实际极端高发案件频繁突破泊松上尾）。
- **NB2 家族显著拉平 PIT 分布**：`NB2-GLM` 与 `XGB-Global NB (OOF 52w)` 将最右箱密度大幅压回 **`1.069`** 与 **`1.020`**，最大箱偏离 $|d - 1|$ 从 `0.271–0.339` 骤降 66%–73% 至 **`0.092–0.096`**，PIT 方差回归至 `0.0819–0.0820`，KS 统计量降至全项目最低 **`0.0153`**。5 组随机种子敏感性审计（[pit_seed_sensitivity.csv](file:///D:/pycharm文件/ml_project/01/Austin-Crime-Analytics-release/research_extension/phase10a/pit_seed_sensitivity.csv)，种子 `42, 100, 2024, 7, 99`）表明所有模型 KS 标准差均 **$\le 0.00085$**，排序完全稳健。需指出，在 $N=94,671$ 超大样本量下，KS 检验 $p$ 值仍极小（$\sim 10^{-19}$），进一步印证残余局部异方差仍有待 Phase 10B 消除。
- **离散区间保守性与锐度权衡**：受非负整数计数分布的离散跳跃效应影响，所有模型在 50%/80%/90%/95% 标称水平上的经验覆盖率均高于标称值（如 50% 区间覆盖 `81.4%–83.9%`、90% 区间覆盖 `95.7%–97.0%`）。NB2 模型通过将 90% 预测区间平均宽度由泊松的 `2.57–2.63` 件适度放宽约 `0.32–0.34` 件至 **`2.91–2.96` 件**，换取了显著的似然增益（NLL 降 `0.017–0.024`）、RPS 改善与尾部极端突发覆盖提升（高发区 `[2.0, +inf)` 的 90% 覆盖率由 `XGB-Poisson` 的 **`91.39%`** 跃升至 `XGB-Global NB (OOF 52w)` 的 **`96.46%`**）。
- **GLM 均值权重微调机制**：`NB2-GLM` 的 RMSE（`1.47884`）较 `Poisson GLM`（`1.46853`）略升 `+0.01031`*，这是 NB2 似然得分权重 $1/(1+\alpha\mu)$ 合理降低超高计数异常值杠杆的理论必然结果，并非求解退化；其 Mean Bias 反而由 `−0.02020` 改善至 `−0.01620`。

---

## 5. 产物清单与自动化回归测试审计（Task 4）

### 5.1 Phase 10A 全部交付产物

| 类别 | 文件路径 | 核心内容 |
| :--- | :--- | :--- |
| 核心求解器 | [nb_solver.py](file:///D:/pycharm文件/ml_project/01/Austin-Crime-Analytics-release/research_extension/phase10a/nb_solver.py) | `float64` Observed Newton & Fisher Scoring + $\theta=\log\alpha$ Profile MLE + 分块固定效应 |
| 概率评估引擎 | [prob_metrics.py](file:///D:/pycharm文件/ml_project/01/Austin-Crime-Analytics-release/research_extension/phase10a/prob_metrics.py) | CPU/CUDA 精确离散 CDF 扫描、NLL/RPS/区间/PIT/分层零校准/配对分块 Bootstrap（Phase 10A/10B 共享） |
| 主实验流水线 | [run_p10a.py](file:///D:/pycharm文件/ml_project/01/Austin-Crime-Analytics-release/research_extension/phase10a/run_p10a.py) | 模拟、statsmodels 对照、12 季 NB2-GLM、18 季历史 OOF XGBoost 与统一概率评估 |
| 绘图与测试 | [plots_p10a.py](file:///D:/pycharm文件/ml_project/01/Austin-Crime-Analytics-release/research_extension/phase10a/plots_p10a.py)、[test_p10a.py](file:///D:/pycharm文件/ml_project/01/Austin-Crime-Analytics-release/research_extension/phase10a/test_p10a.py) | 3 幅 300 DPI 英文出版级图表与 6 项 Phase 10A 自动化单测/完整性审计 |
| 求解器验证表 | [simulation_glm_results.csv](file:///D:/pycharm文件/ml_project/01/Austin-Crime-Analytics-release/research_extension/phase10a/simulation_glm_results.csv)、[solver_benchmark.csv](file:///D:/pycharm文件/ml_project/01/Austin-Crime-Analytics-release/research_extension/phase10a/solver_benchmark.csv)、[solver_convergence_traces.csv](file:///D:/pycharm文件/ml_project/01/Austin-Crime-Analytics-release/research_extension/phase10a/solver_convergence_traces.csv) | 50 次蒙特卡洛模拟、statsmodels 精度/速度基准与逐轮收敛轨迹 |
| 模型与 OOF 产物 | [nb_glm_quarters.csv](file:///D:/pycharm文件/ml_project/01/Austin-Crime-Analytics-release/research_extension/phase10a/nb_glm_quarters.csv)、[xgb_historical_oof.parquet](file:///D:/pycharm文件/ml_project/01/Austin-Crime-Analytics-release/research_extension/phase10a/results/xgb_historical_oof.parquet)、[xgb_alpha_oof_vs_insample.csv](file:///D:/pycharm文件/ml_project/01/Austin-Crime-Analytics-release/research_extension/phase10a/xgb_alpha_oof_vs_insample.csv)、[validation_predictions_p10a.parquet](file:///D:/pycharm文件/ml_project/01/Austin-Crime-Analytics-release/research_extension/phase10a/validation_predictions_p10a.parquet) | 12 季 NB2-GLM 收敛审计、141,102 行历史 OOF XGBoost、$\hat{\alpha}_q$ 低估对照表、8 模型 × 94,671 行预测表 |
| 概率评估表 | [probabilistic_metrics.csv](file:///D:/pycharm文件/ml_project/01/Austin-Crime-Analytics-release/research_extension/phase10a/probabilistic_metrics.csv)、[bootstrap_comparisons.csv](file:///D:/pycharm文件/ml_project/01/Austin-Crime-Analytics-release/research_extension/phase10a/bootstrap_comparisons.csv)、[pit_histograms.csv](file:///D:/pycharm文件/ml_project/01/Austin-Crime-Analytics-release/research_extension/phase10a/pit_histograms.csv)、[pit_seed_sensitivity.csv](file:///D:/pycharm文件/ml_project/01/Austin-Crime-Analytics-release/research_extension/phase10a/pit_seed_sensitivity.csv)、[zero_calibration_by_intensity.csv](file:///D:/pycharm文件/ml_project/01/Austin-Crime-Analytics-release/research_extension/phase10a/zero_calibration_by_intensity.csv) | 综合概率指标、4/13/26 周配对 Bootstrap、20 箱 PIT 密度、5 种子稳健性与强度分层零校准 |
| 出版级图表 | [fig1_nb_solver_convergence.png](file:///D:/pycharm文件/ml_project/01/Austin-Crime-Analytics-release/research_extension/phase10a/fig1_nb_solver_convergence.png)、[fig2_prob_metrics_and_oof_alpha.png](file:///D:/pycharm文件/ml_project/01/Austin-Crime-Analytics-release/research_extension/phase10a/fig2_prob_metrics_and_oof_alpha.png)、[fig3_pit_and_coverage_p10a.png](file:///D:/pycharm文件/ml_project/01/Austin-Crime-Analytics-release/research_extension/phase10a/fig3_pit_and_coverage_p10a.png) | 求解器收敛与精度对齐图、概率指标与 OOF $\hat{\alpha}_q$ 演化图、PIT 与覆盖-锐度权衡图 |
| 回归测试报告 | [test_results.csv](file:///D:/pycharm文件/ml_project/01/Austin-Crime-Analytics-release/research_extension/phase10a/test_results.csv) | 全项目 Phase 7.5 + 8A–8D + 9 + 10A 共 129 项测试逐条记录 |

### 5.2 全项目自动化回归测试汇总

为避免不同阶段同名模块冲突，全项目 7 个测试套件在独立 Python 子进程中顺序执行，最终汇总为 [test_results.csv](file:///D:/pycharm文件/ml_project/01/Austin-Crime-Analytics-release/research_extension/phase10a/test_results.csv)：

| 测试阶段 | 测试脚本 | 用例数 | 状态 | 核心覆盖范围 |
| :--- | :--- | :---: | :---: | :--- |
| **Phase 7.5** | `test_time.py` + `test_deep.py` | 45 | **45 passed** | 未来扰动防泄露、As-of 时间戳、标签成熟门控、缩放器/序列隔离 |
| **Phase 8A** | `phase8a/test_backtest.py` | 11 | **11 passed** | 季度滚动边界、特征对齐、精度修复、早停与未来重建测试 |
| **Phase 8B** | `phase8b/test_b.py` | 30 | **30 passed** | 残差/零概率/延迟完整性、自定义 IRLS 梯度/Hessian/GPU 等价与奇异保护 |
| **Phase 8C** | `phase8c/test_c.py` | 16 | **16 passed** | Global/Local Moran's I、CPU/CUDA 一致性、BH-FDR、时空 ACF 与封存隔离 |
| **Phase 8D** | `phase8d/test_d.py` | 15 | **15 passed** | 神经网络早停重放、跨臂超参一致性、误差分解与交付物核查 |
| **Phase 9** | `phase9/test_p9.py` | 6 | **6 passed** | 空间权重审计、100 倍原始/面板未来扰动、两阶段重拟合零泄露审计 |
| **Phase 10A** | `phase10a/test_p10a.py` | 6 | **6 passed** | NB2 $\beta$/$\theta$ 有限差分精度 ($<10^{-7}$)、分块等价 ($<10^{-12}$)、Observed Newton vs Fisher vs `statsmodels`、离散 RPS/PIT/Jensen 零校准 CPU/CUDA 与 SciPy 一致性、12 季 OOF 严格防泄露、94,671 行对齐与 `2024-07-01+` 封存隔离 |
| **合计** | **全项目回归套件** | **129** | **129 passed (0 failed, 0 skipped)** | **零回归，全部契约与红线约束通过** |
