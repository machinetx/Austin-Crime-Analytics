# Phase 8D · 训练损失函数与 Early Stopping 评价指标失配的受控实验报告

**最终状态：`READY`**。在严格控制架构、初始化种子（42）、`float64` 中心化缩放、双重成熟门控时间切分、优化器与 Batch 顺序完全一致的前提下，完成 **6 组核心实验 × 12 个季度 = 72 次受控拟合**（外加 1 组 12 季扩展轮次诊断对照），全验证期每组精确对齐 94,671 行（603 CBG × 157 周）。实验证实：**Early Stopping 指标失配（以瞄准条件中位数的 MAE 截停瞄准条件均值的 MSE 训练）单独解释了 Phase 8A `MLP-MSE` 系统性低估的 70.3%**（以及相对 XGBoost 额外低估量的 78.4%）。全项目回归测试（Phase 7.5 + 8A + 8B + 8C + 8D）共 **117 项全部通过（0 失败，0 跳过）**。

---

## 1. 核心研究问题与实验设计

Phase 8A/8B/8C 揭示了一个看似矛盾的现象：`MLP-MSE (Corrected)` 在 2017–2019 验证期取得最低 MAE（`0.79907`），却伴随严重的系统性负偏差（`Mean Bias = -0.17242`，总量低估 ~19.9%）、较差的 RMSE（`1.47259`）与 Poisson Deviance（`1.30485`），且平均仅训练 **1.67 个 epoch** 即触发最优早停。

本阶段检验核心假设：**上述严重低估与过早停止在多大程度上源于“训练损失瞄准条件均值（MSE / Poisson NLL）”与“早停指标瞄准条件中位数（MAE）”的目标失配？**

### 1.1 受控 6 组实验矩阵

所有实验均严格复用 Phase 8A 的 `A/180` 季度扩展窗口（2017Q1–2019Q4 共 12 季）、双重成熟门控切分（`phase8a/train.py::splits(d)`）、`MLP(hidden=[64,32], emb=8, dropout=0.1, Softplus+1e-6)`、`AdamW(lr=0.001, weight_decay=0.01)`、`batch=4096`、`clip=5.0`、`max_epochs=8`、`patience=2`、`min_delta=1e-5` 与 `float64` 中心化标准化；**唯一自变量为 Training Loss 与 Early Stopping Metric**（`2024-07-01` 及以后候选独立期继续严格封存）。

| 实验代号 | 代码标识 | Training Loss | Early Stopping Metric | 历史对照映射与研究角色 |
| :--- | :--- | :--- | :--- | :--- |
| **Arm A (Baseline)** | `arm_a_mse_mae` | MSE | MAE | 精确复现 Phase 8A `mse_corrected`（预测最大差 `0.000e+00`） |
| **Arm B** | `arm_b_mse_mse` | MSE | **MSE** | 均值目标对齐：检验消除早停失配能否消除低估 |
| **Arm C** | `arm_c_mse_dev` | MSE | **Poisson Deviance** | 计数似然选模对 MSE 训练的影响（截断下界 $10^{-6}$） |
| **Arm D** | `arm_d_pois_mae` | Poisson NLL | **MAE** | 精确复现 Phase 8A `poisson_corrected`（预测最大差 `0.000e+00`），反向检验 MAE 早停对 Poisson 训练的污染 |
| **Arm E** | `arm_e_pois_pois` | Poisson NLL | **Poisson NLL** | 全新对齐的计数似然神经网络基准 |
| **Arm F (Median Ref)** | `arm_f_l1_mae` | **L1 (MAE)** | **MAE** | 纯条件中位数理论参照，定位 Arm A 在均值与中位数间的位置 |

> **关键代码核查发现（Phase 8A 历史对齐）**：审查 [phase8a/train.py](file:///D:/pycharm文件/ml_project/01/Austin-Crime-Analytics-release/research_extension/phase8a/train.py#L104-L108) 发现，Phase 8A 的 `mse_corrected` 与 `poisson_corrected` **均使用了 `MAE` 作为 Early Stopping 指标**。本阶段自检与全期核验确认：**Arm A 与 Phase 8A `mse_corrected`、Arm D 与 Phase 8A `poisson_corrected` 在全部 12 季的 `init_hash`、`best_epoch`、`stop_epoch` 及 94,671 行预测值上均精确对齐（最大绝对差 `< 1e-5`，首季 `0.000e+00`）**。这也直接解释了为何 Phase 8A 中 `poisson_corrected` 仍存在 `-0.07076` 负偏差——它同样受到了 MAE 早停的污染；而 **Arm E (`Poisson NLL + Poisson NLL`)** 才是首次实现的完全对齐的 Poisson 神经网络基准。

---

## 2. 六组核心实验结果与统计检验

### 2.1 全验证期总体指标（2017–2019，$N = 94,671$）

数据来源：[model_metrics.csv](file:///D:/pycharm文件/ml_project/01/Austin-Crime-Analytics-release/research_extension/phase8d/model_metrics.csv)（注：Bias 口径统一为 $\text{Predicted} - \text{Actual}$，负值表示低估；校准比为 $\sum y / \sum \hat{\mu}$；Hit/Lift 为周等权宏平均）。

| 模型 / 实验组 | MAE | RMSE | Mean Poisson Deviance | Mean Bias | 校准比 $\sum y / \sum \hat{\mu}$ | Hit@5% | Hit@10% | Hit@20% | Lift@10% | 平均 Best Ep | 平均 Stop Ep |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Arm A (`MSE+MAE`)** | 0.79907 | 1.47259 | 1.30485 | **−0.17242** | 1.1991 | 0.25683 | 0.37168 | 0.53167 | 3.6741 | 1.67 | 3.50 |
| **Arm B (`MSE+MSE`)** | 0.80946 | **1.42337** | 1.20609 | **−0.05117** | **1.0518** | 0.25879 | 0.37549 | **0.53887** | 3.7118 | 6.67 | 7.83 |
| **Arm C (`MSE+Dev`)** | 0.80836 | **1.42251** | 1.20552 | **−0.05369** | 1.0545 | 0.25874 | 0.37518 | 0.53869 | 3.7088 | 7.00 | 7.83 |
| **Arm D (`Pois+MAE`)** | 0.80459 | 1.44589 | 1.21132 | −0.07076 | 1.0731 | 0.25795 | 0.37478 | 0.53799 | 3.7048 | 5.75 | 7.00 |
| **Arm E (`Pois+Pois`)** | 0.80415 | 1.43666 | **1.20296** | **−0.05387** | 1.0547 | **0.25913** | **0.37551** | 0.53871 | **3.7120** | 7.33 | 8.00 |
| **Arm F (`L1+MAE`)** | **0.74553** | 1.50785 | 2.27839 | **−0.36457** | 1.5411 | 0.25818 | 0.37425 | 0.53845 | 3.6996 | 6.75 | 7.75 |
| *XGBoost (Phase 8A)* | *0.80915* | *1.39295* | *1.18957* | *−0.01779* | *1.0174* | *0.25894* | *0.37616* | *0.53943* | *3.7184* | *—* | *—* |
| *Poisson GLM (Phase 8A)* | *0.84088* | *1.51630* | *1.24942* | *−0.02980* | *1.0295* | *0.25617* | *0.37463* | *0.53635* | *3.7033* | *—* | *—* |

### 2.2 配对时间分块 Bootstrap 检验（复用 `phase8a/indices.npz`，5,000 次）

下表汇总主块长 **13 周**的配对差值（`model_a - model_b`）及 95% 百分位置信区间；4 周与 26 周敏感性结果见 [bootstrap_comparisons.csv](file:///D:/pycharm文件/ml_project/01/Austin-Crime-Analytics-release/research_extension/phase8d/bootstrap_comparisons.csv)（所有核心显著性结论在 4/13/26 周三种块长下高度稳健）。

| 配对对比 (`A - B`) | 指标 | 差值 $\Delta$ | 13 周 95% CI | 排除零 (13w) | 4w / 26w 一致性 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Arm B (`MSE+MSE`) − Arm A (`MSE+MAE`)** | Bias | **+0.12124** | `[+0.09351, +0.14414]` | **是** | 4w/26w 均显著 |
| | RMSE | **−0.04922** | `[−0.06435, −0.02447]` | **是** | 4w/26w 均显著 |
| | Deviance | **−0.09876** | `[−0.11437, −0.07561]` | **是** | 4w/26w 均显著 |
| | MAE | +0.01039 | `[+0.00410, +0.01740]` | **是** | 4w/26w 均显著 |
| | Hit@10% | **+0.00381** | `[+0.00217, +0.00572]` | **是** | 4w/26w 均显著 |
| **Arm D (`Pois+MAE`) − Arm E (`Pois+Pois`)** | Bias | **−0.01690** | `[−0.03128, −0.00494]` | **是** | 4w/26w 均显著 |
| | RMSE | **+0.00923** | `[+0.00001, +0.01747]` | **是** | 4w 显著 / 26w 边缘跨零 |
| | Deviance | **+0.00836** | `[+0.00167, +0.01640]` | **是** | 4w/26w 均显著 |
| | MAE | +0.00045 | `[−0.00125, +0.00227]` | 否 | 三块长均不显著 |
| **Arm B (`MSE+MSE`) − Arm E (`Pois+Pois`)** | Bias | +0.00269 | `[−0.00290, +0.00794]` | 否 | 三块长均无差异 |
| | RMSE | −0.01329 | `[−0.03210, +0.00208]` | 否 | 三块长均无差异 |
| | Deviance | +0.00313 | `[−0.00151, +0.00601]` | 否 | 4w/13w 含零 |
| | MAE | +0.00531 | `[+0.00393, +0.00645]` | **是** | 4w/26w 均显著 |
| **Arm B (`MSE+MSE`) − XGBoost** | Bias | −0.03339 | `[−0.04140, −0.02407]` | **是** | 4w/26w 均显著 |
| | RMSE | +0.03042 | `[+0.00741, +0.05549]` | **是** | 4w/26w 均显著 |
| | Deviance | +0.01653 | `[+0.01095, +0.02290]` | **是** | 4w/26w 均显著 |
| | MAE | +0.00031 | `[−0.00099, +0.00224]` | 否 | 三块长均无差异 |
| | Hit@10% | −0.00067 | `[−0.00155, +0.00055]` | 否 | 三块长均无差异 |
| **Arm E (`Pois+Pois`) − XGBoost** | Bias | −0.03608 | `[−0.04293, −0.02882]` | **是** | 4w/26w 均显著 |
| | RMSE | +0.04371 | `[+0.00605, +0.08766]` | **是** | 4w/26w 均显著 |
| | Deviance | +0.01340 | `[+0.00584, +0.02377]` | **是** | 4w/26w 均显著 |
| | MAE | **−0.00500** | `[−0.00583, −0.00351]` | **是** | 4w/26w 均显著 |
| | Hit@10% | −0.00065 | `[−0.00179, +0.00098]` | 否 | 三块长均无差异 |

### 2.3 GPU 批量 IRLS Poisson 校准回归（$\log E[Y] = a + b \log \hat{\mu}$，13 周 95% CI）

复用 `phase8b/solvers.py` 的 CUDA 批量求解器对 6 组实验及 XGBoost 各执行 5,000 次重采样校准（共 35,000 次拟合，**100% 收敛**，随机抽检与 CPU IRLS 系数最大误差 `< 1e-7`），详见 [calibration_metrics.csv](file:///D:/pycharm文件/ml_project/01/Austin-Crime-Analytics-release/research_extension/phase8d/calibration_metrics.csv)。

| 模型 | 校准截距 $a$（理想 = 0）[13 周 95% CI] | 校准斜率 $b$（理想 = 1）[13 周 95% CI] | 总体校准比 $\sum y / \sum \hat{\mu}$ [13 周 95% CI] |
| :--- | :---: | :---: | :---: |
| **Arm A (`MSE+MAE`)** | `0.2342` `[0.1946, 0.2629]` | `0.8528` `[0.8373, 0.8829]` | `1.1991` `[1.1596, 1.2352]` |
| **Arm B (`MSE+MSE`)** | **`0.0412`** `[0.0077, 0.0742]` | **`1.0220`** `[1.0138, 1.0403]` | **`1.0518`** `[1.0155, 1.0870]` |
| **Arm C (`MSE+Dev`)** | **`0.0442`** `[0.0154, 0.0739]` | **`1.0211`** `[1.0125, 1.0384]` | **`1.0545`** `[1.0185, 1.0888]` |
| **Arm D (`Pois+MAE`)** | `0.0724` `[0.0439, 0.0989]` | `0.9956` `[0.9866, 1.0123]` | `1.0731` `[1.0471, 1.1018]` |
| **Arm E (`Pois+Pois`)** | **`0.0491`** `[0.0185, 0.0787]` | **`1.0099`** `[1.0013, 1.0258]` | **`1.0547`** `[1.0226, 1.0873]` |
| **Arm F (`L1+MAE`)** | `0.5474` `[0.5066, 0.5827]` | `0.3934` `[0.3835, 0.4106]` | `1.5411` `[1.4832, 1.5944]` |
| *XGBoost (Phase 8A)* | *`0.0029`* *`[-0.0237, 0.0311]`* | *`1.0314`* *`[1.0233, 1.0455]`* | *`1.0174`* *`[0.9923, 1.0471]`* |

修复早停指标失配后，`MLP-MSE` 的校准截距从 `0.2342` 骤降至 `0.0412`（降幅 82.4%），校准斜率从严重扁平的 `0.8528` 恢复至接近理想的 `1.0220`（甚至比 XGBoost 的 `1.0314` 更贴近 `1.0`）；对齐后的 Poisson 神经网络（Arm E）斜率达到 **`1.0099`**，截距降至 `0.0491`。

![Factorial comparison](fig2_factorial_metrics_bias.png)

---

## 3. 核心机制检验：四个研究问题的直接回答

### 3.1 Early Stopping 指标失配解释了多少比例的 MLP-MSE 系统性低估？

- **直接归因比例**：将 `MLP-MSE` 的早停指标从 `MAE` 改为对齐的 `MSE`（Arm B − Arm A），全期 Mean Bias 由 `-0.17242` 收敛至 `-0.05117`（$\Delta = +0.12124$，95% CI `[+0.09351, +0.14414]`），**单独解释了 MLP-MSE 总低估量的 70.3%**，以及**相对 XGBoost 额外低估量（`-0.15463`）的 78.4%**。采用 `Poisson Deviance` 早停（Arm C）同样消除了 **68.9%** 的系统性低估（Bias `-0.05369`）。
- **反向因果验证**：在 Poisson NLL 训练下强加 MAE 早停（Arm D vs Arm E），平均最优轮次从 `7.33` 被压缩至 `5.75`（例如 `2017Q4` 被截停在第 1 轮、`2018Q1` 与 `2019Q4` 截停在第 3 轮），显著诱发额外 `-0.01690` 负 Bias（95% CI `[-0.03128, -0.00494]`），同时推高 RMSE（`+0.00923`）和 Poisson Deviance（`+0.00836`）。
- **剩余 `-0.051` 偏差的受控诊断排查（触发 `|Bias(Arm B)| = 0.05117 > 0.05` 条件）**：
  - 按协议追加 1 组 12 季诊断对照（`diag_b_mse_mse_ep20`：沿用 Arm B 全部设置，仅将 `max_epochs` 增至 `20`、`patience` 增至 `5`，见 [diagnostic_arm_b_ep20_summary.csv](file:///D:/pycharm文件/ml_project/01/Austin-Crime-Analytics-release/research_extension/phase8d/diagnostic_arm_b_ep20_summary.csv)）。
  - 结果：平均最优轮次由 `6.67` 升至 `12.08`，RMSE（`1.42337 -> 1.41666`）、Deviance（`1.20609 -> 1.20229`）与 MAE（`0.80946 -> 0.80604`）均进一步改善，但**全期 Mean Bias 仍为 `-0.05513`**（与 Arm B `-0.05117`、Arm C `-0.05369`、Arm E `-0.05387` 高度一致），排除了“8 轮预算截断”假设。
  - **真正根源（宏观趋势漂移 × 39 周双重门控滞后）**：年度分解与训练窗口核查（[diagnostic_recency_gap.csv](file:///D:/pycharm文件/ml_project/01/Austin-Crime-Analytics-release/research_extension/phase8d/diagnostic_recency_gap.csv)）清晰揭示：
    - **2017 年**（周均案件 `0.9587`，平稳期）：Arm B（`+0.00821`）、Arm C（`-0.00284`）、Arm E（`-0.00364`）及扩展诊断对照（`+0.00235`）均**已基本实现零偏差**（甚至优于 XGBoost 的 `+0.02694`）；
    - **2018–2019 年**（`2018Q3–2019Q4` 奥斯汀周均案件由 `0.946` 骤升至 `1.158–1.173`，2019 年均值 `1.1339` 较 2017 年高 **+18.3%**）：即便是使用全量成熟数据 `a` 的 XGBoost 与 Poisson GLM 也出现 `-0.0495` / `-0.0552`（2018）和 `-0.0302` / `-0.0480`（2019）的负偏差；而神经网络因内部验证留出 13 周 + 二次 187 天成熟截断，其梯度更新末端 `last_gradient_week` 恒定滞后 XGBoost **整整 39 周（约 9 个月）**（例如 `2019Q4` 拟合时，XGBoost 已见到截至 `2019-04-01` 的高发数据，而 MLP 梯度训练止步于 `2018-07-02`，完全早于 2018Q3 起的抬升潮），从而额外叠加约 `-0.033` 至 `-0.036` 的时间近时滞后偏差。

### 3.2 Epoch 轨迹曲线是否证实了“早期低估迎合 MAE、后期均值回归被早停拦截”？

**完全证实**。下表为 MSE 训练（Arms A/B/C 共享完全一致的 1–8 轮训练轨迹）与 Poisson NLL 训练（Arms D/E）在 12 个季度的内部验证均值演化（详见 [epoch_trajectories.csv](file:///D:/pycharm文件/ml_project/01/Austin-Crime-Analytics-release/research_extension/phase8d/epoch_trajectories.csv)）：

| Epoch | MSE 训练：`val_mae` | MSE 训练：`val_mse` | MSE 训练：`val_dev` | MSE 训练：`val_bias` | Pois 训练：`val_mae` | Pois 训练：`val_dev` | Pois 训练：`val_bias` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **0.78256 (Min)** | 1.65795 | 1.29104 | **−0.17719** | 0.80155 | 1.23477 | −0.11582 |
| **2** | 0.78692 (↑) | 1.61151 (↓) | 1.21773 (↓) | −0.10765 | 0.79730 | 1.19885 | −0.05350 |
| **3** | 0.79102 (↑) | 1.59001 (↓) | 1.19586 (↓) | −0.06730 | 0.79446 | 1.18848 | −0.04058 |
| **5** | 0.79546 (↑) | 1.57571 (↓) | 1.18505 (↓) | −0.03485 | 0.79278 | 1.18297 | −0.03105 |
| **7** | 0.79604 (↑) | **1.56337 (Min)** | **1.18174 (Min)** | **−0.02596** | 0.79169 | **1.18000 (Min)** | **−0.02979** |
| **8** | 0.79405 | 1.56766 | 1.18224 | −0.03672 | **0.79075 (Min)** | 1.18113 | −0.03751 |

机制闭环清晰可见（见 `fig1_epoch_bias_tradeoff.png`）：
1. **Epoch 1 初始欠拟合偏低**：随机初始化后的 `Softplus` 输出在首轮尚未爬升至右偏计数分布的条件均值，导致 `val_mean_bias = -0.17719`；但由于数据中 52.1% 为零计数（条件中位数为 0），这种严重偏低的预测反而“歪打正着”地迎合了 MAE，使 `val_mae` 在 **Epoch 1 即达到全周期最低点**（`0.78256`）。
2. **Epoch 2–7 均值回归与 MAE 反弹的反向剪刀差**：随着 MSE 梯度继续优化，模型向条件均值收敛，`val_mean_bias` 从 `-0.177` 迅速收敛至 `-0.026`，`val_mse` 下降 5.7%，`val_poisson_deviance` 下降 8.5%；但预测抬升同步增加了零值行的绝对误差，推动 `val_mae` 一路攀升至 `0.79604`。
3. **早停截停**：`MAE` 早停因此把 `val_mae` 的必然抬升误判为“过拟合”，在 12 季中有 10 季于第 1 轮锁定权重并在第 3 轮终止训练（平均 `best_epoch = 1.67`），将 MSE 模型永久冻结在欠拟合低估态。
4. **条件中位数定位（Arm F）**：纯 L1 训练（`Arm F`）持续压低 `val_mae` 至 `0.728`（全验证期 `0.74553`），但将 `Bias` 推向 `-0.36457`、Poisson Deviance 恶化至 `2.27839`；Arm A 的 Bias（`-0.17242`）恰好落在对齐均值模型（`-0.051`）与纯条件中位数模型（`-0.365`）的中间截停位置。

![Epoch Bias Tradeoff](fig1_epoch_bias_tradeoff.png)

### 3.3 Training Loss 与 Early Stopping 的独立贡献拆解

通过 6 组受控矩阵可将二者的独立效应严格分离：

1. **Early Stopping 指标的独立贡献（固定 Loss）**：
   - 在 MSE 训练下，ES 指标是**决定性主效应**：从 MAE 改为 MSE（或 Poisson Deviance）一次性带来 Bias 改善 `+0.121`（+70.3% 纠偏）、RMSE 降低 `-0.0492`、Deviance 降低 `-0.0988`、Hit@10% 显著提升 `+0.38 pp`，代价仅为 MAE 回归至真实均值水平（`+0.0104`）。
   - 在 Poisson NLL 训练下，ES 失配仍具统计显著的负向效应（Bias 恶化 `-0.0169`、RMSE 恶化 `+0.0092`、Deviance 恶化 `+0.0084`），但幅度显著小于 MSE（约 1/7），原因是 Poisson NLL 的对数似然梯度在首轮即可更快拉升预测水平（Epoch 1 内部验证 Bias `-0.116` vs MSE `-0.177`），减轻了与 MAE 的剪刀差冲突。
2. **Training Loss 的独立贡献（固定对齐 ES）**：
   - 当 ES 与 Loss 对齐后，**MSE（Arm B）与 Poisson NLL（Arm E）在 Bias、Calibration Ratio、RMSE、Poisson Deviance 及 Hit@10% 上均无统计显著差异**（13 周 Bootstrap 95% CI 全部跨零）；仅在 MAE 上 Poisson NLL 显著优于 MSE（`-0.00531`，`0.80415` vs `0.80946`），且校准斜率更接近 1（`1.0099` vs `1.0220`）。
   - 相比之下，将 Loss 替换为 L1（Arm F）会引发灾难性的概率校准崩溃（Deviance `+1.07`、Bias `-0.365`、斜率 `0.393`），再次证明 L1 不适用于高右偏、零膨胀的犯罪计数风险预测。
3. **修复失配后 MLP 与 XGBoost 的真实差距**：
   - **业务热点捕获率打平**：修复失配后，Arm B（Hit@10% `0.37549`）与 Arm E（`0.37551`）已与 XGBoost（`0.37616`）**无统计显著差异**（13 周 95% CI 跨零）。
   - **MAE 打平或反超**：Arm B MAE（`0.80946`）与 XGBoost（`0.80915`）无显著差异；Arm E MAE（`0.80415`）显著低于 XGBoost（`-0.00500`）。
   - **尾部精度与宏观校准仍有差距**：XGBoost 在 RMSE（`-0.0304` vs Arm B）、Deviance（`-0.0134` vs Arm E）和 Mean Bias（`-0.0178` vs `-0.051 ~ -0.054`）上仍保持统计显著领先，核心原因在于树模型对极端高发尾部（$Y \ge 10$）的非线性拟合以及神经网络承受的 39 周双重门控滞后。

### 3.4 零值 / 非零值与历史强度分组误差分解

数据来源：[error_decomposition.csv](file:///D:/pycharm文件/ml_project/01/Austin-Crime-Analytics-release/research_extension/phase8d/error_decomposition.csv)（严格满足可加性：$\sum \text{mae\_part} = \text{MAE}$、$\sum \text{mse\_part} = \text{RMSE}^2$、$\sum \text{bias\_part} = \text{Bias}$）。

| 模型 | $Y=0$ 组（52.13%）预测均值 / `mae_part` / `bias_part` | $Y>0$ 组（47.87%）预测均值 / `mae_part` / `bias_part` | 净 Bias |
| :--- | :---: | :---: | :---: |
| **Arm A (`MSE+MAE`)** | `0.4439` / `0.2314` / `+0.2314` | `1.3253` / `0.5677` / `-0.4038` | `−0.1724` |
| **Arm B (`MSE+MSE`)** | `0.5714` / `0.2979` / `+0.2979` | `1.4398` / `0.5116` / `-0.3490` | `−0.0512` |
| **Arm E (`Pois+Pois`)** | `0.5626` / `0.2933` / `+0.2933` | `1.4437` / `0.5109` / `-0.3471` | `−0.0539` |
| **Arm F (`L1+MAE`)** | `0.2492` / `0.1299` / `+0.1299` | `1.1360` / `0.6157` / `-0.4944` | `−0.3646` |
| *XGBoost (Phase 8A)* | *`0.5896` / `0.3073` / `+0.3073`* | *`1.4897` / `0.5018` / `-0.3251`* | *`−0.0178`* |

- **零值/非零值权衡机制**：Arm A 之所以取得 `0.7991` 的低 MAE，完全是以牺牲非零值（实际发案样本）的准确率为代价换取零值组的小误差（$Y=0$ 组 `mae_part` 比 Arm B 低 `0.0664`，但 $Y>0$ 组 `mae_part` 高 `0.0561`、`mse_part` 高 `0.1879`）。Arm F 将该偏置推向极致：$Y=0$ 预测均值被压至 `0.2492`，导致 $Y>0$ 组平均低估 `-1.0328`。修复早停失配后，Arm B 与 Arm E 的误差结构全面向 XGBoost 靠拢。
- **按历史 52 周强度分组的 Bias 改善**：在占比最高的中低强度区间 `[0.25, 0.5)`、`[0.5, 1)` 与 `[1, 2)`，Arm A 的组内低估分别高达 `-0.1198`、`-0.2172`、`-0.2541`；切换至 Arm B 后骤降至 `-0.0044`、`-0.0464`、`-0.0822`（降幅 68%–96%），Arm E 同样降至 `-0.0131`、`-0.0383`、`-0.0771`。在高强度尾部 `[2, 4)` 与 `[4, 8)`（高离散、含市中心热点），所有神经网络仍存在约 `-0.19` 至 `-0.38` 的低估（反映过度离散与 2018–2019 高峰漂移），为 Phase 10 引入负二项（NB2）分布与 Phase 12 空间图卷积提供了明确改进靶点。

![Zero Non-Zero Decomposition](fig3_zero_nonzero_decomposition.png)

---

## 4. 对 Phase 10（NB 神经网络）与 Phase 12（ST-GNN）的硬性规范

基于本阶段受控实验与诊断证据，对后续深度模型研究确立以下 **四项强制规范**：

1. **严格同构选模原则（禁止 MAE 跨目标早停）**：
   - 严禁使用 `MAE` 作为任何条件均值或计数似然深度模型（MSE、Poisson、NB2、ST-GNN）的 Early Stopping 指标或超参筛选准则。
   - **Phase 10（NB2-MLP）** 必须统一使用 **验证集 NB2 Negative Log-Likelihood**（配合 `Softplus` 或 `exp` 链接确保均值与离散参数 $\alpha > 0$）执行 Early Stopping 与模型选择。
   - **Phase 12（ST-GNN）** 必须使 Early Stopping 指标与训练损失保持严格同构（如 `NB2 NLL -> Val NB2 NLL` 或 `Poisson NLL -> Val Poisson Deviance`）。
2. **废弃“单 MAE 选模”，执行多维主评估门槛**：
   - MAE 仅保留为辅助展示指标，严禁作为主选模标准（Arm F 证明单看 MAE 会选出校准崩溃的病态模型）。
   - 主选模与对比必须同时报告并通过：**Proper Scoring Rule（NB2/Poisson Deviance、RMSE）+ 校准三元组（Mean Bias、总量比 $\sum y/\sum \hat{\mu}$、IRLS 截距 $a$ / 斜率 $b$）+ 业务热点指标（Hit@10% / Lift@10%）**。
3. **消除 39 周双重成熟门控滞后 + 放宽轮次预算**：
   - 针对神经网络因内部留出 `h` + 二次成熟门控导致的 39 周近时滞后，建议 Phase 10 / Phase 12 采用 **两阶段协议**：先在双重门控 `(tr, h)` 上以对齐指标确定最优 `best_epoch` / 超参，再以该选定轮次在**全量成熟训练集 `a` 上执行最终拟合**（与 XGBoost/GLM 享有完全一致的训练近时窗口，且严格零泄露）。
   - 将深度模型 `max_epochs` 预算由 `8` 适度放宽至 `16–20`（`patience = 3–4`），避免似然收敛在第 8 轮被硬性截断（本阶段诊断 Arm B+ 在第 12 轮左右才达到验证集 MSE 最优）。
4. **训练轨迹全量落盘验收制度**：
   - Phase 10 与 Phase 12 的每次神经网络训练均须逐轮记录 `train_loss`、对齐验证损失、`val_mae`、`val_mean_bias`（`Predicted - Actual`）及校准比，纳入自动化测试校验。

---

## 5. 自动化测试与交付清单

- **Phase 8D 新增测试（[test_d.py](file:///D:/pycharm文件/ml_project/01/Austin-Crime-Analytics-release/research_extension/phase8d/test_d.py)）**：15 项全部通过（9.24s），覆盖 Early Stopping 人工构造曲线单元测试（5 项）、跨组超参/初始化/Batch 顺序一致性、同 Loss 轨迹等价性、早停回放一致性、Arm A/D 与 Phase 8A 历史精确对齐、6 组 × 94,671 行输出完整性、封存期（`< 2024-07-01`）与双重成熟门控隔离、误差分解严格可加性、周聚合等价性、Bootstrap/IRLS 校准收敛与精度核验。
- **全项目历史回归测试（[test_results.csv](file:///D:/pycharm文件/ml_project/01/Austin-Crime-Analytics-release/research_extension/phase8d/test_results.csv)）**：
  - Phase 7.5：`45 passed`（49.54s）
  - Phase 8A：`11 passed`（60.83s）
  - Phase 8B：`30 passed`（8.42s）
  - Phase 8C：`16 passed`（12.71s）
  - Phase 8D：`15 passed`（9.24s）
  - **合计：117 passed, 0 failed, 0 skipped（零回归）**。
- **全部交付文件（均位于 `research_extension/phase8d/`，未修改 Phase 1–8C 任何文件）**：
  - 代码：`train_d.py`、`evaluate_d.py`、`diagnostic_b.py`、`plots_d.py`、`test_d.py`
  - 数据表：`validation_predictions.parquet`、`model_metrics.csv`、`epoch_trajectories.csv`、`calibration_metrics.csv`、`error_decomposition.csv`、`bootstrap_comparisons.csv`、`test_results.csv`（另含辅助明细 `training_manifest.csv`、`weekly_statistics.csv`、`annual_metrics.csv`、`quarterly_metrics.csv`、`diagnostic_arm_b_ep20_summary.csv`、`diagnostic_recency_gap.csv`）
  - 图表：`fig1_epoch_bias_tradeoff.png`、`fig2_factorial_metrics_bias.png`、`fig3_zero_nonzero_decomposition.png`
  - 报告：`loss_es_mismatch_report.md`

---

## 6. 局限性

1. 本阶段采用单一种子（`seed=42`）以严格对齐 Phase 8A 协议，Bootstrap 95% CI 刻画时间分块抽样不确定性，不含多种子重训方差。
2. 所有评估基于 2017–2019 历史回测期（已用于前期研究），`2024-07-01` 起候选独立期保持严格封存，外部泛化留待后续统一检验。
3. 本阶段严格聚焦 Loss 与 Early Stopping 失配机制，未提前引入负二项（NB2）分布或时空图神经网络（留待 Phase 10 与 Phase 12）。
