from common import *
from PIL import Image
import xml.etree.ElementTree as ET
def tab(d):
    def fmt(v):
        if pd.isna(v):return '—'
        if isinstance(v,float):return f'{v:.5g}'
        return str(v)
    return '\n'.join(['|'+'|'.join(d.columns)+'|','|'+'---|'*len(d.columns)]+['|'+'|'.join(map(fmt,row))+'|' for row in d.itertuples(index=False,name=None)])
def allrows(k):return read(k).query("dim=='all'")
ci=read('bootstrap_results')
bm=read('solver_benchmark')
b=bm[bm['size']==100].set_index('solver')
print(bm[['size','solver','total','throughput','reference_speedup','numpy_speedup','peak_rss','peak_gpu','rate','error']].to_string(index=False))
assert len(bm)==18 and bm.rate.min()==1
assert len(read('test_results'))==86 and read('test_results').status.eq('pass').all()
assert sum(len(pd.read_parquet(f,columns=['ll'])) for f in R.glob('fits_*.parquet'))==75000
for f in ['benchmark','distribution','errors','calibration','delay']:Image.open(G/(f+'.png')).verify()
cal=read('calibration_metrics')
def interval(r):
    return f"{r.point:.5f} [{r.lower:.5f}, {r.upper:.5f}]"
c=ci.query("block==13 and metric in ['intercept','slope','ratio']").copy()
c['estimate_95']=c.apply(interval,axis=1)
save(c,'calibration_intervals')
sc=read('simulation_results')
h=read('feature_completeness').query("rule=='valid' and crime=='all' and intensity=='all'")
oracle=read('oracle_diagnostics').query("rule=='valid'")
out=read('error_decomposition').query("model=='mse_corrected' and dim=='actual'")
out=out.set_index('group').loc[['0','1','2','3-4','5-9','10+']].reset_index()
doc=rf"""# Austin Crime Analytics · Phase 8B 统计诊断与自定义数值优化

## 1. Executive Summary

**READY**。以 Poisson 样本外预测为条件基准，观察到明显的额外变异与零值缺口。建议优先评估负二项模型。短期报告不完整值得单独研究，但完整历史值并不自动降低预测误差。MLP-MSE 的 MAE 优势来自零值组，伴随更强的总体低估。自定义 CUDA 批量求解完成 75,000 次校准，未出现失败。

## 2. 研究问题与数据范围

A / 180 天。2017-01-02 至 2019-12-30 共 157 个周一起点，603 个固定 CBG。五模型的 473,355 行先核对键与目标，再取 94,671 个唯一观测。末周覆盖至 2020-01-05。2016-01-04 起的一年仅为历史窗口。2020–2024 比较集未用于本轮估计，原始报告日严格早于 2024-07-01。旧回归测试单独重放。未重训预测模型。

预测时仅使用当地周一前已报告的记录，历史强度取已核验 as-of 52 周均值，固定切点 0.25、0.5、1、2、4、8。首档代码下界 −1 实际始于 0。成熟标签、实际值分组、校准及 Oracle 全是事后分析。poisson_corrected 指修复精度的 MLP-Poisson，mse_corrected 指 MLP-MSE 修复版，poisson 指传统 Poisson。

## 3. 案件分布

{tab(read('distribution_summary').query("dim in ['all','crime']")[['group','n','mean','variance','vmr','zero','median','p95','p99','maximum']])}

四类逐行合计与成熟目标完全一致。总体样本方差均值比 3.553，偏度 20.24，超额峰度 1809.97。至少 10 件的 545 行仅占 0.576%，贡献总件数 7.60%、总体离差平方和 43.36%，以及修复 MLP-MSE 的 37.49% 平方误差。分布表方差分母为 n−1，条件混合矩使用 n。年度、季度、地区、类别、历史强度见 [分布明细](results/distribution_summary.csv)。

![Count diagnostics](figures/distribution.png)

## 4. 条件过度离散

Pearson 残差为 (y−μ)/√μ，偏差残差为 sign(y−μ)√[2(y log(y/μ)−y+μ)]，零计数的对数项为 0。按样本外 Pearson 残差平方均值诊断，不扣训练自由度，不套用训练期卡方检验。

{tab(allrows('dispersion_diagnostics')[['model','observed','predicted','variance','expected_variance','pearson','alpha']])}

分箱基准为 E[μ]+Var(μ)。Poisson 十分位中 9 组观察方差高于混合基准，最高组 17.20 对 11.15，最低组 0.196 对 0.291。总体 Pearson 1.388 的 13 周区间为 [1.272,1.544]。无条件离散包含地区和时间异质性，条件结果也可能包含均值失配。其余模型按 Poisson 工作分布探索。NB2 矩估计 α=Σ[(y−μ)²−μ]/Σμ²，另存 max(0,α)，不能据此确认真实生成分布。

## 5. 零值诊断

{tab(allrows('zero_probability')[['model','actual_zero','expected_zero','actual_rate','expected_rate','gap','oe','nb_rate']])}

逐行计算 exp(−μ) 后取平均。Poisson 低估 5.042 个百分点，603 区中 424 区为正缺口，区域间方向不同。以同样本 α 计算 exp[−log1p(αμ)/α]，α 接近零时使用 Poisson 极限。Poisson 均值搭配 NB2 后期望零值 52.55%，比实际高约 0.42 个百分点。该事后拟合支持研究额外离散，不足以识别结构零。MLP-MSE 工作分布反而高估零值。

## 6. IRLS 数学推导

令 η=Xβ，μ=exp(η)，a 为非负频数。忽略权重为零的行。加权对数似然与负对数似然为

$$ℓ(β)=Σ_i a_i[y_i η_i−exp(η_i)−log Γ(y_i+1)],  \quad J(β)=−ℓ(β).$$

由 dμ/dη=μ，得分 g=Xᵀ[a⊙(y−μ)]，负对数似然梯度 −g，Hessian H=Xᵀ diag(a⊙μ) X。对数似然二阶导为 −H，与 y 无关，所以规范对数链接下 Fisher 信息也为 H。Newton 解 Hδ=g，再以 β+tδ 更新。令 w=a⊙μ、z=η+(y−μ)/μ，最小化 Σwᵢ(zᵢ−xᵢᵀβ新)² 得 Hβ新=Xᵀ(w⊙z)=Hβ+g，故满步与 Newton 相同。W 只用于推导，代码不建 N×N 矩阵，也不求逆。

## 7. 自定义求解器

[solvers.py](solvers.py) 提供 solve 的 reference、newton、irls 三种路径及 PyTorch batch。参考路径单独调用 statsmodels。默认双精度，有首列常数时按加权均值的对数初始化截距。逐行广播加权，批量路径预计算行外积，用共享 X 和独立频数构造各自 Hessian。每个样本独立退出，结果含系数、对数似然、梯度无穷范数、迭代、条件数、回溯次数、状态和时间。批量 seconds 为摊销时间。

Armijo 系数 10⁻⁴，步长减半至多 40 次，用 expm1 计算增量。梯度阈值为 10⁻⁹ max(1,Σay)，参数阈值为 10⁻⁹(1+‖β‖∞)，似然阈值 10⁻¹⁰(1+|ℓ|)，批量用 Newton 减量评估剩余变化。至多 60 轮。拒绝越过 ±700 的线性预测，不静默截断。无正则惩罚。秩不足、全零、非有限、线搜索失败及分离单列状态；正响应设计不满秩时以线性可行方向检查有限 MLE。

## 8. 合成数据与压力实验

独立于 Austin 样本，种子 42、71，标准正态协变量加截距，真实系数等距取 −0.25 至 0.25，p 为 2、5、10。共 18 套设计、72 个求解结果。下表 RMSE 相对生成参数，数值差相对同数据的 statsmodels，二者含义不同。

{tab(sc.groupby('n').agg(mean_bias=('bias','mean'),coefficient_rmse=('rmse','mean'),max_solver_error=('numerical','max'),convergence=('converged','mean')).reset_index())}

极小均值约 0.001、大均值约 10⁵、权重跨十个数量级的压力样本均收敛。近共线设计曾使 NumPy 工作响应路径达到 60 轮上限。条件数超过 10⁸ 时改解加权增量最小二乘，复测成功，未改变目标。见 [初始](results/stress_original.csv) 和 [修复后](results/stress.csv)。全零、完全共线和分离例按预期拒绝。

## 9. 复杂度

单次迭代得分 O(Np)，构造 H 为 O(Np²)，解方程 O(p³)，回溯每试一次 O(N)（缓存 Xδ）。K 轮 B 个拟合总工作量 O(BK(Np²+p³))，另有预处理与异常设计可行性检查。NumPy 工作空间 O(Np+p²)，共享行外积的批量版约 O(Np²+C(N+p²)+B·157)，C 是块内拟合数。若直接传入完整频数矩阵则另需 O(BN)。并行降低墙钟时间及 Python 循环成本，未改变渐进工作量。

## 10. CPU/GPU 性能

AMD Ryzen 9 7845HX，4 线程，RTX 5070 Ti Laptop，Python 3.13.9，SciPy 1.16.3，Matplotlib 3.10.6，其余见 [环境](results/environment.json)。以真实 Poisson 预测和相同 13 周重采样前缀，预热后每规模重复三次，块大小 64。下表 total 为含输入传输的中位秒，spread 为三次总时间标准差。seconds 包含权重展开、求解、输出回传和封装，transfer 单列输入传输，CUDA 前后同步。CPU 内存为 10ms 采样进程 RSS，显存为 Torch 峰值分配，均以 MiB 计。参考 GLM 用严格偏差收敛容差 10⁻¹¹，停止条件与自定义实现不完全相同。

{tab(bm[['size','solver','total','spread','transfer','throughput','peak_rss','peak_gpu','reference_speedup','numpy_speedup']])}

100 个拟合时，相对同工作量 statsmodels，NumPy、Torch CPU、CUDA 加速分别为 {b.loc['numpy','reference_speedup']:.2f}、{b.loc['cpu','reference_speedup']:.2f}、{b.loc['cuda','reference_speedup']:.2f} 倍。500、1000 只与同规模 NumPy 对比。图中误差基准在这两档也切换为 NumPy。小批次会受到设备调度开销影响，计时含本机负载波动。不同实现的迭代计数规则不同。

![Benchmark](figures/benchmark.png)

## 11. 样本外预测校准

log E[Y]=a+b log μ，理想 a=0、b=1，ratio 为实际总量/预测总量。预测为零时对数输入下限 10⁻⁶，本次五模型均无零预测。下表为估计值及 13 周区间。

{tab(c.pivot(index='model',columns='metric',values='estimate_95').reset_index())}

XGBoost 的斜率略大于 1，修复 MLP-MSE 斜率低约 0.179、截距高约 0.231。后者总量比 1.199 表示实际比预测多约 19.9%。分位箱保留同分样本，固定区间与历史强度切点相同。gap 为实际减预测，Bias 反向。只作诊断，未在同一批样本宣称再校准收益。

![Calibration](figures/calibration.png)

## 12. MLP 低估分解

{tab(out[['group','n','prediction','actual','bias','mae','mae_part','mse_part','bias_part']])}

零值组占 52.13%，修复 MLP-MSE 的组内 MAE 比 XGBoost 低 0.14566，贡献约 −0.07593；正值组高 0.13754，贡献约 +0.06585，净差 −0.01008。3–4 件组的负偏差贡献最大。历史均值 0.5–2 的两档合计贡献 −0.12033。至少 10 件组贡献两模型 MSE 差 0.09034，约占总差 39.6%。MLP-Poisson 把平均偏差从 −0.17242 缩至 −0.07076，绝对偏差降低约 59%。按实际值分组存在条件选择效应，不能推论早停原因。

![Errors](figures/errors.png)

## 13. 报告延迟

按当地日历日相减，验证周内 98,820 件，发生和报告的日期部分与时间字段完全相符，时间字符串未带时区标记，不作小时精度可用性假设。负延迟保留标记并排除，本次含历史窗口也为 0。下表按周起点年份归组，另有按发生日的 [跨年明细](results/occurrence_cohorts.csv)。

{tab(read('reporting_delay').query("dim in ['all','crime','daytype']")[['group','n','mean','median','p95','p99','maximum','day0','day7','day180','day365']])}

周末后 180 天内 98,298 件，365 天内 98,620 件，更晚 200 件。按发生日计有 222 件超过一年，最长 Theft 从 2018-03-01 至 2024-05-16 共 2,268 天。未发现日期字段冲突，无法判断补录或修订，保留全部。受右截断影响，比例只针对封存前可见报告。统一至发生后 1,095 日的敏感性表排除 28 条更晚记录，Theft 与 Robbery 当日报告率仍为 49.42% 和 91.08%。未估计永不报告案件。

![Delay](figures/delay.png)

## 14. 历史信息完整率

对每个发生周取报告日早于预测起点且不晚于参照截止日的交集。按总量之比汇总，分母零时不定义，零分母数量单列。滚动量按周平均后汇总。原始和剔除负延迟口径相同。

{tab(h.pivot(index='feature',columns='days',values='completeness').rename(columns=str).reset_index())}

{tab(oracle[['days','feature','bias','delay_component','mature_bias','share','asof_mae','oracle_mae']])}

As-of 偏差 = (可见−成熟)均值 + (成熟−目标)均值。第一项再拆为严格缺报与超窗新增。180 天口径下，上周和四周均值的低估分别有 99.55% 和 98.07% 来自缺报；52 周前已覆盖成熟窗口，新增报告反而抵消部分低估。成熟上周值的 MAE 从 0.9311 升至 0.9802，补齐均值不保证误差改善。Oracle 仅用于分解。

## 15. 配对分块 Bootstrap

复用 Phase 8A 种子 42 的移动周块索引，所有模型共享频数，完整保留周内 603 区。每块长 5,000 次，5 模型共 75,000 个校准拟合，CUDA 每批 96，保留逐行对数预测。普通指标用周级和重算，RMSE 在合计后开方。下表为百分位 95% 区间，MLP-XGB 为修复 MSE 减 XGBoost。

{tab(ci.query("(model=='poisson' and metric in ['pearson','zero_gap']) or model=='MLP-XGB'"))}

正式拟合共 99.24 秒（分批计时，不含写盘），全部收敛，平均 5.60 轮，最多 6 轮。5 个完整样本与每模型每块长随机 2 次共 35 个对照，系数最大差 6.01×10⁻¹¹，对数似然最大差 2.91×10⁻¹¹。逐模型均值偏差、零值、离散、校准和两种成熟窗口完整率区间见 [全部结果](results/bootstrap_results.csv)。不包含重训不确定性或多重比较校正。

## 16. 自动化测试与复现

历史 45+11、新增 30，合计 86 通过，0 失败，0 跳过。见 [测试清单](results/test_results.csv)。有限差分步长 10⁻⁶，常规数值断言绝对和相对容差均 10⁻⁸，实际随机对照系数上限 10⁻⁷。合成与真实数据隔离。

在本目录使用原 CUDA 环境，设置 PYTHONDONTWRITEBYTECODE=1，OMP、MKL、OPENBLAS 线程为 4。运行 history.py、python -m pytest -p no:cacheprovider ../phase8a/test_backtest.py --junitxml=a.xml、delay.py、experiment.py、diagnose.py、python -m pytest -p no:cacheprovider test_b.py --junitxml=b.xml、extra.py、review.py、plots.py、report.py。正式校准按模型和块长、性能实验按规模复用已完成文件。仅适合相同输入和配置续跑，改变方案应另建目录。日志在本目录，机器表在 results，图在 figures。

## 17. 研究局限

既有预测均值误差、静态地理、数据修订和未观测报告都可能改变结论。总体额外离散不能证明 NB2、结构零或某种因果机制。单一城市和既有研究时期不代表外部效度。未对未来候选期评分。

## 18. 后续研究建议

优先在独立历史折验证 NB2，检查校准后剩余零值差异再决定是否需要 ZINB。短滞后按犯罪类别研究信息补偿，同时保留原始特征对照。标签端可研究未成熟数据的利用效率，成熟 180 天目标与更长窗口差距小，尚无证据支持直接替换标签。未进入后续阶段。
"""
(O/'statistical_diagnostics.md').write_text(doc,encoding='utf8')
print('report',len(doc))

