from train import *
import xml.etree.ElementTree as ET
def read(k):return pd.read_csv(O/(k+'.csv'))
def md(df):
    def val(x):return f'{x:.7f}' if isinstance(x,float) else str(x)
    return '\n'.join(['|'+'|'.join(df.columns)+'|','|'+'---|'*len(df.columns)]+['|'+'|'.join(map(val,row))+'|' for row in df.itertuples(index=False,name=None)])
tests=[]
for phase,file in [('7.5','old.xml'),('8A','new.xml')]:
    for t in ET.parse(O/file).iter('testcase'):
        bad=next((c for c in t if c.tag in ('error','failure','skipped')),None)
        tests.append(dict(phase=phase,name=t.get('name'),status='passed' if bad is None else bad.tag,seconds=t.get('time'),detail='' if bad is None else bad.text))
pd.DataFrame(tests).to_csv(O/'test_results.csv',index=False)
print(pd.DataFrame(tests).groupby(['phase','status']).size())
assert len(tests)==56 and all(t['status']=='passed' for t in tests)
m=read('training_manifest');s=read('model_metrics');p=read('precision_bootstrap')
assert len(m)==60 and len(m.version.unique())==1
for row in m.itertuples():
    path=O/'runs'/row.quarter/row.model
    for k,h in json.loads((path/'done.json').read_text())['hashes'].items():assert sha((path/k).read_bytes())==h
    if row.model in NAMES[2:]:assert len(json.loads(row.trace))==row.stopping_epoch
summary=m.groupby('model').agg(fits=('quarter','size'),seconds=('seconds','sum'),peak_MiB=('gpu_peak_mb','max')).reset_index()
cols=['model','n','mae','rmse','deviance','bias']
hot=['model','hit5','lift5','hit10','lift10','hit20','lift20']
q=m[m.model.str.startswith('mse')].pivot(index='quarter',columns='model',values=['best_epoch','stopping_epoch'])
assert (q.best_epoch.mse_legacy==q.best_epoch.mse_corrected).all() and (q.stopping_epoch.mse_legacy==q.stopping_epoch.mse_corrected).all()
y=read('scaler_precision_comparison').query("feature=='calendar_year'")
for key,n in [('annual',15),('quarterly',60)]:
    r=read(key+'_metrics')
    assert len(r)==n
    a=r[r.model=='mse_corrected'].set_index('period').drop(columns=['model','n'])
    b=r[r.model=='mse_legacy'].set_index('period').drop(columns=['model','n'])
    (a-b).to_csv(O/(key+'_precision_delta.csv'))
text=f"""# Phase 8A · 2017–2019 历史回测与数值精度验证

**READY**。五个模型、12 季、60 次最终拟合，内部候选搜索 0 次。每模型 94,671 行。修复使标准化结果更接近双精度参考值，预测改善幅度很小且各项指标方向不同。

## 1. 研究目标

为后续工作提供同键、按历史时点生成的样本外预测，检验 MLP 数值精度的影响。版本 {m.version.iloc[0]}。候选独立期自 2024-07-01 封存，未用于本次拟合、评估或选择。原 45 项回归测试仅重放旧逻辑，CSV 入口同时截断发生日和报告日。

## 2. 时间切分与训练规则

A 场景 603 个固定 CBG，四类案件按发生周计数，报告晚于周日后 180 天或早于发生日的记录不进入成熟目标。2004-01-05 起扩展，2017-01-02 至 2019-12-30 评分。季度首个周一 America/Chicago 零点为 training_cutoff，按周更新特征，报告日严格早于预测周一。目标周起点加 187 个日历日当地零点才可用。latest_eligible_label_date 记录最晚成熟可用时刻。神经网络将最后 13 个成熟周留作内部验证，并在内部首周按成熟条件再次截断梯度训练。last_gradient_week 指实际更新参数的最晚样本周。内部留出及间隔意味着神经网络与传统模型的拟合样本量不同。

## 3. 超参数来源

原脚本 06、09、13 用整个验证期选参或早停，未读取其胜出参数。新方案在评分前固定适度正则、树深及网络宽度，不依赖本次验证表现。种子 42，训练中不根据季度外层表现修改配置。该回测符合历史信息约束，属于已研究时期的回顾性评估。

## 4. 模型配置和资源

Poisson 采用历史计数 log1p、连续量标准化、训练区独热、带截距的 L2 回归，惩罚 0.1，用分组梯度和 L-BFGS-B 实现。XGBoost 使用 count:poisson、hist、120 棵树、深度 4、学习率 0.08。两者均用 53 项白名单。MLP 用 48 项连续量、8 维地区嵌入、64/32 隐层、Dropout 0.1、AdamW、学习率 0.001、权重衰减 0.01、批量 4096、梯度裁剪 5、禁用混合精度。poisson_corrected 代表 MLP-Poisson。Legacy 仅指原始缩放算法。完整环境见 [settings.json](settings.json)。

{md(summary)}

合计 {m.seconds.sum():.2f} 秒，按模型计时含预处理、训练、预测和写盘，不含公共加载、测试和统计。Windows、Python 3.13.9、6 线程上限、RTX 5070 Ti Laptop、CUDA 12.8。首季五模型耗时 {m.iloc[:5].seconds.sum():.2f} 秒，结束时剩余磁盘 {m.iloc[4].free_gb:.2f} GiB。显存为 Torch 分配峰值。断点保存在 runs/季度/模型，含权重、缩放器、字典、预测和校验摘要。training_manifest.csv 记录训练边界、耗时与逐轮 trace。

## 5. 全部实验结果

{md(s[cols])}

残差为实际减预测，Bias 取相反方向的平均值。偏差下限 1e-6，其余误差不截断。下表为周等权宏平均，Hit Rate 用比例。每周按预测降序及 GEOID 升序选 31、61、121 区，Lift 使用实际覆盖率。微平均按案件数加权。零案件周不进入宏捕获率。逆序并列敏感性与微平均见 [全期](model_metrics.csv)、[年度](annual_metrics.csv)、[季度](quarterly_metrics.csv)。

{md(s[hot])}

年度误差如下。逐季修复差值见 [季度差值](quarterly_precision_delta.csv)。

{md(read('annual_metrics')[['period']+cols])}

## 6. 标准化精度修复

Legacy 实际调用原 Dataset.scaler 的 CUDA float32 分批二阶矩。修复版参考 precision.py，转 float64 后中心化，方差除以 N，方差不超过 1e-9 时尺度取 1，完成缩放后转 float32。48 项 × 12 季的均值、尺度及绝对与相对差见 [明细](scaler_precision_comparison.csv)。相对差以 Legacy 绝对值为分母，最小 1e-15。年度尺度相对差范围 {100*y.std_relative.min():.3f}% 至 {100*y.std_relative.max():.3f}%。与 NumPy 双精度参考核对通过。建议保留稳定算法，不能据此宣称预测全面改善。

## 7. Early Stopping 对照

内部 MAE 最小改进量 1e-5，耐心 2，最多 8 轮，恢复最佳权重再预测。两个 MSE 版本的初始权重与批次顺序哈希一致。10 季最佳第 1 轮，2017Q3 第 2 轮，2019Q3 第 8 轮。两版平均最佳轮次 1.67，平均停止轮次 3.50，逐季一致。MLP-Poisson 分别为 5.75 和 7.00。精度差异没有改变本次停止时点。固定第 1 轮结果如下。

{md(read('same_epoch')[['model','mae','rmse','deviance','bias']])}

## 8. 配对时间分块 Bootstrap

各块长 5,000 次，共 15,000 次。按连续整周有放回抽取，末块截断至 157 周。模型共享 indices.npz，周内保留全部地区。weekly_statistics.csv 记录每周总量、误差和与捕获分子分母。RMSE 先累加平方误差再除以总样本数开方。每个块长抽取三组索引，对两模型逐行检验全部 16 项指标。向量化重采样和区间计算合计 {p.groupby('block').seconds.first().sum():.3f} 秒，不含预聚合与写盘。

差值方向为 Corrected 减 Legacy，百分位 95% 区间如下。完整热点区间见 [precision_bootstrap.csv](precision_bootstrap.csv)。

{md(p[p.metric.isin(['mae','rmse','deviance','bias'])][['block','metric','delta','lower','upper']])}

三种块长下 MAE 微降、平均偏差损失微升、Bias 更负，区间均未跨零。RMSE 区间均覆盖零。13 周热点指标区间均包含零。MAE 变化约为原值的 0.004%，实际影响有限。区间基于固定拟合结果，不含重复训练或多重比较校正。

## 9. 数据泄露测试

[测试清单](test_results.csv) 中旧版 45 项与新增 11 项均通过。新增检查覆盖季度成熟、样本外时点、模型特征、训练专用缩放、精度、跨模型键、输出、训练一致性、聚合等价及内部早停。全部 60 个保存模型重新推理核对。额外以真实 2017Q1 Poisson 模型重放 603 区原始案件，在追加未来和迟报记录后重新生成特征、成熟训练键、标签和缩放参数，首周预测不变。该扰动仅覆盖一个季度起点。

## 10. 后续准备情况

[validation_predictions.parquet](validation_predictions.parquet) 共 473,355 行，模型、geoid、week_start 为联合主键，五组均与原验证基准完全对齐。可进入 8B、8C，本次未开展后续诊断。重跑顺序为 train.py、score.py、regression.py、pytest test_backtest.py --junitxml=new.xml、report.py。在本目录运行，设置 PYTHONDONTWRITEBYTECODE=1 和禁用 pytest 缓存。训练会检查版本和产物哈希，已匹配的拟合直接复用。

## 11. 局限

报告日期只能近似真实可见时间，后期修订无法还原。固定 2020 地理用于早期回测。仅一个随机种子，2017–2019 曾用于历史研究，不能据此证明外部泛化。旧验证表现和本次回测不能当作同一训练规则下的配对实验。未重训其余模型，未打开候选独立期。
"""
(O/'backtesting_report.md').write_text(text,encoding='utf8')
print('report verified',len(text))

