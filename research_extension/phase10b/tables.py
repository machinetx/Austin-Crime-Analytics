"""根据最终 CSV 生成中文报告数表，避免抄录及符号错误。"""
from pathlib import Path
import pandas as pd,numpy as np
O=Path(__file__).resolve().parent
def read(name):return pd.read_csv(O/(name+'.csv'))
def tab(header,rows):
    return '\n'.join(['|'+'|'.join(header.split())+'|','|'+'|'.join(['---']*len(header.split()))+'|',
        *['|'+'|'.join([str(x) for x in r])+'|' for r in rows]])
def fmt(x,d=5):return f'{x:.{d}f}'
def values(r,keys,d=5):return [fmt(r[k],d) for k in keys.split()]
def tables():
    m=read('ablation_results').set_index('model')
    s=read('seed_metrics')
    q=read('quarterly_metrics').query('seed==-2 or seed==0').set_index(['model','group'])
    h=read('dispersion_by_intensity').query('seed==-2 or seed==0').set_index(['model','group'])
    bs=read('bootstrap_results').query("estimate=='main'").set_index(['comparison','metric','block'])
    out={}
    out['main']=tab('模型 NLL RPS Brier 零偏差(pp) PIT-KS MAE RMSE 偏差统计量 Bias Hit@10 Lift@10',
        [[k,*values(m.loc[k],'mean_nll discrete_rps brier',6),fmt(m.loc[k,'zero_gap']*100,2),
          *values(m.loc[k],'pit_ks mae rmse poisson_deviance bias hit10 lift10',4)] for k in 'ABCDEFGHIJ'])
    out['ablation']=tab('模型 NLL RPS 零偏差(pp) 平均α P90(α)',
        [[k,*values(m.loc[k],'mean_nll discrete_rps',6),fmt(100*m.loc[k,'zero_gap'],2),
          *values(m.loc[k],'alpha_mean alpha_p90',3)] for k in ['B','C','D','E0','E1','E2','E3','E4','E']])
    rows=[]
    for pair in ['E-B','B-A','C-B','D-B','E-D','E-C','G-F','H-G','I-H','I-J','H-E','H-B','I-B']:
        a,b=pair.split('-')
        for met in ['mean_nll','discrete_rps']:
            r=bs.loc[pair,met,13]
            wins=(q.loc[a][met]<q.loc[b][met]).sum()
            rows.append([pair,'NLL' if met=='mean_nll' else 'RPS',fmt(r.delta,6),
                         f'[{r.lower:.6f}, {r.upper:.6f}]',fmt(r.relative_pct,3),f'{wins}/12'])
    out['comparison']=tab('比较 指标 差值 95%区间 相对改善(%) 胜季数',rows)
    out['blocks']=tab('块长 NLL区间 RPS区间',[[b,*[f'[{z.lower:.6f}, {z.upper:.6f}]' for z in
        [bs.loc['E-B',met,b] for met in ['mean_nll','discrete_rps']]]] for b in [4,13,26]])
    out['zero']=tab('强度 n 实际零率(%) B C D E H I J',[[g,int(r.n),fmt(100*r.actual_zero,2),
        *[fmt(100*h.loc[(k,g),'zero_gap'],2) for k in 'BCDEHIJ']] for g,r in h.loc['B'].iterrows()])
    out['alpha']=tab('强度 α均值 P10 P25 中位数 P75 P90 预测方差 预测零率 NLL RPS',
        [[g,*values(r,'alpha_mean alpha_p10 alpha_p25 alpha_median alpha_p75 alpha_p90 variance pred_zero mean_nll discrete_rps',4)]
         for g,r in h.loc['E'].iterrows()])
    corr=read('alpha_correlations').groupby(['model','feature']).spearman.mean().unstack()
    st=read('alpha_stability').groupby('model').rank_stability.mean()
    out['corr']=tab('模型 强度 预测均值 历史方差 历史零占比 空间滞后 周sin 周cos 绝对误差 相邻季排名',
        [[k,*values(corr.loc[k],'intensity mu historical_var zero52 spatial sin cos abs_error',3),fmt(st[k],3)]
         for k in ['D','E','E3','H','I','J']])
    rows=[]
    for k in ['E','E1','E2','E3','E4','F','G','H','I','J']:
        a=s[(s.model==k)&(s.seed>0)].sort_values('seed')
        mix=s[(s.model==k)&(s.seed==-1)].iloc[0]
        rows.append([k,*[f'{n:.5f} / {r:.5f}' for n,r in zip(a.mean_nll,a.discrete_rps)],
            f'{a.mean_nll.std():.6f} / {a.discrete_rps.std():.6f}',f'{mix.mean_nll:.5f} / {mix.discrete_rps:.5f}'])
    out['seeds']=tab('模型 42 123 2026 标准差 等权混合',rows)
    out['intervals']=tab('模型 50% 80% 90% 95%',[[k,*[f"{100*m.loc[k,'cov'+l]:.1f} / {m.loc[k,'width'+l]:.2f} / {m.loc[k,'score'+l]:.3f}"
        for l in ['50','80','90','95']]] for k in 'ABCDEGHI'])
    lock=read('locked_metrics').set_index('model')
    out['locked']=tab('模型 NLL RPS 零偏差(pp)',[[k,*values(lock.loc[k],'mean_nll discrete_rps',6),
        fmt(100*lock.loc[k,'zero_gap'],2)] for k in ['B','C','D','E','E3','H','I']])
    out['years']=tab('年 B C D E H I',[[g,*[f'{z.mean_nll:.5f} / {z.discrete_rps:.5f}'
        for z in [v.set_index('model').loc[k] for k in 'BCDEHI']]]
        for g,v in read('annual_metrics').query('seed==0 or seed==-2').groupby('group')])
    return out
if __name__=='__main__':
    for k,v in tables().items():print(k,v,sep='\n')

