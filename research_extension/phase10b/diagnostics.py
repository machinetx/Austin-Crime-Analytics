"""事后诊断。只读预测，不改变配置。比值按抽中整周的分子分母重算。"""
from pathlib import Path
import numpy as np,pandas as pd
import pyarrow.parquet as pq
O=Path(__file__).resolve().parent
ix=np.load(O.parent/'phase8a/indices.npz')['13']
def main():
    pf=pq.ParquetFile(O/'validation_predictions.parquet')
    weekly={}
    diagnostics=[]
    for i in range(pf.num_row_groups):
        u=pf.read_row_group(i,columns=['model','seed','mu','alpha','p0','variance','y','bin','nll','rps']).to_pandas()
        k=u.model.iloc[0]
        seed=u.seed.iloc[0]
        if seed<0:continue
        assert len(u)==94671
        gap=u.p0-(u.y==0)
        for b in range(5):
            mask=(u.bin==b).values
            num=np.where(mask,gap,0).reshape(157,603).sum(1)
            denom=mask.reshape(157,603).sum(1)
            weekly.setdefault((k,b),[]).append((num,denom))
        if k not in ['D','E','H','I','J','E3','E4']:continue
        # 固定预测均值二十分位，比较同一均值层内 alpha 上十分位与其余样本
        qbin=pd.qcut(u.mu,20,labels=False,duplicates='drop')
        high=u.groupby(qbin).alpha.rank(pct=True)>0.9
        for key,v in [('top10',u[high]),('rest',u[~high]),('all',u)]:
            err=v.y-v.mu
            diagnostics.append(dict(model=k,seed=seed,subset=key,n=len(v),mean_alpha=v.alpha.mean(),
                p99=v.alpha.quantile(.99),maximum=v.alpha.max(),above2=(v.alpha>2).mean(),
                above5=(v.alpha>5).mean(),mean_y=v.y.mean(),mean_mu=v.mu.mean(),bias=-err.mean(),
                mse=err.pow(2).mean(),predicted_variance=v.variance.mean(),
                variance_ratio=err.pow(2).sum()/v.variance.sum(),nll=v.nll.mean(),rps=v.rps.mean()))
    pd.DataFrame(diagnostics).to_csv(O/'alpha_error_audit.csv',index=False)
    ranges=[]
    for (k,b),arr in weekly.items():
        n,d=np.mean(arr,axis=0)
        m,_=weekly['B',b][0]
        def draw(x):return x[ix].sum(1)/d[ix].sum(1)
        z=draw(n)
        ref=draw(m)
        lo,hi=np.quantile(z,[.025,.975])
        alo,ahi=np.quantile(abs(z)-abs(ref),[.025,.975])
        ranges.append(dict(model=k,bin=b,n=d.sum(),zero_gap=n.sum()/d.sum(),lower=lo,upper=hi,
            abs_gap_change_vs_B=(abs(n.sum())-abs(m.sum()))/d.sum(),change_lo=alo,change_hi=ahi))
    pd.DataFrame(ranges).to_csv(O/'zero_bootstrap.csv',index=False)
    man=pd.read_csv(O/'training_manifest.csv')
    trace=pd.read_csv(O/'trajectories.csv')
    rows=[]
    for (k,stage),u in man.groupby(['model','stage']):
        epochs=trace[(trace.model==k)&(trace.stage==stage)]
        rows.append(dict(model=k,stage=stage,fits=len(u),epochs=len(epochs),mean_best=u.best_epoch.mean(),
            mean_stop=u.stopping_epoch.mean(),seconds=u.seconds.sum(),max_mib=u.gpu_mib.max(),
            gradient_norm=epochs.gradient_norm.mean(),train_nll=u.train_nll.mean(),internal_nll=u.internal_nll.mean()))
    pd.DataFrame(rows).to_csv(O/'resource_summary.csv',index=False)
if __name__=='__main__':main()

