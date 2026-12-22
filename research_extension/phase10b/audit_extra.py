"""事后核查 E 系列的分布漂移及同时区间，不重拟合。"""
from panel import O,R,M,np,pd,get_panel,folds
import torch
def simultaneous():
    w=pd.read_csv(O/'weekly_scores.csv').query('seed>=0')
    boot=np.load(R/'phase8a/indices.npz')['13']
    rows=[];draws=[]
    for field in ['sum_nll','sum_rps']:
        z=w.groupby(['week_start','model'])[field].mean().unstack()/603
        for k in ['E0','E1','E2','E3','E4','E']:
            for b in ['B','D','H']:
                v=(z[k]-z[b]).to_numpy()
                rows.append(dict(metric=field[4:],comparison=k+'-'+b,delta=v.mean(),relative_pct=-100*v.mean()/z[b].mean()))
                draws.append(v[boot].mean(1))
    arr=np.array(draws)
    scale=arr.std(1,ddof=1)
    maximum=np.max(abs(arr-arr.mean(1,keepdims=True))/scale[:,None],axis=0)
    critical=np.quantile(maximum,.95)
    r=pd.DataFrame(rows)
    r['critical']=critical
    r['lower']=r.delta-critical*scale
    r['upper']=r.delta+critical*scale
    r.to_csv(O/'exploratory_simultaneous.csv',index=False)
    print(r[r.comparison.str.startswith('E3')],flush=True)

def shift():
    d=get_panel()
    rows=[]
    for q,b,a,tr,h,c in folds(d):
        sc=torch.load(O/'runs'/q/'E.scaler',weights_only=True)
        for k in M:
            i=sc['cols'].index(k)
            center=float(sc['mean'][i])
            scale=float(sc['scale'][i])
            z=(b[k]-center)/scale
            rows.append(dict(quarter=q,feature=k,center=center,scale=scale,mean_z=z.mean(),
                min_z=z.min(),max_z=z.max(),share_gt3=(abs(z)>3).mean(),
                outside=((b[k]<c[k].min())|(b[k]>c[k].max())).mean()))
    out=pd.DataFrame(rows)
    out.to_csv(O/'macro_shift.csv',index=False)
    print(out[out.quarter=='2018Q4'].round(4).to_string(index=False))
if __name__=='__main__':
    simultaneous()
    shift()

