"""补充配对敏感性及极端周影响诊断。所有正式统计仍保留全部样本。"""
from priors import *
from stats11 import compare
def main():
    df=pd.read_parquet(O/'nowcasting_predictions.parquet',filters=[('H','=',180),('field','=','lag1')])
    target=df.truth.values
    x=df.N0.values
    y=df.N3.values
    p= df.p.values
    e=events()
    i=np.argmax((target-y)**2)
    w=val+i//G
    g=i%G
    event=mature(e[(e.w==w-1)&(e.g==g)],180)
    print('extreme',W[w],target[i],x[i],p[i],y[i],len(event),event.r.nunique(),event.r.value_counts().max(),event.o.nunique(),event.crime.value_counts().to_dict())
    rows=[]
    for method in ['N0','N1','N2','N3','N4']:
        se=(df[method].values-target)**2
        byweek=se.reshape(157,G).sum(1)
        loo=np.sqrt((se.sum()-byweek)/(156*G))
        rows.append(dict(method=method,top1_share=se.max()/se.sum(),top10_share=np.sort(se)[-10:].sum()/se.sum(),
             loo_min=loo.min(),loo_max=loo.max(),omit_peak_week=loo[w-val]))
    save(rows,'tail_influence')
    # 同一键对比 D0-D3 和 P2，把所有差异汇总到整周
    prior=pd.read_parquet(O/'prior_rows.parquet')
    prior=prior[(prior.H==180)&prior.week_start.between(W[val-1],W[-2])].sort_values(['week_start','geoid'])
    alt={'D1':y,'P2':eb(x,p,prior.P2.values,df.alpha.values)[0]}
    for method in ['D0','D2','D3']:
        pset=[]
        for s in get_params(180).values():
            m=(s['wk']>=val-1)&(s['wk']<N-1)
            if not m.any():continue
            bins=s['bins'][m].ravel()
            weights=np.tile(s['weights'],(m.sum(),1,1))
            pset.append(effective(s[method],bins,weights,[1]).sum(2).ravel())
        alt[method]=eb(x,np.concatenate(pset),df.prior.values,df.alpha.values)[0]
    weekly=[]
    for name,z in alt.items():
        er=(z-target).reshape(157,G)
        weekly.append(pd.DataFrame(dict(week_start=W[val:],model=name,mse=(er**2).mean(1),
            mae=abs(er).mean(1),bias=er.mean(1))))
    rows=[]
    compare(pd.concat(weekly),[('D1','D0'),('D2','D0'),('D2','D1'),('D3','D1'),('P2','D1')],
        ['rmse','mae','bias'],'sensitivity','lag1',180,rows)
    save(rows,'sensitivity_bootstrap')
    print(pd.DataFrame(rows).query("block==13 and metric=='rmse'").to_string(index=False))
if __name__=='__main__':main()

