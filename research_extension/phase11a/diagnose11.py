"""分层同规模 cohort 经验方差、离散区间自身概率及补充敏感性。"""
from priors import *
from stats11 import indices
from scipy.stats import nbinom,kstest
def main():
    e=events()
    z=mature(e[e.w>=val],180).copy()
    rows=[]
    # 固定案由、年、星期、强度、成熟总量 n，比较组内不同日期的样本方差
    z['year']=W[z.w].year
    for day in [0,1,3,7,14,30,90]:
        z['hit']=z.delay<=day
        a=z.groupby(['year','dow','j','bin','o']).hit.agg(n='size',count='sum').reset_index()
        g=a[a.n>=2].groupby(['year','dow','j','bin','n'])['count'].agg(['size','mean','var']).reset_index()
        g=g[g['size']>=5]
        p=g['mean']/g.n
        # 给定层内总已报数，随机分配到 n 个事件一组，有限总体修正
        expected=g.n*p*(1-p)*g.n*g['size']/(g.n*g['size']-1)
        df=g['size']-1
        rows.append(dict(day=day,strata=len(g),cohorts=g['size'].sum(),observed_variance=np.average(g['var'],weights=df),
            null_variance=np.average(expected,weights=df),ratio=(df@g['var'])/(df@expected)))
    save(rows,'matched_variance')
    d=pd.read_parquet(O/'nowcasting_predictions.parquet',filters=[('H','=',180),('field','=','lag1')])
    out=[]
    for k in ['N2','N3','N4']:
        r=1/d[k+'_a'].values
        p=1/(1+(d[k]-d.N0).values/r)
        dist=nbinom(r,p)
        y=(d.truth-d.N0).values
        pit=dist.cdf(y-1)+np.random.default_rng(42).uniform(size=len(y))*dist.pmf(y)
        for l in ['50','80','90','95']:
            lo=d[k+'_lo'+l]-d.N0;hi=d[k+'_hi'+l]-d.N0
            mass=dist.cdf(hi)-dist.cdf(lo-1)
            hit=(lo<=y)&(y<=hi)
            gap=(hit-mass).values.reshape(-1,G).mean(1)
            draws=gap[next(indices())[1]].mean(1)
            out.append(dict(method=k,level=l,empirical=hit.mean(),predicted_mass=mass.mean(),width=(hi-lo).mean(),
                gap=gap.mean(),lower=np.quantile(draws,.025),upper=np.quantile(draws,.975),pit_ks=kstest(pit,'uniform').statistic,
                variance_ratio=((d[k]-d.truth)**2).sum()/d[k+'_var'].sum()))
    save(out,'posterior_calibration')
    print(pd.DataFrame(out).round(5).to_string(index=False))
    print('conditional variance ratios',(1/d.p**2).mean(),((1/d.p+d.alpha*d.prior)/(1+d.alpha*d.prior)).mean(),
          d.N1.var()/d.N0.var(),d.N1.var()/d.truth.var())
    b=read('bootstrap_results')
    # 探索性 F1–F4 均对 F0、另比较 F4-F3 和 F3-F2，共 12 个同时区间
    w=read('forecast_weekly')
    draws=[];diffs=[]
    for a,c in [('F1','F0'),('F2','F0'),('F3','F0'),('F4','F0'),('F4','F3'),('F3','F2')]:
        for met in ['rmse','deviance']:
            def get(k):
                u=w[w.model==k].sort_values('week_start')
                v=(u.sse if met=='rmse' else u.dev).values/G
                ix=next(indices())[1]
                return np.r_[v.mean(),v[ix].mean(1)]**(.5 if met=='rmse' else 1)
            arr=get(a)-get(c)
            draws.append(arr[1:])
            diffs.append(dict(comparison=a+'-'+c,metric=met,delta=arr[0]))
    z=np.stack(draws)
    scale=z.std(1,ddof=1)
    crit=np.quantile(np.max(abs(z-z.mean(1,keepdims=True))/scale[:,None],axis=0),.95)
    b=pd.DataFrame(diffs)
    save(b.assign(critical=crit,lower=b.delta-crit*scale,upper=b.delta+crit*scale),'simultaneous')
    # 事后验证事件级异质性，周块保留同一周内所有事件
    v=e[(e.w>=val)&~e.negative]
    wk=[]
    for j in range(4):
        u=v[v.j==j]
        a=np.bincount(u.w-val,weights=u.delay==0,minlength=157);n=np.bincount(u.w-val,minlength=157)
        ix=next(indices())[1]
        wk.append(a[ix].sum(1)/n[ix].sum(1))
    print('robbery vs theft same day CI',np.quantile(wk[3]-wk[0],[.025,.975]))
if __name__=='__main__':main()

