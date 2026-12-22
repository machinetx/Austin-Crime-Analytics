"""只读的事后机制审计；不把验证期统计传回补全模型。"""
from priors import *
from scipy.stats import chi2_contingency
def describe(z):
    d=z.delay
    return dict(n=len(z),negative=(d<0).sum(),same=(d==0).sum(),same_rate=(d==0).mean(),mean=d.mean(),
        **{'q'+str(i):d.quantile(i/100) for i in [25,50,75,90,95,99]},max_delay=d.max(),
        day7=(d<=7).mean(),after180=(d>180).sum(),after365=(d>365).sum(),after1095=(d>1095).sum(),
        week180=(z.age<=186).sum(),week365=(z.age<=371).sum(),late180=(z.age>186).sum(),
        late365=(z.age>371).sum(),small=len(z)<50)
def mechanism():
    e=events()
    v=e[e.w>=val].copy()
    old=pd.read_csv(R/'phase8b/results/reporting_delay.csv').iloc[0]
    assert len(v)==old.n and v.negative.sum()==old.negative
    save(v[v.negative],'validation_negative')
    save(e[e.negative],'negative_delay')
    rows=[]
    for label,z in [('history',e),('validation',v)]:
        for rule,a in [('raw',z),('valid',z[~z.negative])]:rows.append(dict(sample=label,rule=rule,**describe(a)))
    save(rows,'reporting_mechanism_audit')
    v=v[~v.negative].copy()
    v['year']=W[v.w].year
    v['month']=v.o.dt.month
    v['season']=np.array(['winter','spring','summer','autumn'])[(v.month%12)//3]
    v['quarter']=Q[v.w].astype(str)
    v['lag1']=v.age<7
    out=[];hetero=[]
    for k in ['crime','bin','geoid','dow','month','season','year','quarter']:
        for label,u in v.groupby(k):
            out.append(dict(dimension=k,group=label,lag1=u.lag1.sum()/(u.age<=186).sum(),**describe(u)))
        tab=pd.crosstab(v[k],pd.cut(v.delay,[-1,0,1,7,30,np.inf]))
        stat,p,df,expected=chi2_contingency(tab)
        hetero.append(dict(feature=k,chi2=stat,df=df,p_nominal=p,cramer_v=np.sqrt(stat/len(v)/min(tab.shape[0]-1,4)),sparse=(expected<5).mean()))
    save(out,'delay_distribution');save(hetero,'heterogeneity')
    # 同一发生日、案由与强度组内，条件于成熟总数比较报告计数方差
    z=v[v.age<=186].copy()
    params=get_params(180)
    rows=[];quality=[]
    for threshold in [0,1,3,7,14,30,90]:
        for label,u in z.groupby('quarter'):
            s=params[label]
            for k in ('D0','D1','D2','D3'):
                pred=s[k][u.bin,u.j,u.dow,threshold]
                hit=(u.delay<=threshold).astype(float)
                quality.append(dict(quarter=label,day=threshold,model=k,n=len(u),pred=pred.mean(),actual=hit.mean(),brier=((hit-pred)**2).mean()))
                if k=='D1':z.loc[u.index,'p']=pred
        z['hit']=(z.delay<=threshold).astype(int)
        a=z.groupby(['o','j','bin']).agg(n=('p','size'),p=('p','first'),observed=('hit','sum'),w=('w','first')).reset_index()
        a=a[a.n>=2].copy()
        a['theory']=a.n*a.p*(1-a.p)
        a['sq']=(a.observed-a.n*a.p)**2
        a['extra']=a.theory*(a.n-1)
        w=a.groupby('w')[['theory','sq','extra']].sum().reindex(range(val,N),fill_value=0)
        ix=np.load(R/'phase8a/indices.npz')['13']
        ratio=w.sq.values[ix].sum(1)/w.theory.values[ix].sum(1)
        rows.append(dict(day=threshold,groups=len(a),mean_square=a.sq.mean(),binomial=a.theory.mean(),
             ratio=a.sq.sum()/a.theory.sum(),lower=np.quantile(ratio,.025),upper=np.quantile(ratio,.975),
             rho=(a.sq-a.theory).sum()/a.extra.sum()))
    save(rows,'conditional_dispersion');save(quality,'event_probability')
    # 横跨相同日历日的报告量和发生量，另计前期事件的集中到达
    d=e[~e.negative]
    dates=pd.date_range(W[val],W[-1]+pd.Timedelta(days=6))
    a=pd.DataFrame(index=dates)
    a['occurred']=d.groupby('o').size()
    a['reported']=d.groupby('r').size()
    a['distinct_dates']=d.groupby('r').o.nunique()
    a['older7']=d[d.delay>7].groupby('r').size()
    a['delayed']=d[d.delay>0].groupby('r').size()
    a=a.fillna(0)
    a['weekday']=dates.dayofweek
    a['month_end']=dates.is_month_end
    a['month']=dates.to_period('M').astype(str)
    a['residual']=a.reported-a.groupby(['month','weekday']).reported.transform('mean')
    a['date']=dates
    save(a,'daily_reports')
    rows=[]
    for k in ['weekday','month_end']:
        for name,b in a.groupby(k):
            rows.append(dict(dimension=k,group=name,n=len(b),**b[['occurred','reported','distinct_dates','delayed','older7','residual']].mean().to_dict()))
    save(rows,'batch_patterns')
    save([dict(lag=i,**{c:a[c].autocorr(i) for c in ['reported','occurred','delayed','residual']}) for i in [1,2,7,14,28]],'report_acf')
    # 不完整历史的表观同日报告比例，仅用于截断诊断
    rt=[]
    for q in Q[val:].unique():
        t=np.flatnonzero(Q==q)[0]
        d=visible(e,W[t])
        for age in [1,4,13,27,52]:
            sub=d[(d.w==t-age)&(d.age<=186)]
            truth=mature(e[e.w==t-age],180)
            rt.append(dict(fit=W[t],weeks_back=age,n_visible=len(sub),final=len(truth),apparent_same=(sub.delay==0).mean(),final_same=(truth.delay==0).mean()))
    save(rt,'truncation_audit')
    print(pd.DataFrame(rows))
if __name__=='__main__':mechanism()

