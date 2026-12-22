from common import *
T=['Theft','Burglary','Auto Theft','Robbery']
DAYS=[0,1,2,3,7,14,30,60,90,180,365]
def ratio(a,b):return a/b if b else np.nan
def raw(ids):
    cols=['Occurred Date','Report Date','Category Description','Census Block Group']
    parts=[];bad=0
    for x in pd.read_csv(RAW,usecols=cols,dtype='string',chunksize=100000,keep_default_na=False):
        o=pd.to_datetime(x[cols[0]],format='%m/%d/%Y',errors='coerce')
        r=pd.to_datetime(x[cols[1]],format='%m/%d/%Y',errors='coerce')
        g='48'+x[cols[3]]
        take=o.between('2016-01-04','2020-01-05')&g.isin(ids)&x[cols[2]].isin(T)
        bad+=int((take&r.isna()).sum())
        keep=take&(r<'2024-07-01')
        parts.append(pd.DataFrame(dict(o=o[keep],r=r[keep],geoid=g[keep],crime=x.loc[keep,cols[2]])))
    e=pd.concat(parts,ignore_index=True)
    e['week_start']=e.o-pd.to_timedelta(e.o.dt.weekday,unit='D')
    e['delay']=(e.r-e.o).dt.days
    e['negative']=e.delay<0
    e['age']=(e.r-e.week_start).dt.days
    print('invalid report date',bad,'longest day',e.r.max(),flush=True)
    return e
def describe(e):
    x=e[~e.negative];d=x.delay
    return dict(n=len(e),valid=len(x),negative=e.negative.sum(),negative_rate=e.negative.mean(),mean=d.mean(),median=d.median(),maximum=d.max(),
        **{'p'+str(k):d.quantile(k/100) for k in [75,90,95,99]},**{'day'+str(k):(d<=k).mean() for k in DAYS},
        by_week180=(x.age<=186).sum(),by_week365=(x.age<=371).sum(),later=(x.age>371).sum(),beyond1095=(d>1095).sum())
def main():
    y,m=data();f=features(y);ids=y.index.levels[1];weeks=y.index.levels[0]
    e=raw(ids)
    e['i']=((e.week_start-weeks[0]).dt.days//7+52)*603+ids.get_indexer(e.geoid)
    e['j']=pd.Categorical(e.crime,T).codes
    intensity=groups(f.total_rolling_mean_52)
    v=e[e.week_start>=weeks[0]].copy()
    v['intensity']=np.asarray(intensity)[v.i.values-52*603]
    v['year']=v.week_start.dt.year;v['quarter']=v.week_start.dt.to_period('Q').astype(str)
    v['daytype']=np.where(v.o.dt.weekday>=5,'weekend','weekday')
    out=[dict(dim='all',group='all',**describe(v))]
    for k in ['crime','year','quarter','daytype','intensity']:
        for key,g in v.groupby(k):out.append(dict(dim=k,group=key,**describe(g)))
    save(out,'reporting_delay')
    e.to_parquet(R/'events.parquet',index=False)
    save(v[v.negative|v.delay.gt(365)].groupby(['year','crime','negative']).delay.agg(['size','min','max']).reset_index(),'delay_exceptions')
    def cube(mask):
        a=np.zeros((209*603,4),np.int32)
        np.add.at(a,(e.i.values[mask],e.j.values[mask]),1)
        return a
    valid=~e.negative.to_numpy();age=e.age.to_numpy()
    counts=cube(valid&(age<=186))[52*603:]
    np.testing.assert_array_equal(counts.sum(1),y)
    pd.DataFrame(counts,columns=T,index=y.index).to_parquet(R/'types.parquet')
    rows=[];oracle=[];weekrows=[]
    for rule in ['raw','valid']:
        good=valid if rule=='valid' else np.ones(len(e),bool)
        for days in [180,365]:
            mature=cube(good&(age<=days+6))
            sums=np.zeros((4,len(y),4))
            for lag in range(1,53):
                start=(52-lag)*603
                sl=slice(start,start+len(y))
                # 每个发生周的可见集合与成熟集合取交集。另存超窗报告
                visible=cube(good&(age<7*lag))[sl]
                ref=mature[sl]
                cap=np.minimum(visible,ref)
                values=np.array([visible,ref,cap,visible-cap])
                sums+=values
                for field,arr in [('lag'+str(lag),values)]*(lag in spec.LAGS)+[('rolling'+str(lag),sums/lag)]*(lag in [4,13,52]):
                    a,b,c,extra=arr
                    if rule=='valid':
                        col='total_lag_'+str(lag) if field.startswith('lag') else 'total_rolling_mean_'+str(lag)
                        np.testing.assert_allclose(a.sum(1),f[col],atol=1e-6)
                    for kind,num,den,add in [('all',c.sum(1),b.sum(1),extra.sum(1))]+[(t,c[:,j],b[:,j],extra[:,j]) for j,t in enumerate(T)]:
                        for label,mask in [('all',slice(None))]+[(i,(intensity==i).values) for i in sorted(intensity.unique())]:
                            u=num[mask];z=den[mask];gap=z-u
                            rows.append(dict(rule=rule,days=days,feature=field,crime=kind,intensity=label,n=len(z),zero_den=(z==0).sum(),visible=u.sum(),reference=z.sum(),completeness=ratio(u.sum(),z.sum()),missing=gap.mean(),absolute_gap=abs(gap).sum(),relative_gap=ratio(gap.sum(),z.sum()),extra=add[mask].sum()))
                    if rule=='valid':
                        for week,vis,mat in zip(weeks,c.sum(1).reshape(-1,603).sum(1),b.sum(1).reshape(-1,603).sum(1)):
                            weekrows.append(dict(week=week,days=days,feature=field,visible=vis,mature=mat))
                    if field in ['lag1','rolling4','lag52']:
                        va=a.sum(1);ma=b.sum(1);ca=c.sum(1)
                        bias=(va-y.values).mean();diff=(va-ma).mean()
                        oracle.append(dict(rule=rule,days=days,feature=field,bias=bias,delay_component=diff,strict_missing=(ca-ma).mean(),extra=(va-ca).mean(),mature_bias=(ma-y.values).mean(),share=ratio(diff,bias),asof_mae=abs(va-y.values).mean(),oracle_mae=abs(ma-y.values).mean(),asof_rmse=np.mean((va-y.values)**2)**.5,oracle_rmse=np.mean((ma-y.values)**2)**.5))
    save(rows,'feature_completeness');save(weekrows,'weekly_completeness');save(oracle,'oracle_diagnostics')
    print(pd.DataFrame(out).head(5).to_string(),pd.DataFrame(oracle).tail(6).to_string())
if __name__=='__main__':main()
