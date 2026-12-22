from train import *
from scipy.special import xlogy
K=[5,10,20]
L,C=NAMES[2:4]
def table(x,name):
    x.to_csv(O/(name+'.csv'),index=False)
def weekly(x,col='predicted_count'):
    x=x.sort_values(['week_start','geoid'])
    weeks=x.week_start.unique()
    y=x.actual_count.to_numpy(float).reshape(len(weeks),603)
    p=x[col].to_numpy(float).reshape(y.shape)
    e=p-y;u=np.maximum(p,1e-6)
    tot=y.sum(1)
    z=dict(week_start=weeks,n=603,sae=abs(e).sum(1),sse=(e**2).sum(1),signed=e.sum(1),
           dev=2*(xlogy(y,y/u)-y+u).sum(1),total=tot)
    for k in K:
        # 稳定排序，行序为 GEOID 升序，向上取整
        n=(603*k+99)//100
        for rev in [False,True]:
            s=slice(None,None,-1 if rev else 1)
            idx=np.argsort(-p[:,s],axis=1,kind='stable')[:,:n]
            hit=np.take_along_axis(y[:,s],idx,axis=1).sum(1)
            key=str(k)+('_reverse' if rev else '')
            z['cases'+key]=hit
            z['hit'+key]=np.divide(hit,tot,out=np.full(len(hit),np.nan),where=tot>0)
            z['lift'+key]=z['hit'+key]*603/n
    return pd.DataFrame(z)
def metrics(w,idx=None):
    def arr(k):
        a=w[k].to_numpy()
        return a if idx is None else a[idx]
    def total(k):return arr(k).sum(-1)
    n=total('n')
    r=dict(mae=total('sae')/n,rmse=np.sqrt(total('sse')/n),deviance=total('dev')/n,bias=total('signed')/n)
    for k in K:
        for suffix in (['','_reverse'] if idx is None else ['']):
            key=str(k)+suffix
            for m in ['hit','lift']:r[m+key]=np.nanmean(arr(m+key),axis=-1)
            r['micro_hit'+key]=total('cases'+key)/total('total')
            r['micro_lift'+key]=r['micro_hit'+key]*603/((603*k+99)//100)
    return r
def bootstrap(w):
    rng=np.random.default_rng(42);rows=[];indices={}
    a,b=[w[w.model==m].sort_values('week_start') for m in [L,C]]
    assert a.week_start.tolist()==b.week_start.tolist()
    n=len(a)
    for block in [13,4,26]:
        t=time.perf_counter()
        starts=rng.integers(0,n-block+1,(5000,(n+block-1)//block))
        # 两模型共用整周索引，尾块截断至157周
        idx=(starts[:,:,None]+np.arange(block)).reshape(5000,-1)[:,:n]
        indices[str(block)]=idx.astype('uint8')
        left,right=metrics(a,idx),metrics(b,idx)
        base,fix=metrics(a),metrics(b)
        batch=[]
        for k in left:
            delta=right[k]-left[k];lo,hi=np.quantile(delta,[.025,.975])
            batch.append(dict(block=block,metric=k,draws=len(idx),delta=fix[k]-base[k],lower=lo,upper=hi,excludes_zero=lo>0 or hi<0))
        sec=time.perf_counter()-t
        rows.extend(dict(z,seconds=sec) for z in batch)
    np.savez_compressed(O/'indices.npz',**indices)
    table(pd.DataFrame(rows),'precision_bootstrap')
def main():
    base=pd.read_parquet(O.parent/'validation_baselines.parquet').sort_values(['week_start','geoid'])
    z=pd.concat([pd.read_parquet(f) for f in sorted((O/'runs').glob('*/*/pred.parquet'))],ignore_index=True)
    align=[];ws=[];first=[]
    assert set(z.model)==set(NAMES)
    for name,g in z.groupby('model'):
        g=g.sort_values(['week_start','geoid'])
        for k,j in [('geoid','geoid'),('week_start','week_start'),('actual_count','target'),('forecast_origin','forecast_origin'),('usable_from_local','usable_from_local')]:
            np.testing.assert_array_equal(g[k].values,base[j].values)
        assert g.predicted_count.ge(0).all() and np.isfinite(g.predicted_count).all()
        assert not g.duplicated(spec.KEY).any() and g.training_cutoff.le(g.forecast_origin).all()
        align.append(dict(model=name,n=len(g),unique_weeks=g.week_start.nunique(),geoids=g.geoid.nunique(),excluded=len(base)-len(g),duplicates=g.duplicated(spec.KEY).sum(),target_mismatch=(g.actual_count.values!=base.target.values).sum()))
        ws.append(weekly(g).assign(model=name))
        if name in [L,C]:first.append(dict(model=name,**metrics(weekly(g,'epoch1'))))
    z.drop(columns='epoch1').to_parquet(O/'validation_predictions.parquet',index=False)
    table(pd.DataFrame(align),'alignment_checks')
    table(pd.DataFrame(first),'same_epoch')
    table(pd.concat([pd.read_csv(f) for f in sorted((O/'runs').glob('*/*/scale.csv'))]),'scaler_precision_comparison')
    w=pd.concat(ws,ignore_index=True)
    w['year']=w.week_start.dt.year;w['quarter']=w.week_start.dt.to_period('Q').astype(str)
    table(w,'weekly_statistics')
    for key,name in [(None,'model'),('year','annual'),('quarter','quarterly')]:
        rows=[]
        for m,x in w.groupby('model'):
            for period,g in (x.groupby(key) if key else [('all',x)]):
                rows.append(dict(model=m,period=period,n=g.n.sum(),**metrics(g)))
        table(pd.DataFrame(rows),name+'_metrics')
    bootstrap(w)
    for name in ['model_metrics','same_epoch','precision_bootstrap']:
        r=pd.read_csv(O/(name+'.csv'))
        print(r.iloc[:,:7].to_string(index=False) if 'block' not in r else r[r.metric.isin(['mae','rmse','deviance','bias'])].to_string(index=False))
    t=pd.read_csv(O/'training_manifest.csv')
    print(t.groupby('model').agg({'seconds':'sum','best_epoch':'mean','stopping_epoch':'mean','gpu_peak_mb':'max'}))
    print(t[t.model.isin([L,C])].pivot(index='quarter',columns='model',values=['best_epoch','stopping_epoch']))
if __name__=='__main__':main()
