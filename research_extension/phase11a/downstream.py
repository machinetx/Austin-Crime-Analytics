"""逐发生周快照构建历史特征，不从外层季度反向回填。"""
from priors import *
import train_p9 as p9
from score import weekly,metrics
import gc
arms=['F0','F1','F2','F3','F4','Oracle']
models=O/'models'
models.mkdir(exist_ok=True)
def exposures(s,method,lags):
    # 季度内每个 CBG 可能跨强度组，先按组计算，再按每周强度取值
    weights=s['weights']
    m=effective(s[method],np.repeat(np.arange(5),G),np.tile(weights,(5,1,1)),lags)
    return m.reshape(5,G,len(lags),4)[s['bins'],np.arange(G)]

def lag_inputs(params):
    p=np.ones((N,G,52),np.float32)
    pj={k:np.empty((N,G,4),np.float32) for k in spec.LAGS}
    wt=np.empty((N,G,4))
    m=np.empty((N,G));a=np.empty_like(m)
    for s in params.values():
        wk=s['wk']
        u=exposures(s,'D1',range(1,28))
        p[wk,:,:27]=u.sum(3).clip(0,1)
        wt[wk]=s['weights'].sum(-1)
        for k in pj:pj[k][wk]=u[:,:,k-1] if k<=27 else wt[wk]
        m[wk]=s['p1']
        a[wk]=s['a1'][s['bins']]
    assert np.all((p>0)&(p<=1))
    return p,pj,wt,m,a

def correct(total,bytype,p,typed,wt,m,a):
    # 同一潜在总强度的多项拆分；按缺失质量分配未报计数
    y,v,_,_=eb(total,p,m,a)
    post=m*(1+a*total)/(1+a*m*p)
    missing=np.maximum(wt-typed,0)
    corrected=bytype+missing*post[...,None]
    np.testing.assert_allclose(corrected.sum(-1),y,atol=2e-5,rtol=2e-6)
    return y,v,corrected

def histories(e):
    p,pj,wt,m,a=lag_inputs(get_params(180))
    Y=tensor(mature(e,180))
    panels={k:{} for k in ('F1','F2','Oracle','unc')}
    n=N-start
    sums={k:np.zeros((n,G)) for k in panels}
    squares={k:np.zeros((n,G)) for k in panels}
    def put(k,col,v):panels[k][col]=v.ravel().astype('float32')
    for lag,counts in observed(e,180):
        sl=slice(start-lag,N-lag)
        prob=p[sl,:,lag-1].astype(float)
        z=counts[sl].astype(float)
        raw=z.sum(2)
        pred,v,_,_=eb(raw,prob,m[sl],a[sl])
        ref=Y[sl]
        vals={'F1':raw/prob,'F2':pred,'Oracle':ref.sum(2),'unc':v}
        if lag in spec.LAGS:
            typ=pj[lag][sl].astype(float)
            _,_,ec=correct(raw,z,prob,typ,wt[sl],m[sl],a[sl])
            for arm,x in [('F1',z*wt[sl]/typ),('F2',ec),('Oracle',ref)]:
                put(arm,'total_lag_'+str(lag),vals[arm])
                for j,name in enumerate(['theft','burglary','auto_theft','robbery']):
                    put(arm,f'{name}_lag_{lag}',x[:,:,j])
            put('unc','var_'+str(lag),v)
            put('unc','complete_'+str(lag),prob)
        for k,b in vals.items():
            sums[k]+=b
            squares[k]+=b**2
            if lag in [4,8,13,52]:
                mean=sums[k]/lag
                if k=='unc':put(k,'var_mean_'+str(lag),mean/lag)
                else:
                    put(k,'total_rolling_mean_'+str(lag),mean)
                    put(k,'total_rolling_std_'+str(lag),np.maximum(0,squares[k]/lag-mean**2)**.5)
    return {k:pd.DataFrame(v) for k,v in panels.items()}

def spatial(df):
    weights,geo,_=p9.load_p9_weights()
    return pd.concat([p9.build_s1_features(df,weights['W_dist_decay'],geo),p9.build_m1_features(df,geo)],axis=1)

def features(d):
    h=histories(events())
    raw=pd.concat([d[p9.S0_TREE_COLS],spatial(d)],axis=1)
    raw.to_parquet(O/'F0.parquet',index=False)
    for k in ['F1','F2','Oracle']:
        assert set(h[k])==set(spec.HISTORY)
        local=d[p9.S0_TREE_COLS].copy()
        local[spec.HISTORY]=h[k][spec.HISTORY]
        cor=pd.concat([local,spatial(pd.concat([d[['geoid']],local],axis=1))],axis=1)
        assert cor.columns.equals(raw.columns) and np.isfinite(cor.values).all()
        cor.to_parquet(O/f'{k}.parquet',index=False)
    h['unc'].to_parquet(O/'unc.parquet',index=False)

def matrix(k):
    if k in ['F0','F1','F2','Oracle']:return pd.read_parquet(O/f'{k}.parquet')
    add=matrix('F2')[spec.HISTORY+p9.S1_COLS+p9.M1_COLS].add_prefix('eb_')
    parts=[matrix('F0'),add]
    if k=='F4':parts.append(pd.read_parquet(O/'unc.parquet'))
    return pd.concat(parts,axis=1)

def main():
    t0=time.perf_counter()
    d=p9.p8a_train.load()
    if not (O/'unc.parquet').exists():features(d)
    folds=[]
    for q,b,a,tr,h in p9.p8a_train.splits(d):
        folds.append((q,b.index,a.index,str(a.usable_from_local.max())))
    del a,b,tr,h
    ref=pd.read_parquet(R/'phase9/validation_predictions.parquet',filters=[('model','=','xgb_s1_m1')]).sort_values(['week_start','geoid'])
    logs=[];preds=[]
    (O/'xgb_config.json').write_text(json.dumps(p9.CFG['xgb'],indent=2))
    for k in ['F0','F3','F1','F2','F4','Oracle']:
        x=matrix(k)
        for q,ix,train,latest in folds:
            t=time.perf_counter()
            u=d.loc[ix,['week_start','geoid','target','forecast_origin_local','usable_from_local']].rename(columns={'target':'actual_count'})
            origin=u.forecast_origin_local.min()
            assert pd.Timestamp(latest)<=origin
            path=models/f'{q}_{k}.ubj'
            if k=='F0':
                path=R/'phase9/runs'/q/'xgb_s1_m1/model.ubj'
            net=p9.xgboost.XGBRegressor(**p9.CFG['xgb'])
            if path.exists():net.load_model(path)
            else:
                net.fit(x.iloc[train],d.loc[train,'target'])
                net.save_model(path)
            u['predicted_count']=net.predict(x.iloc[ix]).astype(float)
            if k=='F0':
                old=ref[ref.refit_quarter==q]
                for col in ['geoid','week_start','actual_count','predicted_count']:np.testing.assert_array_equal(old[col],u[col])
            u['model']=k;u['quarter']=q;u['fit']=origin;u['oracle']=k=='Oracle'
            preds.append(u)
            import psutil
            logs.append(dict(model=k,quarter=q,fit=origin,n_train=len(train),last_train=d.week_start.iloc[train[-1]],latest_usable=latest,
                        n_test=len(ix),n_features=x.shape[1],seconds=time.perf_counter()-t,oracle=k=='Oracle',reused_baseline=k=='F0',
                        rss_peak_mib=psutil.Process().memory_info().peak_wset/2**20))
            save(logs,'training_manifest')
            print(time.ctime(),q,k,round(logs[-1]['seconds'],2),flush=True)
        del x;gc.collect()
    out=pd.concat(preds,ignore_index=True)
    out.to_parquet(O/'downstream_predictions.parquet',index=False)
    ws=[];rows=[]
    for k,z in out.groupby('model'):
        w=weekly(z)
        ws.append(w.assign(model=k))
        for unit,label in [('all',np.repeat('all',157)),('year',w.week_start.dt.year),('quarter',w.week_start.dt.to_period('Q'))]:
            for g,b in w.groupby(label):rows.append(dict(model=k,unit=unit,group=str(g),**metrics(b)))
    save(pd.concat(ws),'forecast_weekly')
    save(rows,'downstream_metrics')
    print('complete',time.perf_counter()-t0)
if __name__=='__main__':main()

