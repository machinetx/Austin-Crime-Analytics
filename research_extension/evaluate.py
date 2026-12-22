from config import *
import joblib
from sklearn.metrics import mean_poisson_deviance
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
def aligned():
    data=spec.load_data()
    test=data.loc[data.week_start.between(spec.TEST_START,spec.TEST_STOP,inclusive='left')]
    keys=['week_start','geoid']
    test=test.set_index(keys).sort_index()
    pred=R/'predictions'
    frames={}
    for f in [pred/'baselines.parquet',*pred.glob('*main_A_180.parquet'),*pred.glob('dl_*.parquet')]:
        x=pd.read_parquet(f)
        if f.stem=='baselines':x=x.query("scenario=='A' and maturity_days==180")
        assert x.scenario.eq('A').all() and x.maturity_days.eq(180).all()
        for m,g in x.groupby('model'):
            if f.stem!='baselines':
                assert g.fit_date.eq(g.groupby(g.week_start.dt.to_period('Q')).week_start.transform('min')).all()
            frames[m]=g.set_index(keys,verify_integrity=True).sort_index()
    frames['zero_prediction']=test[['target']].assign(prediction=0.)
    common=test.index
    for g in frames.values():common=common.intersection(g.index)
    rows=[]
    for m,g in frames.items():
        mismatch=(g.loc[common,'target']!=test.loc[common,'target']).sum()
        rows.append(dict(model=m,scenario='A',days=180,origin='week_start 00:00 America/Chicago (derived)',original=len(g),common=len(common),excluded=len(g)-len(common),missing=len(test.index.difference(g.index)),target_mismatch=mismatch))
    save(rows,'model_alignment')
    assert not any(r['target_mismatch'] for r in rows)
    return data,test.loc[common],{m:g.loc[common,'prediction'].to_numpy(float) for m,g in frames.items()}
def hotspot(m,y,p):
    # 索引按周和 GEOID 升序，稳定排序保证并列裁决与标签无关
    weeks=y.index.get_level_values(0)
    cuts=np.r_[0,np.cumsum(weeks.value_counts(sort=False).to_numpy())]
    grid=np.array([1,2,5,10,15,20,25,30,40,50,60,70,80,90,100])
    hits=[];rev=[];total=[];coverage=[];ties=[]
    for a,b in zip(cuts,cuts[1:]):
        v=p[a:b];t=y.iloc[a:b].to_numpy(float)
        if not t.sum():continue
        k=(grid*len(t)+99)//100
        order=np.argsort(-v,kind='stable')
        hits.append(t[order].cumsum()[k-1])
        rev.append(t[::-1][np.argsort(-v[::-1],kind='stable')].cumsum()[k-1])
        ties.append((k<len(t))&(v[order[k-1]]==v[order[np.minimum(k,len(t)-1)]]))
        total.append(t.sum());coverage.append(k/len(t))
    w=np.array(total)[:,None];c=np.array(coverage)
    out=dict(model=m,pct=grid,valid=len(w),zero_weeks=len(cuts)-1-len(w),coverage=c.mean(0),tie_weeks=np.sum(ties,0))
    for label,h in [('',hits),('_reverse',rev)]:
        out['macro'+label]=(h/w).mean(0)
        out['micro'+label]=np.sum(h,0)/w.sum()
        out['lift_macro'+label]=(h/w/c).mean(0)
        out['lift_micro'+label]=np.sum(h,0)/(w*c).sum(0)
    return pd.DataFrame(out)
def main():
    data,test,models=aligned()
    y=test.target.astype(float)
    scores=[];curves=[]
    for m,p in models.items():
        assert np.isfinite(p).all() and p.min()>=0
        e=p-y.to_numpy()
        scores.append(dict(model=m,n=len(p),mae=np.abs(e).mean(),rmse=np.sqrt(np.mean(e**2)),bias=e.mean(),
            poisson_deviance=mean_poisson_deviance(y,np.maximum(p,EPS)),minimum=p.min(),zeros=(p==0).sum(),floored=(p<EPS).sum()))
        curves.append(hotspot(m,y,p))
    s=pd.DataFrame(scores).set_index('model')
    old=pd.read_csv(ROOT/'results/metrics/final_model_comparison.csv').set_index('model')
    assert set(s.index)==set(old.index)
    for k in ['mae','rmse','poisson_deviance']:
        s['published_'+k]=old[k]
        s['delta_'+k]=s[k]-old[k]
        for ref in ['rolling_4w_average','poisson']:
            s[k+'_gain_vs_'+ref]=1-s[k]/s.loc[ref,k]
    save(s.reset_index(),'baseline_reproduction')
    print(s.iloc[:,:8].to_string(),s.filter(like='delta').abs().max())
    h=pd.concat(curves)
    save(h,'hotspot_metrics')
    for k in ('macro','lift_macro'):
        fig,ax=plt.subplots(figsize=(10,5),layout='constrained')
        for m,g in h.groupby('model'):
            ax.plot(g.coverage*100,g[k],label=m,lw=2.5 if m=='rolling_4w_average' else 1.2)
        ax.plot([1,100],[1,1] if k.startswith('lift') else [.01,1],ls='--',color='black',label='Random expectation')
        title='Hit Rate' if k=='macro' else 'Lift'
        ax.set(xlabel='Actual coverage (%)',ylabel='Weekly macro '+title,title=title+' vs Coverage | A, 180 days')
        ax.legend(loc='center left',bbox_to_anchor=(1,0.5),fontsize=8)
        fig.savefig(OUT/(k+'.png'),dpi=165)
    for m,g in h[h.pct.isin([5,10,20])].groupby('model'):
        print(m,*['%.2f/%.3f'%(100*r.macro,r.lift_macro) for r in g.itertuples()])
    # 逐季加载原模型，不重新估计参数
    b=[]
    for date,block in spec.test_quarters(data):
        model=joblib.load(SRC/'models/poisson_main_A_180'/f'{date.date()}.joblib')
        out=model.predict(block[spec.FEATURES+['geoid']])
        diff=np.abs(out-pd.Series(models['poisson'],index=test.index).reindex(pd.MultiIndex.from_frame(block[['week_start','geoid']])).values)
        b.append(dict(fit=date,n=len(out),max_abs=diff.max(),outside=(diff>1e-9).sum()))
    save(b,'level_b')
    print('Level B',max(x['max_abs'] for x in b))
if __name__=='__main__':main()
