"""训练完成后统一评分。默认全样本；--smoke 仅以人工计数检查接口。"""
from panel import O,R,CFG,COLS,pm,np,pd
from metrics import scores,ranking,summary,calibration
from scipy.stats import rankdata
import torch,time,json,sys
import pyarrow as pa,pyarrow.parquet as pq

MODELS=['A','B','C','D','E','E0','E1','E2','E3','E4','F','G','H','J','I']
def seeds(k):return [0] if k in ('A','B','C','D') else CFG['seeds']
def load_preds(x,k,seed):
    if k in ('A','B'):
        return x.mu.values, x.global_alpha.values if k=='B' else np.zeros(len(x))
    preds=[]
    stage='fixed' if k in COLS or k=='C' else 'refit'
    for q,g in x.groupby('quarter',sort=True):
        z=torch.load(O/'runs'/q/f'{k}_{seed}_{stage}.pt',weights_only=True,map_location='cpu')
        p=z['pred'].numpy()
        assert p.shape==(len(g),2) and json.loads(z['info'])['origin']==str(g.forecast_origin_local.min())
        preds.append(p)
    return np.concatenate(preds).T

def groups(x):
    for col in ['quarter','year','bin']:
        for name,g in x.groupby(col):
            yield col,str(name) if col!='bin' else pm.DEFAULT_INTENSITY_LABELS[name],g.index.values
    for c in (5,10):yield 'tail','y>='+str(c),np.flatnonzero(x.target>=c)
    yield 'period','2017Q1-Q3',np.flatnonzero(x.quarter<='2017Q3')
    yield 'period','2017Q4-2019Q4',np.flatnonzero(x.quarter>'2017Q3')

def associations(x,d,identity):
    # 仅作预测后的诊断，包括控制预测均值秩后的部分相关
    alpha=d['alpha']
    if not np.isfinite(alpha).all() or alpha.std()==0:return []
    def z(v):
        r=rankdata(v)
        return (r-r.mean())/r.std()
    m=z(d['mu'])
    a=z(alpha)
    def rho(v):return np.mean(a*v)
    r=rho(m)
    out=[]
    for k,v in dict(intensity=x.total_rolling_mean_52,mu=d['mu'],historical_var=x.total_rolling_std_52**2,
        zero52=x.zero52,spatial=x.s1_nbr_roll52,month=x.calendar_month,sin=x.week_of_year_sin,
        cos=x.week_of_year_cos,abs_error=d['ae'],signed_error=d['signed'],
        abs_pearson=d['ae']/np.sqrt(d['mu'])).items():
        t=z(v)
        h=np.mean(t*m)
        denom=(1-r*r)*(1-h*h)
        out.append(dict(**identity,feature=k,spearman=rho(t),partial_mu=(rho(t)-r*h)/np.sqrt(denom) if denom>1e-10 else np.nan))
    return out

def write(df,name):
    df.to_csv(O/(name+'.csv'),index=False)

def main():
    t=time.perf_counter()
    x=pd.read_parquet(O/'validation_keys.parquet').reset_index(drop=True)
    assert x.sort_values(['week_start','geoid']).index.equals(x.index)
    x['quarter']=x.week_start.dt.to_period('Q').astype(str)
    x['year']=x.week_start.dt.year
    y=x.target.to_numpy(float)
    segments=list(groups(x))
    rows=[]; strata=[]; hist=[]; weekly=[]; assoc=[]; drift=[]
    writer=None
    for k in MODELS:
        preds=[load_preds(x,k,s) for s in seeds(k)]
        if len(preds)>1:preds.append(tuple(np.stack(p) for p in zip(*preds)))
        for seed,(m,a) in zip(seeds(k)+[-1],preds):
            ident=dict(model=k,seed=seed,estimate='mixture' if seed==-1 else 'single')
            d,tail=scores(y,m,a)
            if k in COLS or k in ['A','B','C']:np.testing.assert_array_equal(d['mu'],x.mu)
            rank=ranking(d['mu'])
            rows.append(dict(**ident,**summary(d,np.arange(len(x)),rank),**calibration(d['mu'],y),**tail))
            for by,value,ii in segments:
                strata.append(dict(**ident,by=by,group=value,**summary(d,ii,rank)))
            for i,n in enumerate(np.histogram(d['pit'],np.linspace(0,1,21))[0]):
                hist.append(dict(**ident,left=i/20,count=n,density=20*n/len(x)))
            assoc.extend(associations(x,d,ident))
            if np.isfinite(d['alpha']).all():
                mat=pd.DataFrame({'quarter':x.quarter,'geoid':x.geoid,'alpha':d['alpha']}).groupby(['quarter','geoid']).alpha.mean().unstack()
                for j in range(1,len(mat)):
                    l,r=mat.iloc[j-1],mat.iloc[j]
                    drift.append(dict(**ident,quarter=mat.index[j],mean_change=r.mean()-l.mean(),
                        mean_abs_change=abs(r-l).mean(),rank_stability=l.corr(r,method='spearman') if l.nunique()>1 and r.nunique()>1 else np.nan))
            w=pm.weekly_aggregate_prob(x.week_start.values,d).assign(**ident)
            w['sum_brier']=d['brier'].reshape(-1,603).sum(1)
            weekly.append(w)
            df=x[['week_start','geoid','quarter','bin','forecast_origin_local','usable_from_local']].assign(**ident)
            for col in ['y','mu','alpha','variance','nll','rps','p0','brier','pit']+[s+l for l,*_ in pm.INTERVAL_SPECS for s in ['lo','hi']]:
                df[col]=d[col]
            table=pa.Table.from_pandas(df,preserve_index=False)
            if writer is None:writer=pq.ParquetWriter(O/'validation_predictions.parquet',table.schema,compression='zstd')
            writer.write_table(table)
            print(k,seed,tail,round(time.perf_counter()-t,1),flush=True)
    writer.close()
    allrows=pd.DataFrame(rows)
    write(allrows,'seed_metrics')
    base=allrows[allrows.seed!=-1].drop(columns=['seed','estimate']).groupby('model',sort=False)
    means=base.mean().reset_index()
    means['estimate']=np.where(means.model.isin(list('ABCD')),'single','mean_scores')
    combined=pd.concat([means,allrows[allrows.seed==-1].drop(columns='seed')],ignore_index=True)
    write(combined,'model_metrics')
    write(combined[combined.estimate!='mixture'],'ablation_results')
    write(base[['mean_nll','discrete_rps','mae','bias','brier','zero_gap','alpha_mean']].agg(['mean','std','min','max']).stack(level=0,future_stack=True).rename_axis(['model','metric']).reset_index(),'seed_stability')
    write(pd.DataFrame(assoc),'alpha_correlations')
    write(pd.DataFrame(drift),'alpha_stability')
    write(pd.DataFrame(hist),'pit_histogram')
    write(pd.concat(weekly),'weekly_scores')
    g=pd.DataFrame(strata)
    means=g[g.seed>0].drop(columns=['seed','estimate']).groupby(['model','by','group']).mean().reset_index()
    g=pd.concat([g,means.assign(seed=-2,estimate='mean_scores')],ignore_index=True)
    for by,name in zip(['quarter','year','bin','tail','period'],['quarterly_metrics','annual_metrics','dispersion_by_intensity','tail_metrics','period_metrics']):
        write(g[g.by==by],name)
    v=pd.concat([allrows.assign(by='overall',group='all'),g],ignore_index=True)
    sel=['model','seed','estimate','by','group','n']
    write(v[sel+['actual_zero','pred_zero','zero_gap','brier']],'zero_calibration')
    write(v[sel+[c for c in v if c.startswith(('cov','width','score'))]],'interval_coverage')
    write(v[sel+[c for c in v if c.startswith('alpha_')]+['variance','bias','mean_nll','discrete_rps']],'alpha_distribution')
    print('EVAL COMPLETE',time.perf_counter()-t)

def smoke():
    rng=np.random.default_rng(42)
    y=rng.poisson(1,6030).astype(float)
    m=np.exp(rng.normal(0,.5,len(y)))
    a=rng.uniform(.01,.4,len(y))
    d,_=scores(y,m,a)
    e,_=scores(y,np.stack([m]*3),np.stack([a]*3))
    for k in set(d)-{'alpha'}:np.testing.assert_allclose(d[k],e[k],rtol=0,atol=1e-11)
    print('mixture identity OK')
if __name__=='__main__':
    smoke() if '--smoke' in sys.argv else main()

