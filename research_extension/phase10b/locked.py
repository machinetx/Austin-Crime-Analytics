"""严格标签禁用敏感性。Q1-Q3 原样，之后复用最后一个完全不含验证期训练目标的季度。"""
from panel import O,R,CFG,p9,get_panel,NEURAL,COLS,np,pd,pm
from evaluate_b import seeds,load_preds,MODELS
from metrics import ranking,summary,scores
from nb import torch,Heads,Disp
from bootstrap import compare
import time,pyarrow as pa,pyarrow.parquet as pq

def frozen(x,k,s):
    root=O/'runs/2017Q3'
    if k=='A':return x.mu.values,np.zeros(len(x))
    if k=='B':return x.mu.values,np.repeat(x.global_alpha.iloc[0],len(x))
    fixed=k in COLS
    stage='fixed' if fixed or k=='C' else 'refit'
    z=torch.load(root/f'{k}_{s}_{stage}.pt',weights_only=True,map_location='cpu')['state']
    if k=='C':return x.mu.values,np.take(z['alphas'],x.bin)
    sc=torch.load(root/((k if fixed else 'refit')+'.scaler'),weights_only=True,map_location='cpu')
    assert sc['last'][:10]=='2016-12-26'
    cols=sc['cols']
    v=torch.as_tensor(x[cols].to_numpy('float32'),device='cuda')
    if fixed:
        idx=[j for j,c in enumerate(cols) if c.startswith('total_') or c=='mu']
        v[:,idx]=v[:,idx].log1p()
    features=((v.double()-sc['mean'].cuda())/sc['scale'].cuda()).float()
    if k=='D':features=features.double()
    g=torch.as_tensor(x.mu.values if fixed else x.geo.values,device='cuda')
    net=Disp(len(cols),k=='D') if fixed else Heads(len(cols),k)
    if k=='D':net.double()
    net.load_state_dict(z)
    net.eval().cuda()
    with torch.no_grad():
        m,a=net(features,g)
    return m.cpu().numpy(),a.cpu().numpy()

def main():
    start=time.perf_counter()
    d=get_panel()
    x=d[d.week_start>='2017-01-02'].reset_index(drop=True)
    x['quarter']=x.week_start.dt.to_period('Q').astype(str)
    first=x[x.quarter<='2017Q3']
    later=x[x.quarter>='2017Q3'].copy()
    model=p9.xgboost.XGBRegressor(n_jobs=6)
    model.load_model(R/'phase9/runs/2017Q3/xgb_s1_m1/model.ubj')
    later['mu']=model.predict(later[p9.S0_TREE_COLS+p9.S1_COLS+p9.M1_COLS]).astype(float)
    y=x.target.to_numpy(float)
    n=sum(later.quarter=='2017Q3')
    w=[];rows=[]
    writer=None
    for k in MODELS:
        for s in seeds(k):
            m,a=load_preds(first,k,s)
            mm,aa=frozen(later,k,s)
            np.testing.assert_allclose(mm[:n],m[-n:],rtol=2e-6,atol=1e-7)
            np.testing.assert_allclose(aa[:n],a[-n:],rtol=2e-6,atol=1e-7)
            m=np.r_[m,mm[n:]]
            a=np.r_[a,aa[n:]]
            dct,_=scores(y,m,a)
            w.append(pm.weekly_aggregate_prob(x.week_start.values,dct).assign(model=k,seed=s,estimate='single'))
            rows.append(dict(model=k,seed=s,**summary(dct,np.arange(len(x)),ranking(m))))
            tbl=pa.Table.from_pandas(x[['week_start','geoid','quarter','target']].assign(
                fit_quarter=x.quarter.clip(upper='2017Q3'),model=k,seed=s,mu=m,alpha=a),preserve_index=False)
            if writer is None:writer=pq.ParquetWriter(O/'locked_predictions.parquet',tbl.schema,compression='zstd')
            writer.write_table(tbl)
            print(k,s,round(time.perf_counter()-start,2),flush=True)
    writer.close()
    pd.DataFrame(rows).to_csv(O/'locked_seed_metrics.csv',index=False)
    pd.DataFrame(rows).drop(columns='seed').groupby('model').mean().to_csv(O/'locked_metrics.csv')
    b=compare(pd.concat(w),['E-B']+CFG['secondary'])
    b['primary']=b['confirmatory_gain']=False
    b.to_csv(O/'locked_bootstrap.csv',index=False)
    print('LOCKED COMPLETE',time.perf_counter()-start)
if __name__=='__main__':main()

