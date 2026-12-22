"""历史补全。成熟标签只用于评分。点估计 N0/N1 不赋予概率分布。"""
from downstream import exposures
from priors import *
import pyarrow as pa,pyarrow.parquet as pq
def distribution(obs,truth,missing,a):
    # 未报告整数的预测分布平移 obs，RPS、NLL 不随平移改变
    y=(truth-obs).astype(int)
    assert y.min()>=0
    m=np.maximum(missing,1e-15)
    c=pm.discrete_cdf_sweep(y,m,a,min_k_floor=24,y_margin=3)
    assert c['max_tail_prob']<1e-8
    out=dict(nll=-nb2_loglik_elements(y,m,a),rps=c['rps'])
    for level,lo,hi in pm.INTERVAL_SPECS:
        out['lo'+level]=obs+c['quantiles'][lo]
        out['hi'+level]=obs+c['quantiles'][hi]
    return out

def evaluate(H,field,kind,obs,truth,p,methods,meta,rows,weekly,probs,weights=None):
    n=len(obs)
    cuts=[('all','all',slice(None))]
    for col in ['year','quarter','intensity','observed']:
        labels=meta[col] if col!='observed' else np.where(obs>0,'positive','zero')
        for g in np.unique(labels):cuts.append((col,g,np.flatnonzero(labels==g)))
    pred={}
    for name,obj in methods.items():
        x=obj[0];error=x-truth
        prob=distribution(obs,truth,obj[1],obj[2]) if len(obj)>1 else {}
        pred[name]=x
        if prob:
            pred[name+'_var']=obj[1]+obj[2]*obj[1]**2
            pred[name+'_a']=obj[2]
            for col,v in prob.items():pred[name+'_'+col]=v
        if kind=='total':
            mat=error.reshape(157,G)
            weekly.append(pd.DataFrame(dict(H=H,field=field,method=name,week_start=W[val:],
                mse=(mat**2).mean(1),bias=mat.mean(1),mae=np.abs(mat).mean(1))))
        for col,g,idx in cuts:
            e=error[idx];s=truth[idx].sum()
            r=dict(H=H,field=field,crime=kind,method=name,dimension=col,group=g,n=len(e),
                mae=abs(e).mean(),rmse=np.sqrt((e**2).mean()),bias=e.mean(),aggregate_error=e.sum(),
                relative_gap=-e.sum()/s if s else np.nan,variance=x[idx].var(),actual=truth[idx].mean(),predicted=x[idx].mean())
            if prob:
                r.update(nll=prob['nll'][idx].mean(),rps=prob['rps'][idx].mean())
                for l,*_ in pm.INTERVAL_SPECS:
                    lo=prob['lo'+l][idx];hi=prob['hi'+l][idx]
                    r['coverage'+l]=((lo<=truth[idx])&(truth[idx]<=hi)).mean()
                    r['width'+l]=(hi-lo).mean()
            rows.append(r)
    return pred

def exposure_arrays(params,H):
    allp={k:np.ones((209,G,52),dtype='float64') for k in ['D0','D1','D2','D3','uniform','pooled']}
    bytype=np.empty((209,G,5,4))
    wt=np.empty((209,G,4))
    for s in params.values():
        wk=s['wk']
        mask=wk>=val-52
        if not mask.any():continue
        ix=wk[mask]-val+52
        for k in allp:
            a=s
            if k=='uniform':a=dict(s,weights=np.ones((G,4,7))/28)
            if k=='pooled':
                weights=np.tile(s['weights'].mean(0),(G,1,1))
                a=dict(s,weights=weights)
            z=exposures(a,k if k.startswith('D') else 'D1',range(1,53))[mask]
            allp[k][ix]=z.sum(3).clip(0,1)
            if k=='D1':
                bytype[ix]=z[:,:,[l-1 for l in lags],:]
                wt[ix]=s['weights'].sum(2)
    return allp,bytype,wt

def calibration(rows,H,field,k,crime,obs,y,p,meta):
    # 用成熟案件作评价分母，不作签发权重
    for col in ['all','intensity','year','quarter']:
        for g in (['all'] if col=='all' else np.unique(meta[col])):
            ii=slice(None) if col=='all' else meta[col]==g
            n=y[ii].sum()
            if n==0:continue
            z=p[ii];a=obs[ii];b=y[ii]
            rows.append(dict(H=H,field=field,model=k,crime=crime,dimension=col,group=g,n=n,
                reported=a.sum(),actual=a.sum()/n,predicted=(b*z).sum()/n,gap=(b*z-a).sum()/n,
                brier=(a*(1-z)**2+(b-a)*z**2).sum()/n,
                logloss=-(xlogy(a,z)+xlogy(b-a,1-z)).sum()/n))

def main():
    e=events()
    frame=pd.read_parquet(O/'prior_rows.parquet')
    weekly=[];rows=[];cal=[];parts=[];sensitivity=[]
    for H in [180,365]:
        beginning=time.perf_counter()
        params=get_params(H)
        allp,typ,wt=exposure_arrays(params,H)
        mat=tensor(mature(e,H))
        w=W[val:].repeat(G)
        base=frame[(frame.H==H)&(frame.week_start>=W[val-52])].sort_values(['week_start','geoid'])
        assert len(base)==209*G
        meta=dict(year=w.year.values,quarter=w.to_period('Q').astype(str).values,
            intensity=groups(np.load(O/'intensity.npy')[val:]).ravel())
        sums={}
        for lag,arr in observed(e,H):
            sl=slice(val-lag,N-lag)
            ix=slice(52-lag,209-lag)
            ref=mat[sl].reshape(-1,4)
            x=arr[sl].reshape(-1,4).astype(float)
            obs=x.sum(1)
            y=ref.sum(1).astype(float)
            prior=base.iloc[(52-lag)*G:(209-lag)*G]
            assert (prior.week_start.values==(w-pd.Timedelta(weeks=lag)).values).all()
            p=allp['D1'][ix,:,lag-1].ravel()
            m=prior.P1.values
            a=prior.A1.values
            vals={'N0':(obs,),'N1':(obs/p,)}
            for label,alpha in [('N2',prior.A0.values),('N3',a),('N4',prior.A2.values)]:
                est,v,miss,ap=eb(obs,p,m,alpha)
                vals[label]=(est,miss,ap)
            for k,z in dict(truth=y,**{k:b[0] for k,b in vals.items()}).items():sums[k]=sums.get(k,0)+z
            if lag in lags:
                field=f'lag{lag}'
                pred=evaluate(H,field,'total',obs,y,p,vals,meta,rows,weekly,cal)
                parts.append(pd.DataFrame(dict(H=H,week_start=w,geoid=np.tile(ids,157),field=field,
                    truth=y,p=p,prior=m,alpha=a,**pred)))
                for method,z in allp.items():
                    prob=z[ix,:,lag-1].ravel()
                    calibration(cal,H,field,method,'total',obs,y,prob,meta)
                    zhat=eb(obs,prob,m,a)[0]
                    sensitivity.append(dict(H=H,field=field,method=method,prior='P1',alpha='A1',n=len(y),
                        mae=abs(zhat-y).mean(),rmse=np.mean((zhat-y)**2)**.5,bias=(zhat-y).mean()))
                for label,v0,aa in [('P0',prior.P0.values,a),('P2',prior.P2.values,a),('P2_E3',prior.P2.values,prior.alpha.values)]:
                    valid=np.isfinite(v0)&np.isfinite(aa)
                    if not valid.any():continue
                    for priorname,est in [(label,eb(obs,p,v0,aa)[0])]+([('P1_matched',vals['N3'][0]),('P2_matched',eb(obs,p,v0,a)[0])] if label=='P2_E3' else []):
                        er=(est-y)[valid]
                        sensitivity.append(dict(H=H,field=field,method='D1',prior=priorname,alpha='E3' if priorname=='P2_E3' else 'A1',n=len(er),
                            mae=abs(er).mean(),rmse=np.mean(er**2)**.5,bias=er.mean()))
                weights=wt[ix].reshape(-1,4)
                typed=typ[ix,:,lags.index(lag)].reshape(-1,4)
                pc=np.minimum(1,typed/weights)
                direct=(x/pc).sum(1)
                sensitivity.append(dict(H=H,field=field,method='type_HT',n=len(y),mae=abs(direct-y).mean(),rmse=np.mean((direct-y)**2)**.5,bias=(direct-y).mean()))
                for j in range(4):
                    o=x[:,j];t=ref[:,j]
                    by={'N0':(o,),'N1':(o/pc[:,j],)}
                    for name,alpha in [('N2',prior.A0.values),('N3',a),('N4',prior.A2.values)]:
                        miss=np.maximum(weights[:,j]-typed[:,j],0)*m*(1+alpha*obs)/(1+alpha*m*p)
                        by[name]=(o+miss,miss,alpha/(1+alpha*obs))
                    calibration(cal,H,field,'D1',T[j],o,t,pc[:,j],meta)
                    evaluate(H,field,T[j],o,t,pc[:,j],by,meta,rows,weekly,cal)
                print(H,field,time.perf_counter()-beginning,flush=True)
            if lag in [4,13,52]:
                # 滚动均值只作点估计，不额外假设各周后验独立
                vals={k:(sums[k]/lag,) for k in vals}
                field=f'rolling{lag}'
                pred=evaluate(H,field,'total',sums['N0']/lag,sums['truth']/lag,None,vals,meta,rows,weekly,cal)
                parts.append(pd.DataFrame(dict(H=H,week_start=w,geoid=np.tile(ids,157),field=field,truth=sums['truth']/lag,**pred)))
        del allp,typ,wt,params
    save(cal,'probability_calibration')
    save(rows,'nowcasting_metrics')
    df=pd.DataFrame(rows)
    save(df[df.nll.notna()][['H','field','crime','method','dimension','group','n','nll','rps']+[k for k in df if k.startswith(('coverage','width'))]],'posterior_coverage')
    save(sensitivity,'sensitivity')
    save(pd.concat(weekly),'nowcast_weekly')
    pd.concat(parts,ignore_index=True).to_parquet(O/'nowcasting_predictions.parquet',compression='zstd',index=False)
    print('complete')
if __name__=='__main__':main()

