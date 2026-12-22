from common import *
from scipy.special import xlogy
from solvers import solve
def stats(x):
    x=pd.Series(x,dtype=float)
    return dict(n=len(x),mean=x.mean(),variance=x.var(),sd=x.std(),vmr=x.var()/x.mean() if x.mean() else np.nan,
      zero=x.eq(0).mean(),skew=x.skew(),excess_kurtosis=x.kurt(),median=x.median(),maximum=x.max(),**{'p'+str(q):x.quantile(q/100) for q in [75,90,95,99]})
def residual(y,p):
    u=np.maximum(p,1e-6)
    return (y-u)/np.sqrt(u),np.sign(y-u)*np.sqrt(np.maximum(0,2*(xlogy(y,y/u)-y+u)))
def nbzero(p,a):return np.exp(-p) if a<=1e-10 else np.exp(-np.log1p(a*p)/a)
def bins(dims):
    for dim,z in dims.items():
        for k,idx in pd.Series(np.asarray(z)).groupby(np.asarray(z)).indices.items():yield dim,k,idx
def main():
    truth,m=data();y=truth.values.astype(float);w,g=truth.index.to_frame(index=False).values.T
    dt=pd.DatetimeIndex(w);intensity=groups(features(truth).total_rolling_mean_52)
    dims=dict(all=np.repeat('all',len(y)),year=dt.year,quarter=dt.to_period('Q').astype(str),intensity=intensity,geoid=g)
    dist=[dict(dim=k,group=v,**stats(y[i])) for k,v,i in bins(dims)]
    types=pd.read_parquet(R/'types.parquet').loc[truth.index]
    for k in types:dist.append(dict(dim='crime',group=k,**stats(types[k])))
    save(dist,'distribution_summary')
    disp=[];zeros=[];cal=[];error=[];tails=[];params=[];res=pd.DataFrame(index=truth.index)
    cat=pd.cut(y,[-1,0,1,2,4,9,np.inf],labels=['0','1','2','3-4','5-9','10+'])
    for name in m:
        p=m[name].values;e=p-y;r,rd=residual(y,p)
        res[name+'_pearson']=r;res[name+'_deviance']=rd
        a=((y-p)**2-p).sum()/(p@p)
        fit=solve(design(p),y,method='irls')
        assert fit['converged']
        params.append(dict(model=name,intercept=fit['beta'][0],slope=fit['beta'][1],ratio=y.sum()/p.sum(),zero_predictions=(p==0).sum()))
        cut=dict(q10=pd.qcut(p,10,duplicates='drop').codes,q20=pd.qcut(p,20,duplicates='drop').codes,fixed=groups(pd.Series(p)))
        for dim,key,i in bins({**dims,**cut}):
            t=y[i];u=p[i];z=np.exp(-u);nz=nbzero(u,max(0,a))
            pre=dict(model=name,dim=dim,group=key,n=len(i),observed=t.mean(),predicted=u.mean())
            if dim in cut:
                cal.append(dict(**pre,bias=e[i].mean(),mae=abs(e[i]).mean(),rmse=(e[i]@e[i]/len(i))**.5,gap=(t-u).mean(),ratio=t.sum()/u.sum()))
            az=(t==0).sum()
            zeros.append(dict(**pre,actual_zero=az,expected_zero=z.sum(),actual_rate=az/len(t),expected_rate=z.mean(),gap=az/len(t)-z.mean(),oe=az/z.sum(),nb_rate=nz.mean(),nb_gap=az/len(t)-nz.mean()))
            if dim!='geoid':
                raw=((t-u)**2-u).sum()/(u@u)
                disp.append(dict(**pre,variance=t.var(),expected_variance=u.mean()+u.var(),pearson=(r[i]**2).mean(),actual_zero=az/len(t),expected_zero=z.mean(),alpha=raw,alpha_positive=max(0,raw)))
        for dim,key,i in bins(dict(actual=cat,intensity=intensity,binary=y>0)):
            err=e[i]
            error.append(dict(model=name,dim=dim,group=key,n=len(i),proportion=len(i)/len(y),prediction=p[i].mean(),actual=y[i].mean(),bias=err.mean(),mae=abs(err).mean(),rmse=np.mean(err**2)**.5,sae=abs(err).sum(),sse=err@err,mae_part=abs(err).sum()/len(y),mse_part=err@err/len(y),bias_part=err.sum()/len(y)))
        for j in range(1,int(y.max())+1):
            i=y>=j
            tails.append(dict(model=name,threshold=j,n=i.sum(),mean_share=y[i].sum()/y.sum(),variance_share=((y[i]-y.mean())**2).sum()/((y-y.mean())**2).sum(),sae_share=abs(e[i]).sum()/abs(e).sum(),sse_share=(e[i]**2).sum()/(e**2).sum()))
    for rows,file in [(disp,'dispersion_diagnostics'),(zeros,'zero_probability'),(cal,'calibration_bins'),(error,'error_decomposition'),(tails,'tail'),(params,'calibration_metrics')]:
        save(rows,file);print(file,pd.DataFrame(rows).head(1).to_string())
    res.to_parquet(R/'residuals.parquet')
def uncertainty():
    truth,m=data();y=truth.values.astype(float)
    rows=[];log=[]
    sums=lambda z:z.reshape(157,603).sum(1)
    feat=read('weekly_completeness')
    for block,W in weights():
        n=603*157
        def ci(name,k,v,point):
            assert np.isfinite(v).all()
            lo,hi=np.quantile(v,[.025,.975])
            rows.append(dict(block=block,model=name,metric=k,point=point,lower=lo,upper=hi))
        est={}
        for name in m:
            p=m[name].values;e=p-y
            metrics=dict(pearson=residual(y,p)[0]**2,zero_gap=(y==0)-np.exp(-p),bias=e,mae=abs(e),rmse=e**2)
            est[name]={}
            for k,z in metrics.items():
                v=W@sums(z)/n;pt=z.mean()
                if k=='rmse':v=np.sqrt(v);pt=np.sqrt(pt)
                est[name][k]=(v,pt);ci(name,k,v,pt)
            ci(name,'ratio',(W@sums(y))/(W@sums(p)),y.sum()/p.sum())
            f=pd.read_parquet(R/f'fits_{name}_{block}.parquet')
            log.append(dict(model=name,block=block,n=len(f),failed=(~f.converged).sum(),iterations=f.iterations.mean(),max_iterations=f.iterations.max(),max_gradient=f.gradient.max(),max_condition=f.condition.max(),backtracks=f.backtracks.sum(),seconds=f.total_seconds.iloc[0]))
            save(log,'solver_convergence')
            assert f.converged.all()
            src=read('calibration_metrics').set_index('model')
            for k in ['intercept','slope']:ci(name,k,f[k],src.loc[name,k])
        for k in ['bias','mae','rmse']:
            l,a=est['mse_corrected'][k];r,b=est['xgboost'][k]
            ci('MLP-XGB',k,l-r,a-b)
        for (days,k),g in feat.groupby(['days','feature']):
            g=g.sort_values('week')
            ci(str(days),k,(W@g.visible.values)/(W@g.mature.values),g.visible.sum()/g.mature.sum())
    save(rows,'bootstrap_results')
if __name__=='__main__':
    main()
    if len(list(R.glob('fits_*.parquet')))==15:uncertainty()
