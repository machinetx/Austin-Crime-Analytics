"""逐样本离散概率评分与等权混合。单分布直接使用 Phase 10A 的 CDF 扫描。"""
from panel import pm,np,pd
from nb_solver import nb2_loglik_elements
from scipy.special import xlogy,logsumexp
import torch

def mixture(y,mu,a):
    # 分量分别递推概率，再求混合 CDF。混合分布不近似为单一 NB。
    def gpu(x):return torch.as_tensor(x,dtype=torch.float64,device='cuda')
    m,al,obs=map(gpu,(mu,a,y))
    p=gpu(np.stack([pm.zero_prob(x,z) for x,z in zip(mu,a)]))
    p0=p.mean(0)
    cdf=p0.clone()
    R=(cdf-(obs==0).double()).square()
    low=torch.zeros_like(obs)
    mass=torch.where(obs==0,p0,0.)
    taus=gpu(pm.QUANTILE_LEVELS)[:,None]
    q=(cdf[None,:]<taus).long()
    # NB2 递推在 alpha=0 连续退化为 Poisson
    ratio=m/(1+al*m)
    for k in range(1,10001):
        p=p*ratio*((1+(k-1)*al)/k)
        at=(obs==k)
        low=torch.where(at,cdf,low)
        pk=p.mean(0)
        mass=torch.where(at,pk,mass)
        cdf=(cdf+pk).clamp_max(1.)
        R+=(cdf-(obs<=k).double()).square()
        q+=(cdf[None,:]<taus)
        if k%32==0 and k>=max(120,y.max()+20) and float(cdf.min())>1-1e-8:break
    assert float(cdf.min())>1-1e-8
    return dict(p0=p0.cpu().numpy(),rps=R.cpu().numpy(),F_y_minus_1=low.cpu().numpy(),
        p_y=mass.cpu().numpy(),quantiles=dict(zip(pm.QUANTILE_LEVELS,q.cpu().numpy())),
        max_k_used=k,max_tail_prob=1-float(cdf.min()))

def scores(y,mu,alpha):
    if mu.ndim==2:
        c=mixture(y,mu,alpha)
        ll=logsumexp([nb2_loglik_elements(y,m,a) for m,a in zip(mu,alpha)],axis=0)-np.log(len(mu))
        var=(mu+(1+alpha)*mu**2).mean(0)-mu.mean(0)**2
        m=mu[0] if (mu==mu[0]).all() else mu.mean(0)
        a=np.full_like(m,np.nan)
    else:
        c=pm.discrete_cdf_sweep(y,mu,alpha)
        ll=nb2_loglik_elements(y,mu,alpha)
        m,a=mu,alpha
        var=m+a*m*m
    assert c['max_tail_prob']<1e-8
    pit=pm.compute_randomized_pit(c['F_y_minus_1'],c['p_y'],seed=42)['u']
    u=np.maximum(m,1e-6)
    d=dict(y=y,mu=m,alpha=a,variance=var,nll=-ll,rps=c['rps'],pit=pit,p0=c['p0'],
           is_zero=(y==0).astype(float),brier=(c['p0']-(y==0))**2,
           ae=abs(m-y),se=(m-y)**2,signed=m-y,dev=2*(xlogy(y,y/u)-y+u))
    for level,l,h in pm.INTERVAL_SPECS:
        lo,hi=c['quantiles'][l],c['quantiles'][h]
        d['lo'+level]=lo
        d['hi'+level]=hi
        d['width'+level]=hi-lo
        d['cov'+level]=((lo<=y)&(y<=hi)).astype(float)
        d['score'+level]=hi-lo+(np.maximum(lo-y,0)+np.maximum(y-hi,0))/l
    assert all(np.isfinite(v).all() for k,v in d.items() if k!='alpha')
    return d,dict(max_k=c['max_k_used'],tail_prob=c['max_tail_prob'])

def ranking(m):
    # 键为周、GEOID 升序。全市热点掩码先于按结果分组产生。
    rank=np.argsort(np.argsort(-m.reshape(-1,603),kind='stable'),axis=1).flatten()
    return {k:rank<((603*k+99)//100) for k in (5,10,20)}

def calibration(m,y):
    # 描述性 Poisson 校准回归，无反馈到预测模型
    X=np.column_stack([np.ones(len(m)),np.log(m)])
    b=np.array([0.,1.])
    for _ in range(30):
        l=np.exp(X@b)
        move=np.linalg.solve(X.T@(l[:,None]*X),X.T@(y-l))
        b+=move
        if np.max(abs(move))<1e-10:break
    return dict(intercept=b[0],slope=b[1],ratio=y.sum()/m.sum())

def summary(d,idx,ranks):
    def avg(k):return d[k][idx].mean()
    y=d['y'][idx]
    a=d['alpha'][idx]
    pit=np.sort(d['pit'][idx])
    n=len(pit)
    grid=np.arange(n)/n
    ks=max((pit-grid).max(),(grid+1/n-pit).max())
    out=dict(n=n,mean_y=y.mean(),mean_mu=avg('mu'),mean_nll=avg('nll'),discrete_rps=avg('rps'),
        mae=avg('ae'),rmse=np.sqrt(avg('se')),poisson_deviance=avg('dev'),bias=avg('signed'),
        actual_zero=avg('is_zero'),pred_zero=avg('p0'),zero_gap=avg('p0')-avg('is_zero'),
        brier=avg('brier'),pit_mean=pit.mean(),pit_var=pit.var(),pit_ks=ks,
        variance=avg('variance'),alpha_mean=a.mean(),alpha_max=a.max(),
        **dict(zip(['alpha_p10','alpha_p25','alpha_median','alpha_p75','alpha_p90'],np.quantile(a,[.1,.25,.5,.75,.9]))))
    for l,*_ in pm.INTERVAL_SPECS:
        for k in ['cov','width','score']:out[k+l]=avg(k+l)
    weeks=idx//603
    total=np.bincount(weeks,weights=y)
    valid=total>0
    for k,mask in ranks.items():
        hit=np.bincount(weeks,weights=y*mask[idx])
        rate=(hit[valid]/total[valid]).mean() if valid.any() else np.nan
        micro=hit.sum()/total.sum() if valid.any() else np.nan
        for label,v in [('hit',rate),('micro_hit',micro)]:
            out[label+str(k)]=v
            out[label.replace('hit','lift')+str(k)]=v*603/((603*k+99)//100)
    return out

