"""独立合成验证。批次冲击下每十个样本共享报告概率，误差按独立批次计算。"""
from priors import *
from itertools import product
def mc(x):
    block=np.asarray(x,dtype=float).reshape(-1,10).mean(1)
    return block.std(ddof=1)/np.sqrt(len(block))
def gen(rng,m,a,p,n,scenario):
    lam=rng.gamma(1/a,m*a,n) if a else np.full(n,m)
    if scenario=='heterogeneous':
        # 两类独立泊松流共享强度；两类报告概率不同，按先验构成加权后等于 p
        d=min(p,1-p)
        y1=rng.poisson(.7*lam);y2=rng.poisson(.3*lam)
        return y1+y2,rng.binomial(y1,p+.3*d)+rng.binomial(y2,p-.7*d)
    if scenario=='batch' and p<1:
        p=np.repeat(rng.beta(p*5,(1-p)*5,n//10),10)
    y=rng.poisson(lam)
    return y,rng.binomial(y,p)

def score(o,y,p,m,a):
    # 相同观测的概率分布完全相同，按(已报,未报)压缩后精确评分
    keys,ix=np.unique(o*10000+y-o,return_inverse=True)
    x=keys//10000;z=keys%10000
    assert (y-o).max()<10000
    est,v,miss,ap=eb(x,p,m,a)
    if p==1:
        assert (y==o).all()
        return dict(coverage=np.ones(len(y)),width=np.zeros(len(y)),nll=np.zeros(len(y)),rps=np.zeros(len(y)))
    c=pm.discrete_cdf_sweep(z,miss,ap,use_cuda=False,min_k_floor=40)
    lo=c['quantiles'][.05];hi=c['quantiles'][.95]
    return dict(coverage=((z>=lo)&(z<=hi))[ix],width=(hi-lo)[ix],
                nll=-nb2_loglik_elements(z,miss,ap)[ix],rps=c['rps'][ix])

def main():
    rng=np.random.default_rng(42)
    n=30000
    rows=[];mom=[]
    for m,a,p in product([.2,1,4,10],[0,.1,.5,1.],[.2,.5,.8,.95,1.]):
        yy,oo=gen(rng,m,a,p,n,'base')
        for label in ['correct','low','high','alpha_error','p_error','heterogeneous','batch']:
            y,o=gen(rng,m,a,p,n,label) if label in ('heterogeneous','batch') else (yy,oo)
            prior=m*dict(low=.5,high=1.5).get(label,1)
            aa=(.8 if a<.5 else .1) if label=='alpha_error' else a
            pp=.8*p if label=='p_error' and p<1 else p
            pred,v,miss,ap=eb(o,pp,prior,aa)
            key=dict(mu=m,alpha=a,p=p,scenario=label,mu0=prior,alpha0=aa,p_fit=pp,n=n)
            for method,x in [('raw',o),('direct',o/pp),('EB',pred)]:
                err=x-y
                mse=err.astype(float)**2
                rmse=np.sqrt(mse.mean())
                r=dict(**key,method=method,bias=err.mean(),mae=abs(err).mean(),rmse=rmse,variance=x.var(),
                    mc_bias=mc(err),mc_mae=mc(abs(err)),mc_rmse=mc(mse)/(2*rmse) if rmse else 0,mc_var=mc((x-x.mean())**2))
                if method=='EB':
                    for k,z in score(o,y,pp,prior,aa).items():r[k]=z.mean();r['mc_'+k]=mc(z)
                rows.append(r)
            if label=='correct':
                for name,sample,target in [('obs_mean',o,p*m),('obs_var',(o-p*m)**2,p*m+a*(p*m)**2),
                    ('direct_var',(o/p-m)**2,m/p+a*m*m),('posterior_mse_minus_var',(pred-y)**2-v,0),
                    ('posterior_mean_error',pred-y,0)]:
                    mom.append(dict(**key,check=name,value=sample.mean(),target=target,mcse=mc(sample)))
    save(rows,'simulation_results')
    save(mom,'simulation_moments')
    print(pd.DataFrame(rows).query('p<1').groupby(['scenario','method'])[['bias','rmse','coverage','nll']].mean())
if __name__=='__main__':main()

