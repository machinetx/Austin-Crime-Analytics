"""按发生周签发先验。季度内保持参数不变，日历和强度是当时已知的输入。"""
from delay11 import *
from scipy.special import digamma
Q=W.to_period('Q')
snap=O/'snapshots'
snap.mkdir(exist_ok=True)
def eb(obs,p,mu,a):
    # 等价于后验 shape/rate，缩放避免 alpha 或 mu 接近零时除零
    scale=1+a*mu*p
    post=mu*(1+a*obs)/scale
    var=post*a*mu/scale
    miss=(1-p)*post
    return obs+miss,miss+(1-p)**2*var,miss,a/(1+a*obs)

def moment(y,m):
    # 基于当时 P1 的样本外残差。稀疏暴露向全局收缩
    return ((y-m)**2-y).sum(),(m*m).sum()

def dispersion(y,m,b):
    num,den=moment(y,m)
    a0=float(np.clip(num/max(den,1),.01,3)) if den>50 else .2
    a1=[]
    for i in range(5):
        num,den=moment(y[b==i],m[b==i])
        a1.append(np.clip((num+50*a0)/(den+50),.01,3))
    return a0,np.array(a1)

def design(m,intensity):
    return np.stack([np.ones_like(m),np.log(np.maximum(.01,m)),np.log(.05+intensity)],axis=-1)
def linear(y,m,intensity):
    X=design(m,intensity).reshape(-1,3)
    y=y.ravel();m=m.ravel()
    def obj(w):
        v=X@w
        a=np.logaddexp(0,v)+1e-5
        r=1/a
        da=(digamma(y+r)-digamma(r)-np.log1p(a*m))*r*r+(m-y)*r/(1+a*m)
        loss=-nb2_loglik_elements(y,m,a).mean()+.0001*(w@w)
        return loss,X.T@(da*expit(v))/len(y)+.0002*w
    res=minimize(obj,[-1.,0.,0.],jac=True,method='L-BFGS-B',options={'ftol':1e-10})
    assert res.success
    return res.x

def means(counts,t,wk):
    z=counts[max(0,t-104):t].sum(0).astype(float)
    city=z.sum(0)+1
    weights=z+25*city/city.sum()
    weights/=weights.sum((1,2),keepdims=True)
    citymu=z.sum()/max(1,min(t,104)*G) if t else 1.
    p0=(z.sum((1,2))+4*citymu)/(min(t,104)+4)
    city_series=counts[max(0,t-260):t].sum((1,2,3))
    months=W[max(0,t-260):t].month
    level=city_series.mean() if t else 1.
    factor=np.array([(city_series[months==mo].sum()+10*level)/(level*((months==mo).sum()+10)) for mo in range(1,13)])
    return p0,p0*factor[W[wk].month-1,None],weights,factor

def prepare(H,e,intensity):
    counts=tensor(mature(e,H),True)
    y=counts.sum((2,3))
    mu=np.ones((N,G))
    bins=groups(intensity)
    audit=[];data=[]
    for q in Q.unique():
        wk=np.flatnonzero(Q==q)
        t=wk[0]
        end=historical(H,t)
        full=wk[-1]>=val-52
        cdf=delay_fit(e,H,t,full,export=(H==180 and str(q)=='2019Q4'))
        p0,p1,weights,factor=means(counts,end,wk)
        mu[wk]=p1
        hist=slice(max(0,end-104),end)
        a0,a1=dispersion(y[hist],mu[hist],bins[hist])
        coef=linear(y[hist],mu[hist],intensity[hist]) if full else np.zeros(3)
        a2=np.logaddexp(0,design(p1,intensity[wk])@coef)+1e-5 if full else None
        np.savez_compressed(snap/f'{H}_{q}.npz',**cdf,weights=weights,p0=p0,p1=p1,a0=a0,a1=a1,coef=coef,
                           factor=factor,wk=wk,bins=bins[wk],fit=t,end=end)
        audit.append(dict(H=H,quarter=str(q),as_of=W[t],last_report_allowed=W[t]-pd.Timedelta(days=1),
            effective_end=W[wk[-1]],mature_end=W[end-1] if end else None,
            latest_usable=W[end-1]+pd.Timedelta(days=H+7) if end else None,
            n_mature=end,prior_weeks=min(104,end),delay_weeks=min(156,end),A0=a0,
            **{f'A1_{i}':v for i,v in enumerate(a1)},A2=str(coef) if full else None,methods=','.join(cdf)))
        if full:
            data.append(pd.DataFrame(dict(H=H,week_start=W[wk].repeat(G),geoid=np.tile(ids,len(wk)),fit=W[t],
                P0=np.tile(p0,len(wk)),P1=p1.ravel(),A0=a0,A1=a1[bins[wk]].ravel(),A2=a2.ravel())))
        if str(q).endswith('Q4'):print(H,q,time.ctime(),flush=True)
    return audit,pd.concat(data)

def get_params(H):
    z={}
    for q in Q.unique():
        with np.load(snap/f'{H}_{q}.npz') as f:z[str(q)]={k:f[k] for k in f.files}
    return z

def observed(e,H):
    # 只累加按期可见事件；独立保留参照目标，不得用真实周构成估计 p
    x=mature(e,H)
    curr=np.zeros((N,G,4),np.int16)
    delay=(x.age//7+1).to_numpy()
    for lag in range(1,53):
        r=x[delay==lag]
        np.add.at(curr,(r.w,r.g,r.j),1)
        yield lag,curr

def cache():
    e=events()
    intensity=np.load(O/'intensity.npy')
    aud=[];data=[]
    for H in [180,365]:
        rows,z=prepare(H,e,intensity)
        aud.extend(rows);data.append(z)
    save(aud,'prior_parameters')
    df=pd.concat(data,ignore_index=True)
    # 10A 和 9 样本外均值，10B E3 取预定单种子，避免混合分布当成单一 NB
    key=['week_start','geoid']
    f=pd.read_parquet(R/'phase10a/results/xgb_historical_oof.parquet')
    assert (f.last_train_usable_local<=f.fit_origin_local).all()
    p=pd.read_parquet(R/'phase9/validation_predictions.parquet',filters=[('model','=','xgb_s1_m1')])
    u=pd.concat([f[key+['mu_oof','fit_origin_local']].rename(columns={'mu_oof':'P2','fit_origin_local':'P2_fit'}),
        p[key+['predicted_count','training_cutoff']].rename(columns={'predicted_count':'P2','training_cutoff':'P2_fit'})]).drop_duplicates(key,keep='last')
    d=pd.read_parquet(R/'phase10b/validation_predictions.parquet',filters=[('model','=','E3'),('seed','=',42)],columns=key+['alpha','mu'])
    df=df.merge(u.assign(H=180),how='left',on=key+['H'],validate='1:1').merge(d.assign(H=180),how='left',on=key+['H'],validate='1:1')
    np.testing.assert_array_equal(df.P2[df.alpha.notna()],df.mu.dropna())
    a=df.dropna(subset='P2')
    assert (a.P2_fit<=a.week_start.dt.tz_localize(spec.TZ)).all()
    df.to_parquet(O/'prior_rows.parquet',index=False)

if __name__=='__main__':cache()

