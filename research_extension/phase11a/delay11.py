"""周日+H 标签。事件日延迟网格 d=0,...,H+6-u，u=周一0至周日6。"""
from base11 import *

def empirical(e,H):
    # 第一级案由×星期向总体收缩；第二级再按事前强度部分池化
    shape=(5,4,7,H+7)
    z=np.bincount(np.ravel_multi_index((e.bin,e.j,e.dow,e.delay),shape),minlength=np.prod(shape)).reshape(shape)
    c=z.cumsum(-1)
    g=c.sum((0,1,2))
    if g[-1]==0:return np.ones(shape),np.ones(shape)
    # D0 用成熟事件经验 D，按给定星期的终点截断并归一
    end=H+6-np.arange(7)
    global_c=np.minimum(g[None,:]/np.maximum(g[end,None],1),1.)
    global_c[np.arange(7)[:,None]+np.arange(H+7)>=H+6]=1
    pooled=(c.sum(0)+30*global_c)/(c.sum(0)[...,-1:]+30)
    d1=(c+100*pooled)/(c[...,-1:]+100)
    return np.broadcast_to(global_c,shape),d1

def links(c,ages):
    # 每一列均使用已完整观察到下一发展日的同一行集合
    eligible=ages[:,None]>=np.arange(1,c.shape[1])
    num=(c[:,1:]*eligible).sum(0)
    den=(c[:,:-1]*eligible).sum(0)
    f=np.divide(num,den,out=np.ones(len(num)),where=den>0)
    return num,den,eligible.sum(0),f

def ladder(e,H,t,d0,export):
    p=d0.copy()
    tri=[];factors=[]
    begin=max(0,t-156-ready(H))
    for j in range(4):
        for u in range(7):
            L=H+6-u
            a=e[(e.j==j)&(e.dow==u)&(e.w>=begin)]
            counts=np.zeros((t-begin,L+1),int)
            np.add.at(counts,(a.w-begin,a.delay),1)
            c=counts.cumsum(1)
            ages=(t-np.arange(begin,t))*7-1-u
            num,den,n,raw=links(c,ages)
            good=(den>=30)&(n>=12)&(raw<=3)
            prior=d0[0,j,u,:L+1]
            f=np.where(good,raw,prior[1:]/np.maximum(prior[:-1],1e-10))
            p[:,j,u,:L]=np.exp(-np.cumsum(np.log(f[::-1]))[::-1])
            if export:
                factors.append(pd.DataFrame(dict(type=T[j],weekday=u,d=np.arange(L),numerator=num,denominator=den,n_cohorts=n,raw=raw,used=f,fallback=~good)))
                # 仅存可见的累计格，空格表示未达到发展日，不是零
                z=np.where(ages[:,None]>=np.arange(L+1),c,np.nan)
                tri.append(pd.DataFrame(z).assign(type=T[j],weekday=u,week=W[begin:t],exposure=ages))
    if export:
        save(pd.concat(tri),'development_triangle')
        save(pd.concat(factors),'chain_ladder_factors')
    return p

def risk(z):return z[...,::-1].cumsum(-1)[...,::-1]
def hazard_cdf(h):return 1-np.cumprod(1-h,axis=-1)
def hazard(e,H,export):
    shape=(5,4,7,H+7)
    z=np.bincount(np.ravel_multi_index((e.bin,e.j,e.dow,e.delay),shape),minlength=np.prod(shape)).reshape(shape)
    at=risk(z)
    b,j,u,d=np.indices(shape)
    end=d+u==H+6
    mask=(at>0)&(d+u<H+6)
    # 加性 logit，前两周逐日截距，之后分段；案由与最早两天交互
    band=np.digitize(d,list(range(1,15))+[21,30,45,60,90,120,150,180,240,300])
    terms=[band,j,u,b,j*3+np.minimum(d,2)]
    ids=[];size=0
    for col in terms:
        ids.append(col[mask]+size)
        size+=int(col.max())+1
    y=z[mask]
    n=at[mask]
    def obj(co):
        v=sum(co[idx] for idx in ids)
        r=n*expit(v)-y
        return (np.logaddexp(0,v)@n-y@v+.5*(co@co),sum(np.bincount(idx,weights=r,minlength=size) for idx in ids)+co)
    res=minimize(obj,np.zeros(size),method='L-BFGS-B',jac=True,options={'maxiter':500,'ftol':1e-11})
    assert res.success
    offset=0
    eta=np.zeros(shape)
    for col in terms:
        eta+=res.x[offset+col]
        offset+=int(col.max())+1
    h=expit(eta)
    h[end]=1
    h[d+u>H+6]=0
    c=hazard_cdf(h)
    if export:
        m=d+u<=H+6
        save(dict(bin=b[m],type=np.array(T)[j[m]],weekday=u[m],day=d[m],events=z[m],risk=at[m],hazard=h[m],cdf=c[m]),'hazard_estimates')
    return c

def delay_fit(e,H,t,full=False,export=False):
    # 数据入口先截断报告日，不将未知未报事件视为删失样本
    t=int(t)  # npz 中的零维快照索引还原为 Python 整数
    end=historical(H,t)
    a=visible(e,W[t])
    a=a[(a.age<=H+6)&(a.w>=max(0,end-156))]
    mat=a[a.w<end]
    d0,d1=empirical(mat,H)
    out={'D1':d1}
    if full:out.update(D0=d0,D2=ladder(a,H,t,d0,export),D3=hazard(mat,H,export))
    for d in out.values():
        assert d.min()>0 and d.max()<=1+1e-12 and np.diff(d,axis=-1).min()>=-1e-12
        np.testing.assert_allclose(d[..., -1],1)
    return out

def effective(cdf,bins,weights,lags):
    # 输入事前发生日与案由权重，禁止接收目标周真实构成
    days=np.arange(7)
    age=np.minimum(np.array(lags)[:,None]*7-1-days,cdf.shape[3]-1)
    mat=np.stack([cdf[:,:,days,row] for row in age],axis=1)
    out=np.empty((len(bins),len(lags),4))
    for k in range(5):
        mask=bins==k
        out[mask]=np.einsum('iju,lju->ilj',weights[mask],mat[k])
    return out



