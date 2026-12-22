"""附加工作假设：各发生周条件独立。用概率母函数递推卷积，不用单一 NB 替代。"""
from priors import *
def convolve(m,a,target):
    # G'(s)=G(s) sum_{j>=1} b_j s^(j-1)，b_j=sum_i r_i q_i^j
    n=len(target)
    q=m*a/(1+m*a)
    b=m/(1+m*a)
    p=np.exp((-np.log1p(m*a)/a).sum(1))
    y=target.astype(int)
    actual=np.zeros(n);rps=np.zeros(n)
    c=np.zeros(n)
    levels=np.array(pm.QUANTILE_LEVELS)
    quant=np.full((n,len(levels)),-1,int)
    ix=np.arange(n)
    bseq=[];pseq=[]
    for k in range(1000):
        c+=p
        rps[ix]+=(c-(y<=k))**2
        actual[ix[y==k]]=p[y==k]
        z=quant[ix]
        quant[ix]=np.where((z<0)&(c[:,None]>=levels),k,z)
        keep=(c<1-1e-10)|(y>k)
        if not keep.any():break
        bseq.append(b.sum(1));pseq.append(p)
        b*=q
        if keep.mean()<.75:
            ix=ix[keep];c=c[keep];y=y[keep];b=b[keep];q=q[keep]
            bseq=[v[keep] for v in bseq];pseq=[v[keep] for v in pseq]
        p=sum(u*v for u,v in zip(bseq,reversed(pseq)))/(k+1)
    assert actual.min()>0 and quant.min()>=0 and c.min()>=1-1e-10
    return -np.log(actual),rps,dict(zip(levels,quant.T))

def main():
    u=pd.read_parquet(O/'nowcasting_predictions.parquet',columns=['H','field','truth','N0','N2','N3','N4','week_start','geoid'])
    prior=pd.read_parquet(O/'prior_rows.parquet')
    e=events()
    rows=[];traces=[]
    for H in [180,365]:
        # 只读取发生期覆盖验证窗口所需的快照
        s=get_params(H)
        P=np.empty((209,G,52))
        for z in s.values():
            mask=z['wk']>=val-52
            if not mask.any():continue
            w=z['wk'][mask]-val+52
            p=effective(z['D1'],np.repeat(np.arange(5),G),np.tile(z['weights'],(5,1,1)),range(1,53)).sum(2)
            P[w]=p.reshape(5,G,52)[z['bins'][mask],np.arange(G)].clip(0,1)
        base=prior[(prior.H==H)&(prior.week_start>=W[val-52])].sort_values(['week_start','geoid'])
        x=np.empty((94671,52));p=np.empty_like(x);m=np.empty_like(x)
        A={k:np.empty_like(x) for k in ['N2','N3','N4']}
        for l,c in observed(e,H):
            jj=slice(52-l,209-l)
            x[:,l-1]=c[val-l:N-l].sum(2).ravel()
            p[:,l-1]=P[jj,:,l-1].ravel()
            m[:,l-1]=base.P1.values.reshape(209,G)[jj].ravel()
            for k,col in zip(A,['A0','A1','A2']):A[k][:,l-1]=base[col].values.reshape(209,G)[jj].ravel()
        for l in [4,13,52]:
            g=u[(u.H==H)&(u.field==f'rolling{l}')].copy()
            count=x[:,:l].sum(1)
            target=np.rint(g.truth.to_numpy()*l-count).astype(int)
            for k,a in A.items():
                pred,var,miss,ap=eb(x[:,:l],p[:,:l],m[:,:l],a[:,:l])
                np.testing.assert_allclose(pred.mean(1),g[k],atol=1e-12)
                nll,rps,q=convolve(miss,ap,target)
                g[k+'_nll']=nll;g[k+'_rps']=rps/l;g[k+'_var']=var.sum(1)/l**2
                row=dict(H=H,field=f'rolling{l}',method=k,n=len(g),nll=nll.mean(),rps=(rps/l).mean())
                for level,b,t in pm.INTERVAL_SPECS:
                    g[k+'_lo'+level]=(count+q[b])/l;g[k+'_hi'+level]=(count+q[t])/l
                    row['coverage'+level]=((q[b]<=target)&(target<=q[t])).mean()
                    row['width'+level]=((q[t]-q[b])/l).mean()
                rows.append(row)
                print(time.ctime(),H,l,k,flush=True)
            traces.append(g)
    save(rows,'rolling_posterior')
    pd.concat(traces).to_parquet(O/'rolling_posterior.parquet',compression='zstd',index=False)
if __name__=='__main__':main()

