"""频数加权 Poisson 极大似然。所有接口返回同名字段，批量接口返回记录列表。"""
import time,numpy as np,torch
from scipy.special import gammaln
def terms(X,y,a,b):
    eta=X@b
    if not np.isfinite(eta).all() or np.max(abs(eta))>700:raise FloatingPointError('eta_range')
    mu=np.exp(eta)
    ll=a@(y*eta-mu-gammaln(y+1))
    return ll,X.T@(a*(y-mu)),X.T@((a*mu)[:,None]*X)
def working(X,y,a,b):
    # z 为工作响应，按行乘工作权重，禁止构造对角阵
    eta=X@b;mu=np.exp(eta);w=a*mu
    H=X.T@(w[:,None]*X)
    if np.linalg.cond(H)>1e8:
        # 病态设计直接解加权增量最小二乘，不形成逆矩阵，不加惩罚
        root=np.sqrt(w)
        return b+np.linalg.lstsq(root[:,None]*X,root*((y-mu)/mu),rcond=None)[0]
    return np.linalg.solve(H,X.T@(w*(eta+(y-mu)/mu)))
def result(b,ll,g,k,reason,cond,bt,sec):
    return dict(beta=np.array(b),ll=float(ll),gradient=float(g),iterations=int(k),converged=reason=='ok',reason=reason,condition=float(cond),backtracks=int(bt),seconds=sec)
def check(X,y,a):
    if not all(np.isfinite(t).all() for t in (X,y,a)) or min(y)<0 or min(a)<0 or max(a)<=0:return 'invalid'
    if not np.any(y*a):return 'all_zero'
    if np.linalg.matrix_rank(X[a>0])<X.shape[1]:return 'rank_deficient'
    # 正响应行张成全空间时不存在分离方向。否则检查零行是否可沿零空间下降
    pos=X[(y*a)>0]
    if np.linalg.matrix_rank(pos)<X.shape[1]:
        from scipy.optimize import linprog
        z=X[(y==0)&(a>0)]
        res=linprog(z.sum(0),A_ub=z,b_ub=np.zeros(len(z)),A_eq=pos,b_eq=np.zeros(len(pos)),bounds=(-1,1))
        if not res.success:return 'separation_check_failed'
        if res.fun < -1e-9:return 'no_finite_mle'
def solve(X,y,a=None,method='newton',limit=60):
    t=time.perf_counter()
    X,y=np.asarray(X,float),np.asarray(y,float)
    a=np.ones_like(y) if a is None else np.asarray(a,float)
    b=np.zeros(X.shape[1]);ll=g=c=np.nan;bt=k=0
    reason=check(X,y,a)
    try:
        if not reason:
            if np.all(X[:,0]==1):b[0]=np.log((a@y)/a.sum())
            if method=='reference':
                import statsmodels.api as sm
                fit=sm.GLM(y,X,family=sm.families.Poisson(),freq_weights=a).fit(start_params=b,maxiter=limit,tol=1e-11)
                b=fit.params;k=fit.fit_history['iteration'];reason='ok' if fit.converged else 'limit'
            else:
                for k in range(1,limit+1):
                    ll,g,H=terms(X,y,a,b)
                    delta=working(X,y,a,b)-b if method=='irls' else np.linalg.solve(H,g)
                    # 用 expm1 计算似然增量，避免接近最优点时两个大数相减
                    mu=np.exp(X@b);step=X@delta;score=g@delta
                    for j in range(40):
                        h=2.**-j;v=h*step
                        if np.max(abs(X@b+v))<=700 and np.max(abs(v))<700:
                            gain=a@(y*v-mu*np.expm1(v))
                            if gain>=1e-4*h*score-1e-12:break
                    else:reason='line_search';break
                    bt+=j;b+=h*delta
                    if max(abs(g))<=1e-9*max(1,a@y) and max(abs(h*delta))<=1e-9*(1+max(abs(b))) and abs(gain)<=1e-10*(1+abs(ll)):
                        reason='ok';break
            ll,G,H=terms(X,y,a,b);g=max(abs(G));c=np.linalg.cond(H)
            if not np.isfinite([ll,g,c]).all():reason='nonfinite'
    except (np.linalg.LinAlgError,FloatingPointError,ValueError) as e:reason=str(e);g=np.nan
    return result(b,ll,g,k,reason or 'limit',c,bt,time.perf_counter()-t)
def sync(d):
    if str(d).startswith('cuda'):torch.cuda.synchronize()
def batch(X,y,A,limit=60):
    # X、y 由所有样本共享，A 每行是一个 Bootstrap 的频数向量
    device=X.device;sync(device);t=time.perf_counter()
    X,y,A=X.double(),y.double(),A.double()
    B,n=A.shape;p=X.shape[1]
    def zeros(*s):return X.new_zeros(s)
    b=zeros(B,p);it=zeros(B);bt=zeros(B);cond=zeros(B);gn=zeros(B);ll=zeros(B)
    status=torch.zeros(B,dtype=torch.long,device=device)
    if not torch.isfinite(X).all() or not torch.isfinite(y).all() or (y<0).any():
        return [result(v,np.nan,np.nan,0,'invalid',np.nan,0,0) for v in b.cpu()]
    sy=A@y;mass=A.sum(1)
    status[(sy==0)]=2
    status[(A<0).any(1)|~torch.isfinite(A).all(1)|(mass<=0)]=3
    if (X[:,0]==1).all():b[:,0]=torch.where(status==0,(sy/mass).log(),0.)
    # 每行预先计算 x_i x_i^T，避免 B×N×p×p 张量
    outer=(X[:,:,None]*X[:,None,:]).reshape(n,-1)
    constant=A@torch.lgamma(y+1)
    gram=(A@outer).view(B,p,p)
    status[(status==0)&(torch.linalg.matrix_rank(gram,hermitian=True)<p)]=4
    pos=((A*(y>0))@outer).view(B,p,p)
    for j in torch.where((status==0)&(torch.linalg.matrix_rank(pos,hermitian=True)<p))[0].tolist():
        if check(X.cpu().numpy(),y.cpu().numpy(),A[j].cpu().numpy()):status[j]=5
    for k in range(limit+1):
        # 已结束的拟合退出当前批次
        i=torch.where(status==0)[0]
        if not len(i):break
        a=A[i];v=b[i];eta=v@X.T
        safe=(eta.abs()<=700).all(1)
        status[i[~safe]]=6
        mu=eta.exp()
        score=(a*(y-mu))@X
        H=((a*mu)@outer).view(-1,p,p)
        gn[i]=score.abs().amax(1)
        ll[i]=(a*(eta*y-mu)).sum(1)-constant[i]
        delta,info=torch.linalg.solve_ex(H,score.unsqueeze(-1))
        delta=delta.squeeze(-1)
        ok=safe&(info==0)&torch.isfinite(delta).all(1)&torch.isfinite(ll[i])
        status[i[safe&~ok]]=7
        ev=torch.linalg.eigvalsh(torch.nan_to_num(H))
        cond[i]=ev[:,-1]/ev[:,0]
        # Newton 减量估计剩余似然变化
        dec=(delta*score).sum(1)
        done=ok&(gn[i]<=1e-9*sy[i].clamp_min(1))&(delta.abs().amax(1)<=1e-9*(1+v.abs().amax(1)))&(dec.abs()<=1e-10*(1+ll[i].abs()))
        status[i[done]]=1
        if k==limit:break
        pending=ok&~done
        if not pending.any():continue
        step=delta@X.T
        for j in range(40):
            h=2.**-j;d=h*step
            gain=(a*(y*d-mu*d.expm1())).sum(1)
            accept=pending&torch.isfinite(gain)&((eta+d).abs()<=700).all(1)&(gain>=1e-4*h*dec-1e-12)
            ix=i[accept];b[ix]+=h*delta[accept];it[ix]+=1;bt[ix]+=j
            pending=pending&~accept
            if not pending.any():break
        status[i[pending]]=8
    names=['limit','ok','all_zero','invalid','rank_deficient','no_finite_mle','eta_range','singular_or_nonfinite','line_search']
    values=torch.column_stack([b,ll,gn,it,status,cond,bt]).cpu().numpy()
    sec=(time.perf_counter()-t)/B
    return [result(r[:p],r[p],r[p+1],r[p+2],names[int(r[p+3])],r[p+4],r[p+5],sec) for r in values]
