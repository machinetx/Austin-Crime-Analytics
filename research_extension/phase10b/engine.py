"""训练核心。内部选轮与全成熟集重拟合分开，外层推断接口不接收标签。"""
import copy,time
from panel import CFG,EarlyStopper,scale_float64_centered,np,pd,solve_alpha_profile
from nb import torch,Heads,Disp,nb2
from scipy.optimize import minimize
T=torch.Tensor
dev='cuda'

def dataset(a,b,cols,fixed=False):
    raw=torch.as_tensor(np.vstack([u[cols].to_numpy('float32') for u in (a,b)]),device=dev)
    if fixed:
        # 仅对已知非负的历史统计量与均值做 log1p，保留有符号对比量
        idx=[j for j,k in enumerate(cols) if k.startswith('total_') or k=='mu']
        raw[:,idx]=raw[:,idx].log1p()
    n=len(a)
    center,scale=scale_float64_centered(raw,n)
    x=((raw.double()-center)/scale).float().contiguous()
    k='mu' if fixed else 'geo'
    g=torch.as_tensor(np.r_[a[k].values,b[k].values],device=dev)
    y=torch.as_tensor(a.target.to_numpy(float),device=dev)
    assert torch.isfinite(x).all()
    return (x,g,y),dict(cols=cols,mean=center.cpu(),scale=scale.cpu(),rows=n,
                        last=str(a.week_start.max()),latest=str(a.usable_from_local.max()),fixed=fixed)

def criterion(y,m,a,pois=False,precision=torch.float64):
    if pois:
        z=m.double()
        return (z-y*z.log()+torch.lgamma(y+1)).mean()
    return nb2(y,m,a,precision=precision)

def fit(data,key,seed,epochs,lr,valid=None,start=None,precision=torch.float64,graph=True):
    torch.cuda.synchronize()
    t=time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    x,g,y=data
    n=len(y)
    fixed=key.startswith('E')
    torch.manual_seed(seed)
    net=(Disp(x.shape[1]) if fixed else Heads(x.shape[1],key)).to(dev)
    if start is not None:net.load_state_dict(start)
    if key=='J':net.freeze()
    params=[p for p in net.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=lr,weight_decay=CFG['weight_decay'],fused=True,capturable=True)
    stop=EarlyStopper(CFG['patience'],CFG['min_delta'])
    trace=[]
    def step(ix):
        opt.zero_grad(set_to_none=True)
        m,a=net(x[ix],g[ix])
        loss=criterion(y[ix],m,a,key=='F',precision)
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(params,CFG['clip'])
        opt.step()
        return torch.stack((loss.detach()*len(ix),norm.detach(),a.detach().double().sum()))
    # 捕获固定形状批，剩余样本仍全部参与，重放时显式更新行号。
    batch=CFG['batch']
    buf=torch.empty(batch,dtype=torch.long,device=dev)
    cg=None
    for ep in range(1,epochs+1):
        net.train(key!='J')
        total=torch.zeros(3,dtype=torch.float64,device=dev)
        batches=torch.randperm(n,device=dev).split(batch)
        for j,ix in enumerate(batches):
            if graph and j==3 and ep==1 and len(ix)==batch:
                cg=torch.cuda.CUDAGraph()
                buf.copy_(ix)
                torch.cuda.synchronize()
                cg.capture_begin()
                out=step(buf)
                cg.capture_end()
            if cg is None or len(ix)<batch:total+=step(ix)
            else:
                buf.copy_(ix)
                cg.replay()
                total+=out
        net.eval()
        tr,gn,avg=total.tolist()
        assert np.isfinite([tr,gn,avg]).all(),(key,seed,ep)
        row=dict(epoch=ep,train_nll=tr/n,gradient_norm=gn/len(batches),train_alpha=avg/n)
        if valid is not None:
            with torch.no_grad():
                m,a=net(x[n:],g[n:])
                v=criterion(valid,m,a,key=='F',precision).item()
            row.update(internal_nll=v)
            if stop.step(ep,v)[0]:best=copy.deepcopy(net.state_dict())
        trace.append(row)
        if stop.stopped:break
    if valid is not None:net.load_state_dict(best)
    with torch.no_grad():
        m,a=net(x[n:],g[n:])
        pred=np.column_stack((m.cpu().numpy(),a.cpu().numpy())).astype(float)
    assert np.isfinite(pred).all() and pred[:,0].min()>0 and (key=='F' or pred[:,1].min()>0)
    meta=dict(best_epoch=stop.best_epoch or ep,stopping_epoch=ep,nonfinite=0,
              internal_nll=stop.best if valid is not None else None,
              train_nll=trace[(stop.best_epoch or ep)-1]['train_nll'],
              gradient_norm=trace[-1]['gradient_norm'],seconds=time.perf_counter()-t,
              gpu_mib=torch.cuda.max_memory_allocated()/2**20)
    return {k:v.cpu() for k,v in net.state_dict().items()},pred,meta,trace

def linear(data):
    x,m,y=[v.cpu().double() for v in data]
    n=len(y)
    model=Disp(x.shape[1],True).double()
    def obj(w):
        model.zero_grad()
        torch.nn.utils.vector_to_parameters(torch.tensor(w),model.parameters())
        _,a=model(x[:n],m[:n])
        loss=nb2(y,m[:n],a)+CFG['linear_ridge']*.5*model.net[0].weight.square().sum()
        loss.backward()
        return loss.item(),torch.cat([p.grad.flatten() for p in model.parameters()]).numpy()
    t=time.perf_counter()
    res=minimize(obj,np.r_[np.zeros(x.shape[1]),-1.5],method='L-BFGS-B',jac=True,
                 options={'ftol':1e-12,'gtol':1e-8,'maxiter':300})
    assert res.success,res.message
    obj(res.x)
    with torch.no_grad():
        _,a=model(x,m)
        tr=nb2(y,m[:n],a[:n]).item()
    info=dict(seconds=time.perf_counter()-t,train_nll=tr,gradient_norm=float(np.linalg.norm(res.jac)),
              iterations=int(res.nit),nonfinite=0)
    return model.state_dict(),np.column_stack([m[n:],a[n:]]),info,[]

def grouped(c,b):
    t=time.perf_counter()
    alphas=[]
    for i in range(5):
        u=c[c.bin==i]
        est=solve_alpha_profile(u.target.values,u.mu.values) if len(u)>=CFG['group_min_n'] else None
        alphas.append(float(est['alpha'] if est and est['converged'] else b.global_alpha.iloc[0]))
    return dict(alphas=alphas),np.column_stack([b.mu,np.take(alphas,b.bin)]),dict(
        seconds=time.perf_counter()-t,nonfinite=0),[]

