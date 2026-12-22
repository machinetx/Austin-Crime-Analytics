"""NB2 似然与双头网络。输入 y 为非负整数，mu>0，alpha>=0。"""
import torch
from torch import nn
from torch.nn import functional as F

def positive(raw):
    return F.softplus(raw)+1e-6

def _scaled_log(a,x):
    # log(1+ax) 和 log(1+ax)/a。小乘积展开保留 a=0 的右导数。
    big=(a>1e150)|(x>1e150)
    u=torch.where(big,0.,a)*x
    log=torch.where(big,torch.logaddexp(torch.zeros_like(u),a.clamp_min(1e-307).log()+x.clamp_min(1e-307).log()),torch.log1p(u))
    small=(u<1e-4)&~big
    t=torch.where(small,u,0.)
    return log,torch.where(small,x*(1+t*(-.5+t*(1/3+t*(-.25+t*.2)))),log/torch.where(small,1.,a))

def _correction(t):
    # Stirling 修正项，t=1/r <= 1/32
    s=t*t
    return t*(1/12+s*(-1/360+s*(1/1260-s/1680)))

def nb2(y,mu,alpha,weight=None,reduction='mean',precision=torch.float64):
    y=y.to(precision)
    m=mu.to(precision)
    a=torch.as_tensor(alpha,device=m.device,dtype=precision)
    # 消去 lgamma(r+y)-lgamma(r) 中共同的大数以及 y log(r)
    b=a.clamp(max=1/32)
    ly,sy=_scaled_log(b,y)
    expansion=sy-y+(y-.5)*ly+_correction(b/(1+b*y))-_correction(b)
    r=1/a.clamp_min(1/32)
    direct=torch.lgamma(y+r)-torch.lgamma(r)-y*r.log()
    prod=torch.where(a<1/32,expansion,direct)
    lm,sm=_scaled_log(a,m)
    val=torch.lgamma(y+1)-prod+y*(lm-m.log())+sm
    if weight is not None:
        w=torch.as_tensor(weight,dtype=precision,device=m.device).expand_as(val)
        val=val*w
    if reduction=='none':return val
    if reduction=='sum':return val.sum()
    if reduction=='mean':return val.mean() if weight is None else val.sum()/w.sum()
    raise ValueError(reduction)

class Heads(nn.Module):
    def __init__(self,width,kind):
        super().__init__()
        self.kind=kind
        self.embedding=nn.Embedding(603,8)
        self.encoder=nn.Sequential(nn.Linear(width+8,64),nn.BatchNorm1d(64),nn.SiLU(),nn.Dropout(.1),
                                   nn.Linear(64,32),nn.BatchNorm1d(32),nn.SiLU(),nn.Dropout(.1))
        self.mean=nn.Linear(32,1)
        self.disp=nn.Linear(32,1)
        nn.init.zeros_(self.disp.weight)
        nn.init.constant_(self.disp.bias,-1.5)
        self.raw=nn.Parameter(torch.tensor(-1.5))
    def freeze(self):
        # 编码器和批归一化运行统计量同时冻结
        self.eval().requires_grad_(False)
        self.disp.requires_grad_(True)
    def forward(self,x,g):
        h=self.encoder(torch.cat([x,self.embedding(g)],1))
        mu=positive(self.mean(h).flatten())
        if self.kind=='F':return mu,torch.zeros_like(mu)
        if self.kind=='G':return mu,positive(self.raw).expand_as(mu)
        return mu,positive(self.disp(h).flatten())

class Disp(nn.Module):
    def __init__(self,width,linear=False):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(width,1)) if linear else nn.Sequential(
            nn.Linear(width,16),nn.SiLU(),nn.Linear(16,1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.constant_(self.net[-1].bias,-1.5)
    def forward(self,x,m):
        return m,positive(self.net(x).flatten())

