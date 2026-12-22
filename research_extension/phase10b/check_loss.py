"""与独立分布、差分和解析梯度进行双精度逐点校验。"""
from panel import O,np,pd
from nb import torch,nb2,positive
from nb_solver import nb2_loglik_elements
from scipy.stats import nbinom
D=torch.float64

def verify():
    y=torch.tensor([0,1,2,4,17,80,200],dtype=D)
    m=torch.tensor([1e-8,.07,.9,2.,6.,50.,99.],dtype=D,requires_grad=True)
    a=torch.tensor([.05,.02,.2,.031,1.,3.,12.],dtype=D,requires_grad=True)
    rows=[]
    def add(label,x,z,tol):
        err=float(np.max(np.abs(np.asarray(x)-np.asarray(z))))
        rows.append(dict(check=label,max_abs_error=err,tolerance=tol,passed=err<=tol))
    loss=nb2(y,m,a,reduction='none')
    dm,da=torch.autograd.grad(loss.sum(),(m,a))
    Y,M,A=[t.detach().numpy() for t in [y,m,a]]
    L0=loss.detach().numpy()
    add('10A vector',L0,-nb2_loglik_elements(Y,M,A),1e-10)
    add('10A scalar',nb2(y,m,.2,reduction='none').detach(),-nb2_loglik_elements(Y,M,.2),1e-10)
    add('scipy',L0,-nbinom.logpmf(Y,1/A,1/(1+A*M)),1e-10)
    ref=torch.distributions.NegativeBinomial(1/a,logits=torch.log(m*a))
    add('torch',L0,-ref.log_prob(y).detach(),1e-10)
    add('mu analytic',dm,(M-Y)/(M*(1+A*M)),1e-11)
    sums=np.array([sum(k/(1+aa*k) for k in range(int(v))) for v,aa in zip(Y,A)])
    add('alpha analytic',da,-sums-np.log1p(A*M)/A**2+(Y+1/A)*M/(1+A*M),1e-10)
    for i,(arg,grad) in enumerate([(m,dm),(a,da)]):
        def val(sign):
            args=[m,a]
            args[i]=arg+sign*step
            return nb2(y,*args,reduction='none').detach()
        step=arg.detach()*1e-5
        fd=(val(1)-val(-1))/(2*step)
        add(['mu centered','alpha centered'][i],grad,fd,1e-7)
    def gc(fn,args):
        return int(torch.autograd.gradcheck(fn,args,eps=1e-6,atol=1e-7,rtol=1e-6))
    add('gradcheck',gc(lambda z,w:nb2(y[1:],z,w),(m[1:],a[1:])),1,0)
    add('raw gradcheck',gc(lambda z,w:nb2(y,positive(z),positive(w)),(m.log(),a.log())),1,0)
    z=torch.tensor(0.,dtype=D,requires_grad=True)
    lp=nb2(y,m,z,reduction='none')
    add('Poisson boundary',lp.detach(),(m-y*m.log()+torch.lgamma(y+1)).detach(),1e-11)
    add('right derivative',torch.autograd.grad(lp.sum(),z)[0],.5*(Y-(Y-M)**2).sum(),1e-10)
    for small in [1e-6,1e-12,1e-18]:
        add(f'tiny {small}',nb2(y,m,small,reduction='none').detach(),-nb2_loglik_elements(Y,M,small),1e-8)
    # 同一批的精度误差，另有实际训练对照 precision.csv
    for dtype in [torch.float32,torch.float64]:
        l=nb2(y,m,a,reduction='none',precision=dtype)
        diff=(l.detach().numpy()-L0)
        print(dtype,'max error',abs(diff).max())
    return pd.DataFrame(rows)

if __name__=='__main__':
    checks=verify()
    checks.to_csv(O/'gradient_checks.csv',index=False)
    print(checks.to_string(index=False))
    assert checks.passed.all()

