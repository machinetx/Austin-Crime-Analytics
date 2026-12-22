from diagnose import *
from solvers import *
from delay import describe,ratio
import pytest
Y,M=data();E=pd.read_parquet(R/'events.parquet')
X=np.c_[np.ones(6),[-2.,-1.,0.,1.,2.,3.]]
y=np.array([1.,0,2,1,4,3]);b=np.array([.2,-.1]);a=np.array([2.,1,0,4,1,2])
def near(x,z):np.testing.assert_allclose(x,z,atol=1e-8,rtol=1e-8)
def test_truth():
    assert len(Y)==94671 and Y.index.is_unique
    near(pd.read_parquet(R/'types.parquet').sum(axis=1),Y)
def test_alignment():
    assert M.index.equals(Y.index) and M.size==473355
    near(M.mean()-Y.mean(),pd.read_csv(A/'model_metrics.csv').set_index('model').loc[M.columns].bias)
def test_distribution():
    s=stats([0,1,2]);near([s['mean'],s['variance'],s['zero']],[1,1,1/3])
def test_pearson():near(residual(y,4*np.ones(6))[0],(y-4)/2)
def test_deviance():near(residual(np.array([0,1,2]),np.ones(3))[1],[-2**.5,0,(4*np.log(2)-2)**.5])
def test_zero():
    r=read('zero_probability').query("dim=='all' and model=='poisson'").iloc[0]
    near(r.expected_rate,np.exp(-M.poisson).mean())
    assert r.expected_rate>np.exp(-M.poisson.mean())
def test_nb():
    near(nbzero(y,1),1/(1+y));near(nbzero(y,1e-13),np.exp(-y))
def test_bins():assert read('calibration_bins').groupby(['model','dim']).n.sum().eq(len(Y)).all()
def test_additivity():
    for (name,k),g in read('error_decomposition').groupby(['model','dim']):
        e=M[name]-Y
        near([g.mae_part.sum(),g.mse_part.sum(),g.bias_part.sum()],[abs(e).mean(),(e**2).mean(),e.mean()])
def test_delay_boundary():
    assert E.delay.eq((E.r-E.o).dt.days).all()
    assert E.age.le(186).equals(E.r.le(E.week_start+pd.Timedelta(days=186)))
def test_negative():
    s=describe(pd.DataFrame(dict(negative=[True,False,False],delay=[-2,0,4],age=[-2,0,4])))
    assert s['negative']==1 and s['mean']==2 and s['day0']==.5
def test_cohort():
    e=E[E.week_start.ge('2017-01-02')]
    assert e.o.max()+pd.Timedelta(days=1095)<pd.Timestamp('2024-07-01')
    assert len(e[e.age.le(186)&~e.negative])==Y.sum()
def test_completeness():
    f=read('feature_completeness')
    assert (f.visible<=f.reference+1e-7).all()
    e=E[~E.negative&E.week_start.between('2016-12-26','2019-12-23')]
    near(f.query("rule=='valid' and days==180 and feature=='lag1' and crime=='all' and intensity=='all'").completeness.iloc[0],(e.age<7).sum()/(e.age<=186).sum())
def test_zero_den():assert np.isnan(ratio(1,0))
def test_oracle():
    o=read('oracle_diagnostics');near(o.bias,o.delay_component+o.mature_bias)
    near(o.delay_component,o.strict_missing+o.extra)
    assert not any('oracle' in k.lower() for k in spec.FEATURES)
def test_gradient():
    l,g,h=terms(X,y,a,b)
    from math import lgamma
    near(l,sum(ai*(yi*v-np.exp(v)-lgamma(yi+1)) for ai,yi,v in zip(a,y,X@b)))
    near(g,[(terms(X,y,a,b+d)[0]-terms(X,y,a,b-d)[0])/2e-6 for d in np.eye(2)*1e-6])
def test_hessian():
    near(terms(X,y,a,b)[2],[(terms(X,y,a,b-d)[1]-terms(X,y,a,b+d)[1])/2e-6 for d in np.eye(2)*1e-6])
def test_newton():
    _,g,H=terms(X,y,a,b);near(working(X,y,a,b),b+np.linalg.solve(H,g))
def test_freq():
    near(solve(X,y)['beta'],solve(X,y,np.ones(6))['beta'])
    near(solve(X,y,a)['beta'],solve(X.repeat(a.astype(int),0),y.repeat(a.astype(int)))['beta'])
def test_ref():
    near(solve(X,y,a,method='irls')['beta'],solve(X,y,a,'reference')['beta'])
    r=read('solver_accuracy');assert len(r)==35 and r.ok.all() and r.error.max()<1e-7
def run(d,x=X,t=y,w=np.stack([a,np.ones(6)])):
    return batch(*[torch.as_tensor(z,device=d,dtype=torch.float64) for z in [x,t,w]])
def test_batch():
    for r,w in zip(run('cpu'),[a,None]):near(r['beta'],solve(X,y,w)['beta'])
def test_gpu():
    for r,s in zip(run('cpu'),run('cuda')):near(r['beta'],s['beta'])
def test_convergence():
    f=read('solver_convergence');assert f.n.sum()==75000 and f.failed.sum()==0
    assert solve(X,y,limit=1)['reason']=='limit'
def test_singular():
    z=np.ones_like(X)
    assert solve(z,y)['reason']==run('cpu',z)[0]['reason']=='rank_deficient'
def test_all_zero():
    z=y*0
    assert solve(X,z)['reason']==run('cpu',X,z)[0]['reason']=='all_zero'
def test_extreme():
    with pytest.raises(FloatingPointError):terms(X,y,a,b*1e5)
    assert solve(X,np.array([1.,0,0,0,0,0]))['reason']=='no_finite_mle'
    assert solve(X,y,np.array([1,2,1,1e5,2,1]))['converged']
def test_aggregate():
    k,w=next(weights())
    a=w[0].astype(int)
    p=M.poisson.values
    z=residual(Y.values,p)[0]**2
    near(a@z.reshape(157,603).sum(1)/len(z),np.repeat(z,a.repeat(603)).mean())
    near(solve(design(p),Y.values,a.repeat(603))['beta'],pd.read_parquet(R/'fits_poisson_13.parquet').loc[0,['intercept','slope']].values.astype(float))
def test_weights():
    assert sum(len(w) for k,w in weights())==15000
    for _,w in weights():assert (w>=0).all() and (w.sum(1)==157).all()
def test_isolation():assert E.r.max()<pd.Timestamp('2024-07-01') and E.o.max()<=pd.Timestamp('2020-01-05')
def test_history():
    f=features(Y)
    assert f.history_available_through_date.lt(Y.index.get_level_values(0)).all()
    assert f.forecast_origin_local.dt.tz_localize(None).eq(Y.index.get_level_values(0)).all()

