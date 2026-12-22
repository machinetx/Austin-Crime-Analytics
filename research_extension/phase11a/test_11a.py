"""时间、分布、快照及下游重放测试。"""
import pytest
from scipy.stats import nbinom,poisson
from downstream import *
from nowcast import distribution
from stats11 import indices
from simulate import gen
@pytest.fixture(scope='module')
def e():return events()
@pytest.fixture(scope='module')
def nc():return pd.read_parquet(O/'nowcasting_predictions.parquet',filters=[('H','=',180),('field','=','lag1')])
def test_dates(e):
    np.testing.assert_array_equal(e.delay,(e.r-e.o).dt.days)
    np.testing.assert_array_equal(e.age,e.dow+e.delay)
    assert (e[(e.delay>180)&(e.age<=186)]).shape[0]>0
def test_negative(e):
    assert e.negative.sum()==1 and mature(e,180).delay.min()==0
    assert not visible(e,W[-1]).negative.any()
@pytest.mark.parametrize('H',[180,365])
def test_maturity(H):
    for w in range(60,N):
        end=historical(H,w)
        assert W[end-1]+pd.Timedelta(days=7+H)<=W[w]<W[end]+pd.Timedelta(days=7+H)
def test_right_truncation(e):
    t=val
    x=visible(e,W[t])
    c=delay_fit(x,180,t,True)
    for k,v in delay_fit(e,180,t,True).items():np.testing.assert_array_equal(v,c[k])
def test_development_boundary():
    c=np.array([[2,4,5],[10,15,123],[999,999,999]])
    num,den,n,f=links(c,np.array([2,1,0]))
    np.testing.assert_array_equal(n,[2,1])
    np.testing.assert_array_equal(num,[19,5])
    np.testing.assert_array_equal(den,[12,4])
def test_link_ratio():
    df=read('chain_ladder_factors')
    ok=~df.fallback
    np.testing.assert_allclose(df.used[ok],df.numerator[ok]/df.denominator[ok],rtol=1e-13)
    assert (df.used>=1).all()
    assert links(np.zeros((5,3)),np.arange(5))[-1].tolist()==[1,1]
@pytest.mark.parametrize('H',[180,365])
def test_monotone(H):
    for s in get_params(H).values():
        for k in ('D0','D1','D2','D3'):
            if k not in s:continue
            a=s[k]
            assert np.diff(a,axis=-1).min()>=-1e-13 and a.min()>0
            for j in range(7):np.testing.assert_allclose(a[:,:,j,H+6-j],1,rtol=0,atol=1e-13)
def test_risk():
    np.testing.assert_array_equal(risk(np.array([3,0,1,2])),[6,3,3,2])
    d=read('hazard_estimates')
    assert (d.risk>=d.events).all() and d.hazard.between(0,1).all()
def test_hazard():
    np.testing.assert_allclose(hazard_cdf(np.array([.1,.5,1])),[.1,.55,1])
    z=read('hazard_estimates')
    for _,u in z.groupby(['bin','type','weekday']):
        np.testing.assert_allclose(hazard_cdf(u.hazard.values),u.cdf,rtol=1e-12)
        assert np.isclose(np.diff(np.r_[0,u.cdf]).sum(),1)
def test_bounds(nc):assert nc.p.between(0,1).all()
def test_exposure():
    c=np.broadcast_to(np.arange(187)/186,(5,4,7,187))
    w=np.zeros((2,4,7));w[0,0,0]=1;w[1,0,6]=1
    np.testing.assert_allclose(effective(c,np.array([1,2]),w,[1,2]).sum(2),np.array([[6,13],[0,7]])/186)
def test_weights():
    c=np.ones((5,4,7,187));c[:,0]=.5
    w=np.zeros((1,4,7));w[0,0,0]=.7;w[0,3,6]=.3
    np.testing.assert_allclose(effective(c,np.array([1]),w,[1]).sum(),.65)
@pytest.mark.parametrize('check',['obs_mean','obs_var','direct_var','posterior_mse_minus_var','posterior_mean_error'])
def test_montecarlo(check):
    d=read('simulation_moments')
    z=d[d.check==check]
    assert len(z)==80 and ((z.value-z.target).abs()<=4*z.mcse+1e-12).all()
def test_poisson_thinning():
    y,x=gen(np.random.default_rng(42),2,0,.5,120000,'base')
    assert abs(np.cov(x,y-x)[0,1])<.015
def test_nb_thinning():
    y,x=gen(np.random.default_rng(123),2,.5,.5,150000,'base')
    assert abs(x.var()-1.5)<.05 and abs(np.cov(x,y-x)[0,1]-.5)<.03
def test_conjugacy():
    from scipy.integrate import quad
    from scipy.stats import gamma
    f=lambda z:gamma.pdf(z,2,scale=1/3)*poisson.pmf(4,z*.7)
    norm=quad(f,0,np.inf)[0]
    assert np.isclose(quad(lambda z:z*f(z),0,np.inf)[0]/norm,6/3.7)
def test_mean():
    assert np.isclose(eb(2,.4,4,.5)[0],2+.6*4/.9)
def test_variance():
    assert np.isclose(eb(2,.4,4,.5)[1],.6*4/.9+.36*4/.9**2)
def test_pmf():
    y=np.arange(100);m=np.full(100,2.)
    np.testing.assert_allclose(np.exp(nb2_loglik_elements(y,m,.5)),nbinom.pmf(y,2,.5),atol=1e-15)
def test_interval(nc):
    u=nc
    x=read('posterior_coverage')
    z=x[(x.H==180)&(x.method=='N3')&(x.crime=='total')&(x.dimension=='all')&(x.field=='lag1')].iloc[0]
    assert np.isclose(u.truth.between(u.N3_lo90,u.N3_hi90).mean(),z.coverage90)
    assert (u.N3_lo90>=u.N0).all()
def test_zero():
    assert eb(0,.2,1,.5)[0]>0
    assert eb(0,0,4,.2)[0]==4 and eb(0,.2,0,.01)[0]==0
def test_poisson_limit():
    np.testing.assert_allclose(eb(3,.5,4,0),[5,2,2,0])
    np.testing.assert_allclose(eb(3,.5,4,1e-14),[5,2,2,0],atol=1e-12)
def test_complete():
    np.testing.assert_array_equal(eb(2,1.,1e6,1)[:3],[2,0,0])
def test_prior_time():
    d=read('prior_parameters')
    assert len(d)==136
    u=d.dropna(subset=['latest_usable'])
    assert (pd.to_datetime(u.latest_usable)<=pd.to_datetime(u.as_of)).all()
    a=pd.read_parquet(O/'prior_rows.parquet').dropna(subset=['P2'])
    assert (a.P2_fit<=a.week_start.dt.tz_localize(spec.TZ)).all()
def test_no_double_use(nc):
    p=pd.read_parquet(O/'prior_rows.parquet')
    a=p[(p.H==180)&p.week_start.between(W[val-1],W[-2])].sort_values(['week_start','geoid'])
    assert (a.fit<=a.week_start).all()
    np.testing.assert_array_equal(nc.prior,a.P1)
    np.testing.assert_allclose(nc.N3,eb(nc.N0,nc.p,nc.prior,nc.alpha)[0])
def test_historical_snapshot():
    for s in get_params(180).values():
        assert (s['wk']>=s['fit']).all() and s['end']==historical(180,s['fit'])
        np.testing.assert_allclose(s['weights'].sum((1,2)),1)
def test_perturb(e,monkeypatch):
    # 将一个既往发生周的大量延报置于预测当日，验证过去的参数、特征及实际树预测不变
    import downstream as down
    t=np.flatnonzero(Q=='2018Q4')[0] if (Q=='2018Q4').any() else W.get_loc('2018-10-01')
    fake=e[(e.w==t-1)&(e.age<7)].iloc[:100].copy()
    fake['age']=7;fake['r']=W[t];fake['delay']=7-fake.dow
    pert=pd.concat([e]+[fake]*10,ignore_index=True)
    assert len(visible(pert,W[t+1]))>len(visible(e,W[t+1]))
    params=get_params(180)
    count=tensor(mature(pert,180),True)
    for s in params.values():
        if s['fit']>t:continue
        p0,p1,wt,factor=means(count,s['end'],s['wk'])
        np.testing.assert_array_equal(p1,s['p1']);np.testing.assert_array_equal(wt,s['weights'])
        if s['fit']>=t-66:np.testing.assert_array_equal(delay_fit(pert,180,s['fit'])['D1'],s['D1'])
    changed=histories(pert)
    past=(t-start+1)*G
    x=matrix('F3').iloc[:past].copy()
    for col in spec.HISTORY:
        np.testing.assert_array_equal(changed['F2'][col][:past],x['eb_'+col])
    new=changed['F2'].iloc[:past].copy()
    new['geoid']=np.tile(ids,t-start+1)
    features=spatial(new)
    for col in features:np.testing.assert_array_equal(features[col],x['eb_'+col])
    np.testing.assert_array_equal(changed['unc'].iloc[:past],pd.read_parquet(O/'unc.parquet').iloc[:past])
    net=p9.xgboost.XGBRegressor()
    net.load_model(models/'2018Q4_F3.ubj')
    z=x.iloc[-G:].copy()
    z[features.add_prefix('eb_').columns]=features.iloc[-G:].add_prefix('eb_')
    pred=pd.read_parquet(O/'downstream_predictions.parquet',filters=[('model','=','F3'),('week_start','=',W[t])])
    np.testing.assert_array_equal(net.predict(z),pred.predicted_count)
def test_oracle():
    z=read('training_manifest')
    assert len(z)==72 and z.oracle.eq(z.model=='Oracle').all()
    assert z.model.value_counts().eq(12).all()
    assert not any('oracle' in k.lower() for k in matrix('F4').columns)
def test_alignment():
    u=pd.read_parquet(O/'downstream_predictions.parquet')
    assert u.groupby('model').size().eq(94671).all()
    assert not u.duplicated(['model','week_start','geoid']).any()
    assert u.groupby(['week_start','geoid']).actual_count.nunique().eq(1).all()
    assert (u.fit<=u.forecast_origin_local).all()
def test_holdout(e):
    assert e.r.max()<pd.Timestamp('2024-07-01') and e.o.max()<=pd.Timestamp('2020-01-05')
def test_bootstrap():
    u=read('forecast_weekly')
    z=u.pivot(index='week_start',columns='model',values='dev')/G
    b=read('bootstrap_results')
    for block,ix in indices():
        diff=(z.F3-z.F0).values[ix].mean(1)
        row=b[(b.comparison=='F3-F0')&(b.metric=='deviance')&(b.block==block)].iloc[0]
        np.testing.assert_allclose(np.quantile(diff,[.025,.975]),[row.lower,row.upper],rtol=0,atol=1e-13)


def test_mixed_week_convolution():
    from rolling11 import convolve
    m=np.array([[.3,2.]]*21);a=np.array([[.15,.7]]*21)
    grid=np.arange(21)
    nll,rps,q=convolve(m,a,grid)
    expected=np.convolve(*[nbinom.pmf(np.arange(150),1/v,1/(1+v*u)) for u,v in zip(m[0],a[0])])
    np.testing.assert_allclose(np.exp(-nll),expected[:21],atol=1e-14,rtol=1e-12)
    np.testing.assert_allclose(rps,[np.sum((expected.cumsum()-(np.arange(len(expected))>=y))**2) for y in grid],atol=1e-12,rtol=1e-12)
    for k,v in q.items():assert (v==np.searchsorted(expected.cumsum(),k)).all()

def test_locked_labels():
    from locked11 import freeze
    params=freeze(180)
    assert max(int(z['end']) for z in params.values())==val
    u=pd.read_parquet(O/'locked_predictions.parquet')
    assert u.groupby('model').size().eq(94671).all() and u.fit.max().year==2017 and u.fit.max().month==7

def test_real_horizon_alignment(e):
    d=pd.read_parquet(O/'nowcasting_predictions.parquet',columns=['H','field','truth','N0'])
    for H in [180,365]:
        y=tensor(mature(e,H)).sum(2)
        for k in lags:
            z=d[(d.H==H)&(d.field==f'lag{k}')]
            np.testing.assert_array_equal(z.truth,y[val-k:N-k].ravel())
            np.testing.assert_array_equal(z.N0,pd.read_parquet(O/'F0.parquet',columns=['total_lag_'+str(k)]).iloc[-94671:,0])
