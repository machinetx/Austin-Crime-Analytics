from rebuild import *
from evaluate import aligned
import pytest,joblib,io
from unittest.mock import patch
from collections import Counter
poisson=mod('07_train_poisson')
D=pd.Timedelta(days=1)
dates=['2017-01-02','2020-07-06','2021-01-04','2022-04-04','2023-08-14']
@pytest.fixture(scope='session')
def real():
    return panel.read_source(RAW)
@pytest.fixture(scope='session')
def data():
    return spec.load_data()
@pytest.fixture(scope='module',params=dates)
def sample(request,real):
    t=pd.Timestamp(request.param)
    ev,occ,rep=real
    window=ev.loc[ev.occurred.between(t-120*7*D,t+13*D)]
    # 按截止前可见记录选取高活动区域以确保存在真实迟报
    u=universe().query('eligible_a')
    ids=window.loc[window.reported.lt(t)&window.geoid.isin(u.geoid),'geoid'].value_counts().head(4).index
    u=u.loc[u.geoid.isin(ids)].reset_index(drop=True)
    x=window.loc[window.geoid.isin(ids)].copy()
    # 保留全市其余记录对每日覆盖的贡献
    def rest(c,k):return c-Counter(x[k].dropna())
    ctx=t,u,rest(occ,'occurred'),rest(rep,'reported')
    return x,ctx,calculate(x,*ctx)
def calculate(x,t,u,occ,rep):
    # 每个扰动独立走原 CSV 解析、面板、特征、标签、预处理路径
    raw=pd.DataFrame({'Occurred Date':x.occurred.dt.strftime('%m/%d/%Y'),'Report Date':x.reported.dt.strftime('%m/%d/%Y'),
        'Census Block Group':x.geoid.str[2:],'Category Description':x.category.map({v:k for k,v in panel.TARGETS.items()})})
    events,o,r=panel.read_source(io.StringIO(raw.to_csv(index=False)))
    weeks=pd.date_range(t-120*7*D,t+7*D,freq='W-MON',name='week_start')
    with patch.object(panel,'WEEKS',weeks),patch.object(asof,'WEEKS',weeks),patch.object(panel,'START',weeks[0]),patch.object(panel,'END',weeks[-1]+6*D):
        p=panel.build_panel(events,u,panel.coverage_calendar(occ+o,rep+r))
        idx=pd.Index(u.geoid)
        _,known=asof.event_coordinates(events,idx)
        visible=known.loc[known.available_idx.le(120),['geoid','category','occurred','reported']]
        f=asof.make_features(p,known,idx,rep+r)
        l=asof.make_labels(p,known,max(rep+r))
    f=f.loc[f.week_start.le(t)&f[spec.HISTORY].notna().all(axis=1),spec.KEY+spec.FEATURES].copy()
    f[spec.FEATURES]=f[spec.FEATURES].astype('float32')
    d=f.merge(l,on=spec.KEY).rename(columns={'usable_from_local_180d':'usable_from_local'})
    train=spec.training_rows(d,t)
    tr=poisson.build({})['transform'].fit(train[poisson.FEATURES]).named_transformers_
    s=tr['count_history']['scale']; c=tr['continuous']
    # 用固定的无参数四周均值，不将后期拟合模型用于早期时点
    return dict(visible=visible.sort_values(list(visible)).to_numpy(),features=f[spec.FEATURES].to_numpy(),
        train=train[spec.KEY].to_numpy(),labels=train.target_count_180d.to_numpy(dtype=int),
        scale=np.r_[s.mean_,s.scale_,c.mean_,c.scale_],encoder=tr['cbg'].categories_[0],
        prediction=f.loc[f.week_start.eq(t),'total_rolling_mean_4'].to_numpy())
@pytest.mark.parametrize('case',list('ABCDEF'))
def test_future_perturbation(sample,case):
    orig,ctx,before=sample
    t,u,*_=ctx
    x=orig.copy()
    future=x.occurred.ge(t)
    assert future.any()
    if case in 'AC':x=pd.concat([x]+[x.loc[future]]*(1 if case=='A' else 100))
    if case=='B':x=x.drop(x[future].index[::2])
    if case in 'DE':
        mask=future if case=='D' else x.occurred.lt(t)&x.reported.gt(t)
        assert mask.any()
        x.loc[mask,'category']=np.where(x.loc[mask,'category']=='theft','robbery','theft')
        x.loc[mask,'geoid']=x.loc[mask,'geoid'].map(dict(zip(u.geoid,np.roll(u.geoid,1))))
    if case=='F':x=pd.concat([x,*[x.iloc[:1].assign(occurred=t-i*D,reported=t+j*D) for i,j in [(1,0),(0,0),(1,1)]]])
    after=calculate(x,*ctx)
    for k,a in before.items():
        b=after[k]
        assert a.shape==b.shape,(k,a.shape,b.shape)
        if a.dtype.kind in 'fi':
            diff=np.abs(a-b)
            assert np.allclose(a,b,rtol=0,atol=1e-7),(k,(diff>1e-7).sum(),diff.max(),np.unravel_index(diff.argmax(),diff.shape))
        else:np.testing.assert_array_equal(a,b,err_msg=k)
def test_positive_control(sample):
    x,ctx,before=sample
    extra=x.iloc[:1].assign(occurred=ctx[0]-D,reported=ctx[0]-D)
    after=calculate(pd.concat([x,extra]),*ctx)
    assert len(after['visible'])==len(before['visible'])+1
    assert (after['prediction']-before['prediction']).sum()==.25
    assert not np.array_equal(after['features'],before['features'])
def test_asof_timestamp():
    f=pd.read_parquet(P/spec.FILES[1])
    assert f.forecast_origin_local.eq(f.week_start.dt.tz_localize(spec.TZ)).all()
    assert f.history_available_through_date.eq(f.week_start-D).all()
def test_label_maturity(data):
    l=pd.read_parquet(P/spec.FILES[2])
    for w in (90,180,365):
        assert l[f'usable_from_local_{w}d'].eq((l.week_start+(7+w)*D).dt.tz_localize(spec.TZ)).all()
    for t,b in spec.test_quarters(data):
        train=spec.training_rows(data,t)
        assert train.week_start.max()+187*D<=t<train.week_start.max()+194*D
        for file in [*(ROOT/'results/metrics').glob('*main_A_180_fits.csv'),*(ROOT/'results/deep_learning').glob('*_fits.csv')]:
            row=pd.read_csv(file).set_index('fit_date').loc[str(t.date())]
            assert row.training_rows==len(train) and pd.Timestamp(row.latest_label_availability)<=t.tz_localize(spec.TZ)
def loaded():
    return joblib.load(SRC/'models/poisson_main_A_180/2020-07-06.joblib')['transform'].named_transformers_
def test_scaler_leakage(data):
    tr=spec.training_rows(data,spec.TEST_START)
    for s,x in [(loaded()['continuous'],tr[spec.TEMPORAL+spec.SPATIAL]),(loaded()['count_history']['scale'],np.log1p(tr[spec.HISTORY]))]:
        assert s.n_samples_seen_==len(tr)
        np.testing.assert_allclose(s.mean_,x.to_numpy(float).mean(0),atol=1e-8)
        np.testing.assert_allclose(s.var_,x.to_numpy(float).var(0),atol=1e-8)
def test_encoder_leakage(data):
    ids=sorted(spec.training_rows(data,spec.TEST_START).geoid.unique())
    assert ids==list(loaded()['cbg'].categories_[0])
    x=pd.read_parquet(R/'deep_learning/mlp_tabular.parquet',columns=['geoid','cbg_index'])
    assert x.cbg_index.eq(pd.Index(ids).get_indexer(x.geoid)).all()
def test_split_integrity(data):
    val=data[data.week_start.between(spec.VALIDATION_START,spec.VALIDATION_STOP,inclusive='left')]
    assert val.usable_from_local.max()<=spec.TEST_START.tz_localize(spec.TZ)
    assert spec.training_rows(data,spec.VALIDATION_START).week_start.max()<val.week_start.min()<=val.week_start.max()<spec.TEST_START
def test_rolling_window_boundary(data,real):
    ev=real[0]
    for t in pd.to_datetime(dates):
        b=data[data.week_start.eq(t)].set_index('geoid')
        x=ev[ev.reported.ge(ev.occurred)&ev.reported.lt(t)&ev.occurred.ge(t-364*D)]
        counts=x.groupby(['geoid','week_start']).size().unstack().reindex(index=b.index,columns=pd.date_range(t-364*D,periods=52,freq='7D')).fillna(0).values
        for i in spec.LAGS:np.testing.assert_array_equal(counts[:,-i],b[f'total_lag_{i}'])
        for i in asof.ROLLING:
            for stat in ['mean','std']:np.testing.assert_allclose(getattr(counts[:,-i:],stat)(1),b[f'total_rolling_{stat}_{i}'],atol=1e-6)
def test_prediction_alignment():
    d,b,m=aligned()
    assert len(b)==sum(len(x) for _,x in spec.test_quarters(d))
    for name,col in mod('06_train_baselines').BASELINES.items():np.testing.assert_array_equal(b[col],m[name])
