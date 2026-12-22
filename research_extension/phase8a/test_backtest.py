from score import *
import pytest
from sklearn.metrics import mean_poisson_deviance
from unittest.mock import patch
from config import RAW
from rebuild import panel,asof,universe
@pytest.fixture(scope='session')
def d():return load()
@pytest.fixture(scope='session')
def pred():return pd.read_parquet(O/'validation_predictions.parquet')
def record(q,name):
    return json.loads((O/'runs'/q/name/'done.json').read_text())
def weight(q,name):
    return torch.load(O/'runs'/q/name/'best.pt',map_location=device,weights_only=True)
def test_quarterly_boundary(d):
    for q,b,a,tr,h in splits(d):
        t=b.forecast_origin_local.min()
        assert a.week_start.min()==pd.Timestamp('2004-01-05')
        assert a.usable_from_local.max()<=t<a.usable_from_local.max()+pd.Timedelta(days=7)
        for name in NAMES:
            r=record(q,name)
            assert pd.Timestamp(r['fit'])==t and r['n_train']==len(a if name in NAMES[:2] else tr)
def test_oos(pred):
    assert pred.training_cutoff.le(pred.forecast_origin).all()
    assert pred.latest_eligible_label_date.le(pred.training_cutoff).all()
    assert pred.usable_from_local.gt(pred.forecast_origin).all()
    assert pred.week_start.dt.to_period('Q').astype(str).eq(pred.refit_quarter).all()
    assert pred.week_start.between('2017-01-02','2019-12-30').all()
def test_model_features(d):
    assert set(F)<=set(spec.FEATURES) and not set(spec.FEATURES)&{'target','usable_from_local','coverage_proxy'}
    assert d.forecast_origin_local.dt.tz_localize(None).eq(d.week_start).all()
    assert d.history_available_through_date.lt(d.week_start).all()
    # 每个模型均从同一白名单和历史特征重放
    for q,b,a,tr,h in splits(d):
        for name in NAMES:
            path=O/'runs'/q/name
            if name=='poisson':p=pois_predict(joblib.load(path/'model.joblib'),b)
            elif name=='xgboost':
                m=xgboost.XGBRegressor(n_jobs=6);m.load_model(path/'model.ubj')
                p=m.predict(b[spec.FEATURES])
            else:
                cp=weight(q,name)
                m=dl.build(cp['config']['mlp'],len(F),603).to(device)
                m.load_state_dict(cp['state']);m.eval()
                x=torch.tensor(b[F].to_numpy(),device=device,dtype=cp['mean'].dtype)
                g=torch.tensor(pd.Index(cp['ids']).get_indexer(b.geoid),device=device)
                with torch.no_grad():p=m(((x-cp['mean'])/cp['scale']).float(),g).cpu().numpy()
            np.testing.assert_allclose(p,pd.read_parquet(path/'pred.parquet').predicted_count,atol=1e-6)
def test_train_only(d):
    for q,b,a,tr,h in splits(d):
        sc,ids,w=joblib.load(O/'runs'/q/'poisson/model.joblib')
        assert sc.n_samples_seen_==len(a) and ids.tolist()==sorted(a.geoid.unique())
        np.testing.assert_allclose(sc.mean_,design(a).mean(0),atol=1e-9)
        old,new=scalers(torch.tensor(tr[F].to_numpy(),device=device),len(tr))
        for name in NAMES[2:]:
            cp=weight(q,name)
            assert cp['ids']==sorted(tr.geoid.unique())
            for k,v in zip(['mean','scale'],old if name==L else new):
                torch.testing.assert_close(cp[k],v)
def test_precision(d):
    for q,b,a,tr,h in splits(d):
        cp=weight(q,C)
        x=tr[F].to_numpy(float)
        np.testing.assert_allclose(cp['mean'].cpu().numpy(),x.mean(0),atol=1e-10)
        np.testing.assert_allclose(cp['scale'].cpu().numpy(),np.where(x.var(0)>1e-9,x.std(0),1),atol=1e-10)
    _,(m,s)=scalers(torch.ones((10,len(F)),device=device),10)
    assert (s==1).all()
def test_alignment(pred):
    ref=pd.read_parquet(O.parent/'validation_baselines.parquet').set_index(spec.KEY).sort_index()
    for name in NAMES:
        x=pred[pred.model==name].set_index(spec.KEY,verify_integrity=True).sort_index()
        assert x.index.equals(ref.index)
        np.testing.assert_array_equal(x.actual_count,ref.target)
def test_integrity(pred):
    assert len(pred)==94671*5 and pred.notna().all().all()
    assert np.isfinite(pred.select_dtypes('number')).all().all() and pred.predicted_count.ge(0).all()
    assert pred.scenario.eq('A').all() and pred.maturity_days.eq(180).all() and pred.seed.eq(42).all()
    e=pred.actual_count-pred.predicted_count
    for x,y in [(e,pred.residual),(abs(e),pred.absolute_error),(e**2,pred.squared_error)]:np.testing.assert_allclose(x,y)
def test_configuration(d):
    for q,*_ in splits(d):
        l,r=record(q,L),record(q,C)
        for k in ['init_hash','version','n_train','seed','lr','min_delta','patience','max_epochs','inner_start','inner_end']:assert l[k]==r[k]
        assert weight(q,L)['config']==weight(q,C)['config']==CFG
        for a,b in zip(json.loads(l['trace']),json.loads(r['trace'])):assert a['order']==b['order']
def test_aggregation(pred):
    indices=np.load(O/'indices.npz')
    for name in [L,C]:
        x=pred[pred.model==name].sort_values(['week_start','geoid'])
        w=weekly(x)
        for key in indices:
            assert indices[key].shape==(5000,157)
            for idx in indices[key][:3]:
                r=metrics(w,idx)
                y=x.actual_count.to_numpy(float).reshape(-1,603)[idx]
                p=x.predicted_count.to_numpy().reshape(-1,603)[idx]
                direct=[abs(p-y).mean(),np.sqrt(((p-y)**2).mean()),mean_poisson_deviance(y.ravel(),np.maximum(p.ravel(),1e-6)),(p-y).mean()]
                np.testing.assert_allclose([r[k] for k in ['mae','rmse','deviance','bias']],direct,atol=1e-12)
                for k in K:
                    n=int(np.ceil(603*k/100))
                    top=np.array([v[np.argsort(-u,kind='stable')[:n]].sum() for u,v in zip(p,y)])
                    macro=(top/y.sum(1)).mean();micro=top.sum()/y.sum()
                    np.testing.assert_allclose([r[j+str(k)] for j in ['hit','lift','micro_hit','micro_lift']],[macro,macro*603/n,micro,micro*603/n],atol=1e-12)
def test_early_stopping(d):
    for q,b,a,tr,h in splits(d):
        assert tr.usable_from_local.max()<=h.forecast_origin_local.min() and h.usable_from_local.max()<=b.forecast_origin_local.min()
        for name in NAMES[2:]:
            r=record(q,name);trace=json.loads(r['trace'])
            assert len(trace)==r['stopping_epoch']<=8
            assert trace[r['best_epoch']-1]['validation_mae']==r['best_validation_loss']
            assert weight(q,name)['epoch']==r['best_epoch']==r['prediction_epoch']
def test_future_rebuild(d):
    # 使用真实的首季 Poisson，独立重放全部603区历史，而非复读特征缓存
    q,b,a,_,_=next(splits(d));t=b.week_start.min()
    end=t+pd.Timedelta(days=13)
    weeks=panel.WEEKS[panel.WEEKS<=end]
    u=universe().query('eligible_a').reset_index(drop=True)
    ids=pd.Index(u.geoid)
    obj=joblib.load(O/'runs'/q/'poisson/model.joblib')
    chunks=[]
    for x in pd.read_csv(RAW,usecols=['Category Description','Census Block Group','Occurred Date','Report Date'],dtype='string',keep_default_na=False,chunksize=100000):
        o=pd.to_datetime(x['Occurred Date'],format='%m/%d/%Y',errors='coerce')
        r=pd.to_datetime(x['Report Date'],format='%m/%d/%Y',errors='coerce')
        chunks.append(x[o.le(end)&r.le(end)])
    raw=pd.concat(chunks,ignore_index=True)
    future=raw[pd.to_datetime(raw['Report Date'],format='%m/%d/%Y')>=t]
    assert len(future)>0
    # 在原 CSV 分块解析接口注入独立数据副本，未来扰动同时包含迟报和未来发生
    extra=future.iloc[:100].copy()
    extra['Occurred Date']='01/01/2017';extra['Report Date']='01/02/2017'
    extra['Category Description']='Theft';extra['Census Block Group']=ids[0][2:]
    for frame in [raw,pd.concat([raw,future,extra],ignore_index=True)]:
        with patch.object(panel,'END',end),patch.object(panel,'WEEKS',weeks),patch.object(asof,'WEEKS',weeks),patch.object(pd,'read_csv',return_value=(frame.iloc[i:i+100000] for i in range(0,len(frame),100000))):
            ev,o,r=panel.read_source(RAW)
            p=panel.build_panel(ev,u,panel.coverage_calendar(o,r))
            _,known=asof.event_coordinates(ev,ids)
            f=asof.make_features(p,known,ids,r)
            labels=asof.make_labels(p,known,end)
            data=f.merge(labels,on=spec.KEY).rename(columns={'target_count_180d':'target','usable_from_local_180d':'usable_from_local'})
            data=data[data.week_start>=pd.Timestamp('2004-01-05')].sort_values(['week_start','geoid'])
            data[spec.FEATURES]=data[spec.FEATURES].astype('float32')
            train=spec.training_rows(data,t)
            for k in spec.KEY+['target']:np.testing.assert_array_equal(train[k].values,a[k].values)
            np.testing.assert_array_equal(train[spec.FEATURES],a[spec.FEATURES])
            sc=StandardScaler().fit(design(train))
            for k in ['mean_','scale_']:np.testing.assert_allclose(getattr(sc,k),getattr(obj[0],k),atol=1e-10)
            test=data[data.week_start==t]
            expected=b[b.week_start==t]
            np.testing.assert_array_equal(test[spec.FEATURES],expected[spec.FEATURES])
            np.testing.assert_allclose(pois_predict(obj,test),pois_predict(obj,expected),atol=1e-10)
