"""核心数学、协议边界、持久化和逐样本审计。"""
from panel import O,R,CFG,COLS,NEURAL,get_panel,folds,pd,np,EarlyStopper,pm
from nb import nb2,torch,positive,Heads,Disp
from engine import dataset,fit
from check_loss import verify
from bootstrap import verify_indices
from evaluate_b import MODELS,seeds,smoke
import pytest,json

@pytest.fixture(scope='module')
def checks():
    v=verify()
    v.to_csv(O/'gradient_checks.csv',index=False)
    return v.set_index('check').passed
@pytest.mark.parametrize('label',['10A scalar','10A vector','scipy','torch','mu analytic','alpha analytic',
    'mu centered','alpha centered','gradcheck','raw gradcheck','Poisson boundary','right derivative','tiny 1e-06','tiny 1e-12','tiny 1e-18'])
def test_likelihood(checks,label):
    assert checks[label]

def test_extremes():
    y=torch.tensor([0,1,5,1000,100000,0,1],dtype=torch.float64)
    m=torch.tensor([1e-200,1e-90,.2,80,1e6,1e200,1e200],dtype=torch.float64,requires_grad=True)
    a=torch.tensor([1e-16,1e-12,1e-9,1e-3,1e4,1e125,2.],dtype=torch.float64,requires_grad=True)
    loss=nb2(y,m,a,reduction='none')
    assert torch.isfinite(loss).all() and (loss>=0).all()
    assert all(torch.isfinite(t).all() for t in torch.autograd.grad(loss.sum(),(m,a)))

def test_weight():
    y=torch.arange(5.)
    m=y+.5
    w=y.double()
    l=nb2(y,m,.5,reduction='none')
    torch.testing.assert_close(nb2(y,m,.5,w,'none'),l*w)
    torch.testing.assert_close(nb2(y,m,.5,w,'sum'),(l*w).sum())
    torch.testing.assert_close(nb2(y,m,.5,w),(l*w).sum()/w.sum())
    with pytest.raises(ValueError):nb2(y,m,.5,reduction='invalid')

def test_dynamic_shapes():
    x=torch.randn(64,70)
    m,a=Heads(70,'H')(x,torch.arange(64))
    assert m.shape==a.shape==(64,) and (m>0).all() and (a>0).all()
    assert (positive(torch.tensor([-1e6,0.,1e6]))>0).all()
    _,b=Disp(70)(x,m)
    assert (b>0).all()

def test_learn_global():
    net=Heads(70,'G')
    m,a=net(torch.randn(128,70),torch.arange(128))
    nb2(torch.zeros_like(m),m,a).backward()
    assert net.raw.grad.abs()>0
    torch.optim.SGD(net.parameters(),lr=.01).step()
    assert net.raw.item()!=-1.5

def test_freeze():
    net=Heads(70,'J')
    net.freeze()
    old={k:v.clone() for k,v in net.state_dict().items()}
    m,a=net(torch.randn(64,70),torch.arange(64))
    nb2(torch.zeros_like(m),m,a).backward()
    torch.optim.SGD(net.parameters(),lr=.1).step()
    assert not m.requires_grad and a.requires_grad
    assert not torch.equal(old['disp.bias'],net.disp.bias)
    for k,v in net.state_dict().items():
        if not k.startswith('disp'):assert torch.equal(old[k],v)

def test_multiseed_replay():
    # 验证含 CUDA Graph 的真实优化步可重放，异种子确实产生不同输出
    with torch.cuda.stream(torch.cuda.Stream()):
        torch.manual_seed(3)
        data=(torch.randn(20000,4,device='cuda'),torch.ones(20000,device='cuda'),torch.randint(0,6,(18000,),device='cuda').double())
        outputs=[]
        for s in CFG['seeds']:
            p=fit(data,'E',s,2,.01)[1]
            np.testing.assert_array_equal(p,fit(data,'E',s,2,.01)[1])
            np.testing.assert_allclose(p,fit(data,'E',s,2,.01,graph=False)[1],rtol=1e-6,atol=1e-7)
            outputs.append(p)
        assert not np.array_equal(outputs[0],outputs[1])

def test_mixture_identity():smoke()
def test_paired_indices():verify_indices()

@pytest.fixture(scope='module')
def panel():return get_panel()

def test_oof(panel):
    from nb_solver import solve_alpha_profile
    for q,b,a,tr,h,c in folds(panel):
        assert c.week_start.max()<b.week_start.min()
        assert c.usable_from_local.le(b.forecast_origin_local.min()).all()
        np.testing.assert_allclose(solve_alpha_profile(c.target.values,c.mu.values)['alpha'],b.global_alpha,rtol=1e-9)

def test_quarterly(panel):
    sizes=[]
    for q,b,a,tr,h,c in folds(panel):
        assert len(h)==13*603 and tr.usable_from_local.max()<=h.forecast_origin_local.min()
        assert h.usable_from_local.max()<=b.forecast_origin_local.min()
        assert a.week_start.min()==pd.Timestamp('2004-01-05')
        assert a.usable_from_local.max()<=b.forecast_origin_local.min()<a.usable_from_local.max()+pd.Timedelta(days=7)
        sizes.append(len(a))
    assert len(sizes)==12 and min(np.diff(sizes))>0

def test_timestamps(panel):
    assert panel.history_available_through_date.eq(panel.week_start-pd.Timedelta(days=1)).all()
    forbidden={'target','y_true','residual','actual_count','usable_from_local'}
    assert not forbidden.intersection(NEURAL+COLS['E'])
    assert len(NEURAL)==70 and len(COLS['E'])==32

def test_quarantine(panel):
    assert panel.week_start.max()==pd.Timestamp('2019-12-30')
    assert panel.usable_from_local.max()<pd.Timestamp('2024-07-01',tz='UTC')
    assert len(panel[panel.week_start>='2017-01-02'])==157*603
    assert pd.read_parquet(O/'locked_predictions.parquet',columns=['fit_quarter']).fit_quarter.max()=='2017Q3'

def test_scalers(panel):
    for q,b,a,tr,h,c in folds(panel):
        for key,f in [('refit',a),('select',tr),*((k,c) for k in COLS)]:
            sc=torch.load(O/'runs'/q/(key+'.scaler'),weights_only=True)
            assert sc['rows']==len(f) and sc['last']==str(f.week_start.max())
            assert (sc['scale']>0).all() and sc['mean'].isfinite().all()
            if q in ('2017Q1','2019Q4'):
                vals=f[sc['cols']].to_numpy('float32').astype(float)
                if key in COLS:
                    for j,col in enumerate(sc['cols']):
                        if col.startswith('total_') or col=='mu':vals[:,j]=np.log1p(vals[:,j])
                np.testing.assert_allclose(sc['mean'],vals.mean(0),rtol=1e-7,atol=1e-10)
                std=vals.std(0)
                np.testing.assert_allclose(sc['scale'],np.where(std**2>1e-9,std,1),rtol=1e-7,atol=1e-10)

def test_stopping_replay():
    man=pd.read_csv(O/'training_manifest.csv')
    assert len(man)==600 and not man.nonfinite.any()
    assert pd.to_datetime(man.last_usable,utc=True).le(pd.to_datetime(man.origin,utc=True)).all()
    trace=pd.read_csv(O/'trajectories.csv')
    keys=['model','quarter','seed']
    idx=man.set_index(keys+['stage'])
    for k,g in trace.query("stage=='select'").groupby(keys):
        es=EarlyStopper(5,1e-5)
        for r in g.itertuples():es.step(r.epoch,r.internal_nll)
        assert es.best_epoch==idx.loc[k+('select',)].best_epoch==idx.loc[k+('refit',)].stopping_epoch
        assert es.stopped or len(g)==dict(I=5,J=4).get(k[0],20)
        assert np.isclose(es.best,idx.loc[k+('select',)].internal_nll,rtol=0,atol=1e-14)

def test_prediction_alignment():
    base=pd.read_parquet(O/'validation_keys.parquet')
    import pyarrow.parquet as pq
    pf=pq.ParquetFile(O/'validation_predictions.parquet')
    assert pf.num_row_groups==48
    for i in range(pf.num_row_groups):
        u=pf.read_row_group(i,columns=['week_start','geoid','y','model','seed','mu','alpha']).to_pandas()
        for col in ['week_start','geoid','y']:
            np.testing.assert_array_equal(u[col].values,base['target' if col=='y' else col].values)
        if u.model.iloc[0] in ['A','B','C',*COLS]:np.testing.assert_array_equal(u.mu,base.mu)
        if u.seed.iloc[0]!=-1 and u.model.iloc[0] not in ['A','F']:assert u.alpha.min()>0

def test_fixed_metrics():
    z=pd.read_csv(O/'seed_metrics.csv')
    for col in ['mae','rmse','bias','poisson_deviance','hit10','lift10','micro_hit10']:
        assert z[z.model.isin(['A','B','C',*COLS])][col].nunique()==1
        for s in CFG['seeds']:assert z[z.model.isin(['F','J']) & z.seed.eq(s)][col].nunique()==1

def test_baseline_reproduction():
    b=pd.read_csv(R/'phase10a/probabilistic_metrics.csv').set_index('model')
    v=pd.read_csv(O/'model_metrics.csv').query("estimate=='single'").set_index('model')
    for k,name in [('A','xgb_poisson'),('B','xgb_global_nb_oof')]:
        for col in ['mean_nll','discrete_rps','pit_ks','zero_gap','cov90','width95','mae','rmse','poisson_deviance']:
            np.testing.assert_allclose(v.loc[k,col],b.loc[name,col],rtol=0,atol=1e-12)

def test_bootstrap_pairs():
    b=pd.read_csv(O/'bootstrap_results.csv')
    assert b.draws.eq(5000).all() and b.primary.sum()==2
    t=b.query("comparison=='E-B' and block==13 and metric=='mean_nll' and estimate=='main'").iloc[0]
    w=pd.read_csv(O/'weekly_scores.csv')
    z=w[w.seed>=0].groupby(['week_start','model']).sum_nll.mean().unstack()
    ds=(z.E-z.B).to_numpy()/603
    draws=ds[np.load(R/'phase8a/indices.npz')['13']].mean(1)
    np.testing.assert_allclose(np.quantile(draws,[.025,.975]),[t.lower,t.upper],rtol=0,atol=1e-13)



def test_checkpoint_replay(panel):
    # 逐季重放第三个种子的前 603 个样本，覆盖所有训练臂。
    for q,b,a,tr,h,c in folds(panel):
        root=O/'runs'/q
        for k in [*COLS,*'FGHJI']:
            fixed=k in COLS
            tag=k if fixed else 'refit'
            stage='fixed' if fixed else 'refit'
            s=0 if k=='D' else 2026
            sc=torch.load(root/(tag+'.scaler'),weights_only=True)
            z=torch.load(root/f'{k}_{s}_{stage}.pt',weights_only=True)
            cols=sc['cols']
            v=torch.tensor(b.iloc[:603][cols].to_numpy('float32'),device='cuda')
            if fixed:
                ix=[i for i,name in enumerate(cols) if name=='mu' or name.startswith('total_')]
                v[:,ix]=v[:,ix].log1p()
            x=((v.double()-sc['mean'].cuda())/sc['scale'].cuda()).float()
            g=torch.tensor(b.iloc[:603]['mu' if fixed else 'geo'].values,device='cuda')
            model=Disp(len(cols),k=='D') if fixed else Heads(len(cols),k)
            if k=='D':model=model.double();x=x.double()
            model.load_state_dict(z['state'])
            model.eval().cuda()
            with torch.no_grad():m,p=model(x,g)
            got=torch.column_stack([m,p]).cpu().double()
            # 同一计算由不同 batch 形状触发不同 BLAS 分块
            torch.testing.assert_close(got,z['pred'][:603],rtol=2e-6,atol=1e-7)

def test_dual_track_and_seeds():
    w=pd.read_csv(O/'weekly_scores.csv')
    for k in MODELS:
        r=w[w.model==k]
        expected=set(seeds(k))
        if len(expected)==3:expected.add(-1)
        assert set(r.seed)==expected and (r.groupby('seed').size()==157).all()
    strict=pd.read_parquet(O/'locked_predictions.parquet',columns=['week_start','fit_quarter','seed','model'])
    assert strict.groupby(['model','seed']).size().eq(94671).all()
    assert strict.fit_quarter.eq(strict.week_start.dt.to_period('Q').astype(str).clip(upper='2017Q3')).all()
    assert w.n.eq(603).all()

def test_intervals():
    import pyarrow.parquet as pq
    pf=pq.ParquetFile(O/'validation_predictions.parquet')
    for i in range(pf.num_row_groups):
        u=pf.read_row_group(i,columns=['lo50','hi50','lo80','hi80','lo90','hi90','lo95','hi95','pit','p0']).to_pandas()
        assert u.pit.between(0,1).all() and u.p0.between(0,1).all()
        assert (np.diff(u[['lo95','lo90','lo80','lo50','hi50','hi80','hi90','hi95']],axis=1)>=0).all()
