import os,sys,time,json,hashlib,shutil,platform,traceback,copy
from pathlib import Path
O=Path(__file__).resolve().parent
sys.path.insert(0,str(O.parent))
os.environ.update(CUBLAS_WORKSPACE_CONFIG=':4096:8',OMP_NUM_THREADS='6',MKL_NUM_THREADS='6',OPENBLAS_NUM_THREADS='6')
from config import spec,mod,P,pd,np,SEED
import torch,joblib,sklearn,xgboost,scipy,pyarrow,psutil
from scipy.optimize import minimize
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
dl=mod('13_train_mlp')
torch.use_deterministic_algorithms(True)
torch.backends.cudnn.benchmark=False
torch.set_num_threads(4)
device='cuda'
F=spec.HISTORY+spec.TEMPORAL
NAMES=['poisson','xgboost','mse_legacy','mse_corrected','poisson_corrected']
CFG=dict(seed=42,alpha=.1,tol=1e-6,maxiter=400,inner_weeks=13,epochs=8,patience=2,delta=1e-5,batch=4096,
    mlp=dict(hidden=[64,32],embedding=8,dropout=.1,learning_rate=.001),
    optimizer='AdamW',weight_decay=.01,clip=5,early_metric='MAE',mixed_precision=False,
    xgb=dict(n_estimators=120,max_depth=4,learning_rate=.08,objective='count:poisson',tree_method='hist',n_jobs=6,random_state=42),
    fields=spec.FEATURES,mlp_features=F,version='8A.1')
def sha(b):return hashlib.sha256(b).hexdigest()
def dump(p,obj):p.write_text(json.dumps(obj,default=str,indent=2),encoding='utf8')
def load():
    # 仅读取历史起点至验证末周，标签与特征分开
    filt=[('week_start','>=',pd.Timestamp('2004-01-05')),('week_start','<=',pd.Timestamp('2019-12-30'))]
    f=pd.read_parquet(P/spec.FILES[1],filters=filt,columns=spec.KEY+spec.FEATURES+['eligible_a','complete_week','forecast_origin_local','history_available_through_date'])
    l=pd.read_parquet(P/spec.FILES[2],filters=filt,columns=spec.KEY+['target_count_180d','usable_from_local_180d'])
    d=f[f.eligible_a&f.complete_week].merge(l,on=spec.KEY,validate='1:1').rename(columns={'target_count_180d':'target','usable_from_local_180d':'usable_from_local'}).sort_values(['week_start','geoid'],ignore_index=True)
    d[spec.FEATURES]=d[spec.FEATURES].astype('float32')
    d['target']=d.target.astype('int32')
    assert d.notna().all().all() and d.groupby('week_start').size().eq(603).all()
    assert d.history_available_through_date.eq(d.week_start-pd.Timedelta(days=1)).all()
    assert d.forecast_origin_local.eq(d.week_start.dt.tz_localize(spec.TZ)).all()
    assert d.usable_from_local.eq((d.week_start+pd.Timedelta(days=187)).dt.tz_localize(spec.TZ)).all()
    v=pd.read_parquet(O.parent/'validation_baselines.parquet').sort_values(['week_start','geoid'])
    w=d[d.week_start>=spec.VALIDATION_START]
    for k in spec.KEY+['target','usable_from_local']:np.testing.assert_array_equal(v[k].values,w[k].values)
    assert len(v)==94671 and v.scenario.eq('A').all() and v.maturity_days.eq(180).all()
    return d
def splits(d):
    v=d[d.week_start>=spec.VALIDATION_START]
    for q,b in v.groupby(v.week_start.dt.to_period('Q')):
        t=b.week_start.min()
        a=spec.training_rows(d,t)
        h=a[a.week_start>a.week_start.max()-pd.Timedelta(weeks=13)]
        # 内部验证起点处再次执行成熟门控，排除间隔内标签
        tr=spec.training_rows(a,h.week_start.min())
        assert len(h)==13*603 and tr.usable_from_local.max()<=h.forecast_origin_local.min()
        yield str(q),b,a,tr,h
def design(x):
    return np.column_stack([np.log1p(x[spec.HISTORY].to_numpy()),x[spec.TEMPORAL+spec.SPATIAL].to_numpy()]).astype(float)
def pois_predict(obj,b):
    sc,ids,w=obj
    g=ids.get_indexer(b.geoid)
    assert min(g)>=0
    return np.exp(sc.transform(design(b))@w[:len(spec.FEATURES)]+w[len(spec.FEATURES)+g]+w[-1])
def poisson(a):
    # 用分组求和实现独热列梯度，截距不惩罚，其他系数统一 L2
    sc=StandardScaler()
    x=np.ascontiguousarray(sc.fit_transform(design(a)))
    ids=pd.Index(sorted(a.geoid.unique()))
    g=ids.get_indexer(a.geoid)
    y=a.target.to_numpy(float); n,p=x.shape
    def fun(w):
        z=x@w[:p]+w[p+g]+w[-1]
        mu=np.exp(z); r=(mu-y)/n
        grad=np.r_[x.T@r,np.bincount(g,r,minlength=len(ids)),r.sum()]
        grad[:-1]+=CFG['alpha']*w[:-1]
        return (mu-y*z).mean()+CFG['alpha']*(w[:-1]@w[:-1])/2,grad
    res=minimize(fun,np.r_[np.zeros(p+len(ids)),np.log(y.mean())],method='L-BFGS-B',jac=True,options=dict(gtol=CFG['tol'],ftol=1e-12,maxiter=400))
    assert res.success,res.message
    return (sc,ids,res.x),res.nit
def scalers(x,n):
    # 直接调用原 CUDA 分批二阶矩实现。修复版按 precision.py 中心化计算总体方差
    ds=object.__new__(dl.Dataset)
    ds.x=x;ds.width=x.shape[1];ds.device=x.device
    old=dl.Dataset.scaler(ds,torch.arange(n,device=device))
    z=x[:n].double()
    m=z.mean(0);v=(z-m).square().mean(0)
    return old,(m,torch.where(v>1e-9,v.sqrt(),torch.ones_like(v)))
def neural(name,d,b,tr,h,path,meta):
    torch.manual_seed(42);np.random.seed(42)
    # 仅在当前训练地区建立字典
    ids=pd.Index(sorted(tr.geoid.unique()))
    sub=pd.concat([tr,h,b],ignore_index=True)
    g=ids.get_indexer(sub.geoid);assert min(g)>=0
    geo=torch.tensor(g,device=device)
    x=torch.tensor(sub[F].to_numpy('float32'),device=device)
    n=len(tr);end=n+len(h)
    y=torch.tensor(sub.target.iloc[:end].to_numpy('float32'),device=device)
    old,new=scalers(x,n)
    if name=='mse_legacy':
        df=pd.DataFrame(dict(feature=F,quarter=meta['quarter']))
        for k,a,c in zip(['mean','std'],old,new):
            a=a.cpu().numpy().astype(float);c=c.cpu().numpy()
            df['legacy_'+k]=a;df['corrected_'+k]=c
            df[k+'_abs']=abs(c-a);df[k+'_relative']=abs(c-a)/np.maximum(abs(a),1e-15)
        df.to_csv(path/'scale.csv',index=False)
    m,s=old if name=='mse_legacy' else new
    x=((x.to(m.dtype)-m)/s).float()
    net=dl.build(CFG['mlp'],len(F),len(ids)).to(device)
    meta['init_hash']=sha(b''.join(p.detach().cpu().numpy().tobytes() for p in net.parameters()))
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01)
    best=float('inf');trace=[];wait=0
    for epoch in range(1,9):
        net.train();total=0
        order=torch.randperm(n,device=device)
        for i in order.split(4096):
            opt.zero_grad(set_to_none=True)
            p=net(x[i],geo[i])
            loss=(p-y[i]).square().mean() if name.startswith('mse') else torch.nn.functional.poisson_nll_loss(p,y[i],log_input=False)
            loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),5.)
            opt.step();total+=loss.detach()*len(i)
        net.eval()
        with torch.no_grad():
            val=(net(x[n:end],geo[n:end])-y[n:end]).abs().mean().item()
            if epoch==1:fixed=net(x[end:],geo[end:]).cpu().numpy()
        assert np.isfinite(val)
        trace.append(dict(epoch=epoch,train_loss=total.item()/n,validation_mae=val,order=sha(order.cpu().numpy().tobytes())))
        if val<best-1e-5:
            best=val;be=epoch;wait=0;state=copy.deepcopy(net.state_dict())
        else:wait+=1
        if wait>=2:break
    net.load_state_dict(state)
    with torch.no_grad():pred=net(x[end:],geo[end:]).cpu().numpy()
    meta.update(best_epoch=be,prediction_epoch=be,stopping_epoch=epoch,best_validation_loss=best,max_epochs=8,patience=2,min_delta=1e-5,
        reason='patience' if wait>=2 else 'budget',lr=opt.param_groups[0]['lr'],inner_start=h.week_start.min(),inner_end=h.week_start.max(),trace=json.dumps(trace))
    torch.save(dict(state=state,mean=m,scale=s,ids=ids.tolist(),config=CFG,epoch=be),path/'best.pt')
    return pred,fixed
def fit(name,q,b,a,tr,h,d,version):
    path=O/'runs'/q/name;path.mkdir(parents=True,exist_ok=True)
    done=path/'done.json'
    if done.exists():
        record=json.loads(done.read_text())
        assert record['version']==version,'配置变化，请另建版本目录'
        if all((path/k).exists() and sha((path/k).read_bytes())==v for k,v in record['hashes'].items()):return record
        done.unlink()
    start=time.perf_counter();nn=name in NAMES[2:]
    train=tr if nn else a
    t=b.forecast_origin_local.min()
    meta=dict(model=name,quarter=q,version=version,fit=t,n_train=len(train),last_train=train.week_start.max(),train_available=train.usable_from_local.max(),
              latest_eligible=a.usable_from_local.max(),n_test=len(b),seed=42,device=device if nn else 'cpu')
    torch.cuda.reset_peak_memory_stats()
    with threadpool_limits(6):
        if name=='poisson':
            obj,meta['iterations']=poisson(a)
            pred=pois_predict(obj,b);joblib.dump(obj,path/'model.joblib')
        elif name=='xgboost':
            model=xgboost.XGBRegressor(**CFG['xgb']).fit(a[spec.FEATURES],a.target)
            pred=model.predict(b[spec.FEATURES]);model.save_model(path/'model.ubj')
        else:pred,fixed=neural(name,d,b,tr,h,path,meta)
    assert np.isfinite(pred).all() and min(pred)>=0 and len(pred)==len(b)
    out=b[spec.KEY+['target','forecast_origin_local','usable_from_local']].copy()
    out=out.rename(columns={'forecast_origin_local':'forecast_origin','target':'actual_count'})
    out=out.assign(model=name,model_version=version,refit_quarter=q,training_cutoff=t,latest_eligible_label_date=a.usable_from_local.max(),
        last_gradient_week=train.week_start.max(),predicted_count=pred.astype(float),scenario='A',maturity_days=180,seed=42)
    out['residual']=out.actual_count-out.predicted_count
    out['absolute_error']=out.residual.abs();out['squared_error']=out.residual**2
    if nn:out['epoch1']=fixed
    out.to_parquet(path/'pred.parquet',index=False)
    meta.update(seconds=time.perf_counter()-start,gpu_peak_mb=torch.cuda.max_memory_allocated()/2**20 if nn else 0,rss_mb=psutil.Process().memory_info().rss/2**20,
                free_gb=shutil.disk_usage(O).free/2**30)
    meta['hashes']={f.name:sha(f.read_bytes()) for f in path.iterdir() if f.is_file() and f!=done}
    dump(done,meta)
    print(q,name,round(meta['seconds'],2),meta['gpu_peak_mb'],meta['free_gb'],flush=True)
    return meta
def main():
    d=load()
    env=dict(python=sys.version,os=platform.platform(),gpu=torch.cuda.get_device_name(),cuda=torch.version.cuda,total_gpu_mb=torch.cuda.get_device_properties(0).total_memory/2**20,
        packages={m.__name__:m.__version__ for m in [np,pd,sklearn,scipy,xgboost,torch,pyarrow,joblib,psutil]})
    version='8A-'+sha((json.dumps([CFG,env],sort_keys=True)+sha(pd.util.hash_pandas_object(d).values.tobytes())+sha(Path(__file__).read_bytes())).encode())[:16]
    dump(O/'settings.json',dict(config=CFG,environment=env,version=version))
    records=[]
    for q,b,a,tr,h in splits(d):
        for name in NAMES:
            try:records.append(fit(name,q,b,a,tr,h,d,version))
            except Exception:
                traceback.print_exc()
                with (O/'errors.log').open('a') as f:traceback.print_exc(file=f)
        pd.DataFrame(records).to_csv(O/'training_manifest.csv',index=False)
        if q=='2017Q1':
            assert len(records)==5 and min(r['free_gb'] for r in records)>2 and max(r['gpu_peak_mb'] for r in records)<env['total_gpu_mb']
            print('pilot passed',flush=True)
    assert len(records)==60
if __name__=='__main__':main()
